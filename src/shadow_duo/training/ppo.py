"""Small, explicit MAPPO trainer using team reward and GAE."""
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical
from torch.utils.tensorboard import SummaryWriter

from shadow_duo.agents.networks import PolicyBundle
from shadow_duo.envs import ShadowDuoParallelEnv
from shadow_duo.game.world import World
from .curriculum import Curriculum


def _tensor(x, device=None):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)


def save_checkpoint(path, model, optimizer, step, seed, config, envs=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
                "seed": seed, "config": config, "python_rng": random.getstate(),
                "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "worlds": [env.world for env in envs] if envs else None}, path)


def validation_success(model, level, seed, episodes=10, observation_mode="global",
                       reward_mode="dense", reward_gamma=0.99):
    """Evaluate deterministic actors on seeds disjoint from training."""
    envs = [ShadowDuoParallelEnv(level,
                                  observation_mode=observation_mode,
                                  reward_mode=reward_mode, reward_gamma=reward_gamma)
            for _ in range(episodes)]
    for episode, env in enumerate(envs):
        env.reset(seed=10000 + seed * 1000 + episode)
    device = next(model.parameters()).device
    with torch.no_grad():
        while any(env.agents for env in envs):
            active = [env for env in envs if env.agents]
            observations = [env._observations() for env in active]
            light_actions = model.light(_tensor([obs["light"] for obs in observations], device)).argmax(-1).cpu().tolist()
            shadow_actions = model.shadow(_tensor([obs["shadow"] for obs in observations], device)).argmax(-1).cpu().tolist()
            for env, light_action, shadow_action in zip(active, light_actions, shadow_actions):
                env.step({"light": light_action, "shadow": shadow_action})
    result = float(np.mean([env.world.success for env in envs]))
    for env in envs:
        env.close()
    return result


def train(algo="mappo", level="L01", total_steps=20000, num_envs=4, seed=0,
          rollout_steps=256, epochs=4, minibatch_size=512, gamma=0.99,
          gae_lambda=0.95, learning_rate=3e-4, checkpoint_dir=None, resume=None,
          validation_episodes=10, device="auto", observation_mode="global",
          reward_mode="dense", curriculum=None, validation_interval=16384,
          bc_steps=0, bc_epochs=5, entropy_coef=0.01, clip_eps=0.2,
          bc_learning_rate=1e-3, bc_min_success=0.8):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this PyTorch installation")
    model = PolicyBundle(algo).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    schedule = Curriculum(**curriculum) if curriculum is not None else None
    start_step = 0
    if resume:
        saved = torch.load(resume, map_location=device, weights_only=False)
        previous = saved.get("config", {})
        if previous.get("training_version") != 5:
            raise ValueError("Start a new run: this checkpoint predates the corrected BC/curriculum pipeline")
        if previous.get("layout_version") != 2:
            raise ValueError("Checkpoint uses the old short layouts; start a new long-route run")
        expected = {"algorithm": algo, "level": level, "gamma": gamma,
                    "observation_mode": observation_mode, "reward_mode": reward_mode}
        for key, value in expected.items():
            if key in previous and previous[key] != value:
                raise ValueError(f"Resume setting {key} differs from checkpoint")
        if (previous.get("curriculum_stage") is not None) != (schedule is not None):
            raise ValueError("Resume curriculum setting differs from checkpoint")
        if saved.get("seed") != seed:
            raise ValueError("Resume seed differs from checkpoint")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        start_step = saved["step"]
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"])
        if saved.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        if schedule is not None:
            schedule.stage = saved["config"].get("curriculum_stage") or 0
    envs = []
    for i in range(num_envs):
        selected = schedule.choose() if schedule else level
        env = ShadowDuoParallelEnv(selected,
                                   observation_mode=observation_mode, reward_mode=reward_mode,
                                   reward_gamma=gamma)
        envs.append(env)
    for i, env in enumerate(envs):
        env.reset(seed=seed + i)
    if resume and saved.get("worlds"):
        if len(saved["worlds"]) != num_envs:
            raise ValueError("Resume requires the original number of environments")
        for env, world in zip(envs, saved["worlds"]):
            env.world = world
            env.level_id = world.level["id"]
            env.agents = env.possible_agents[:]
    if resume:
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"])
        if saved.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
    path = Path(checkpoint_dir or f"runs/{algo}/seed_{seed}")
    path.mkdir(parents=True, exist_ok=True)
    log = (path / "train.jsonl").open("a", encoding="utf-8")
    writer = SummaryWriter(path / "tensorboard")
    if bc_steps and not resume:
        from .behavior_clone import behavior_clone
        bc_levels = tuple(f"L{i:02d}" for i in range(1, 9)) if schedule else (level,)
        bc_validation = schedule.current_levels() if schedule else (level,)
        def score_bc():
            return float(np.mean([validation_success(model, lvl, seed, validation_episodes,
                                    observation_mode, reward_mode, gamma) for lvl in bc_validation]))
        bc_stats = behavior_clone(model, optimizer, bc_levels, bc_steps, seed=seed, device=device,
                                  observation_mode=observation_mode, reward_mode=reward_mode,
                                  gamma=gamma, epochs=bc_epochs, minibatch_size=minibatch_size,
                                  learning_rate=bc_learning_rate, validation_fn=score_bc)
        bc_validation = schedule.current_levels() if schedule else (level,)
        bc_stats["validation_success_rate"] = float(np.mean([
            validation_success(model, lvl, seed, validation_episodes,
                               observation_mode, reward_mode, gamma)
            for lvl in bc_validation]))
        print(json.dumps({"event": "behavior_clone", **bc_stats}), flush=True)
        (path / "bc.json").write_text(json.dumps(bc_stats, indent=2), encoding="utf-8")
        save_checkpoint(path / "bc.pt", model, optimizer, 0, seed,
                        {"algorithm": algo, "observation_mode": observation_mode,
                         "reward_mode": reward_mode, "gamma": gamma, "layout_version": 2,
                         "training_version": 5, "level": level, "bc_steps": bc_steps,
                         "curriculum_stage": schedule.stage if schedule else None}, envs)
        if bc_stats["validation_success_rate"] < bc_min_success:
            log.close()
            writer.close()
            for env in envs:
                env.close()
            raise RuntimeError("BC validation below threshold; saved bc.pt/bc.json. PPO was not started.")
    team_steps = start_step
    best_success = saved["config"].get("best_success", -1.0) if resume else -1.0
    best_stage = saved["config"].get("best_stage") if resume else None
    running_returns = saved["config"].get("running_returns", [0.0] * num_envs) if resume else [0.0] * num_envs
    last_validation = saved["config"].get("last_validation") if resume else None
    try:
        while team_steps < total_steps:
            rows = []
            episode_success = []
            completed_returns = []
            deaths = 0
            timeouts = 0
            for _ in range(min(rollout_steps, (total_steps - team_steps + num_envs - 1) // num_envs)):
                count = min(num_envs, total_steps - team_steps)
                active = envs[:count]
                observations = [env._observations() for env in active]
                states = [env.state() for env in active]
                ol = _tensor([obs["light"] for obs in observations], device)
                os = _tensor([obs["shadow"] for obs in observations], device)
                with torch.no_grad():
                    dl, ds = Categorical(logits=model.light(ol)), Categorical(logits=model.shadow(os))
                    al, ash = dl.sample(), ds.sample()
                    vl, vs = model.values(ol, os, _tensor(states, device))
                    old_logl, old_logs = dl.log_prob(al), ds.log_prob(ash)
                actions_l, actions_s = al.cpu().tolist(), ash.cpu().tolist()
                old_values_l, old_values_s = vl.cpu().tolist(), vs.cpu().tolist()
                log_probs_l, log_probs_s = old_logl.cpu().tolist(), old_logs.cpu().tolist()
                transitions = []
                for env_index, env in enumerate(active):
                    _, rewards, terms, truncs, infos = env.step({"light": actions_l[env_index],
                                                                   "shadow": actions_s[env_index]})
                    transitions.append((rewards, terms, truncs, infos))
                next_obs = [{agent: env._vector(agent) for agent in env.possible_agents} for env in active]
                with torch.no_grad():
                    nvl, nvs = model.values(_tensor([obs["light"] for obs in next_obs], device),
                                            _tensor([obs["shadow"] for obs in next_obs], device),
                                            _tensor([env.state() for env in active], device))
                next_values_l, next_values_s = nvl.cpu().tolist(), nvs.cpu().tolist()
                for env_index, env in enumerate(active):
                    rewards, terms, truncs, infos = transitions[env_index]
                    running_returns[env_index] += rewards["light"]
                    done = terms["light"] or truncs["light"]
                    rows.append({"env": env_index, "ol": observations[env_index]["light"],
                                 "os": observations[env_index]["shadow"], "state": states[env_index],
                                 "al": actions_l[env_index], "as": actions_s[env_index],
                                 "logl": log_probs_l[env_index], "logs": log_probs_s[env_index],
                                 "vl": old_values_l[env_index], "vs": old_values_s[env_index],
                                 "nvl": next_values_l[env_index], "nvs": next_values_s[env_index],
                                 "reward": rewards["light"], "terminated": terms["light"], "done": done})
                    team_steps += 1
                    if done:
                        episode_success.append(int(infos["light"]["success"]))
                        completed_returns.append(running_returns[env_index])
                        running_returns[env_index] = 0.0
                        deaths += int(terms["light"] and not infos["light"]["success"])
                        timeouts += int(truncs["light"])
                        if schedule:
                            selected = schedule.choose()
                            env.set_level(selected)
                        env.reset(seed=seed + 100000 + team_steps + env_index)
            # Reverse GAE per environment. Bootstrap across rollout and time-limit truncation.
            adv_l = np.zeros(len(rows), dtype=np.float32)
            adv_s = np.zeros(len(rows), dtype=np.float32)
            next_l = [0.0] * num_envs
            next_s = [0.0] * num_envs
            for idx in range(len(rows) - 1, -1, -1):
                row = rows[idx]
                e = row["env"]
                for output, next_adv, v_key, nv_key in ((adv_l, next_l, "vl", "nvl"), (adv_s, next_s, "vs", "nvs")):
                    nonterminal = 1.0 - float(row["terminated"])
                    delta = row["reward"] + gamma * nonterminal * row[nv_key] - row[v_key]
                    output[idx] = delta + gamma * gae_lambda * nonterminal * (0 if row["done"] else next_adv[e])
                    next_adv[e] = float(output[idx])
            data = {key: _tensor([r[key] for r in rows], device) for key in ("ol", "os", "state", "al", "as", "logl", "logs", "vl", "vs")}
            advantages = [torch.as_tensor(adv_l, device=device), torch.as_tensor(adv_s, device=device)]
            returns = [advantages[0] + data["vl"], advantages[1] + data["vs"]]
            advantages = [(a - a.mean()) / (a.std(unbiased=False) + 1e-8) for a in advantages]
            update_stats = []
            for _ in range(epochs):
                for ids in torch.randperm(len(rows), device=device).split(minibatch_size):
                    losses = []
                    for actor, obs_key, action_key, log_key, adv in ((model.light, "ol", "al", "logl", advantages[0]),
                                                                     (model.shadow, "os", "as", "logs", advantages[1])):
                        dist = Categorical(logits=actor(data[obs_key][ids]))
                        ratio = (dist.log_prob(data[action_key][ids].long()) - data[log_key][ids]).exp()
                        objective = torch.minimum(ratio * adv[ids],
                                                  ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv[ids])
                        losses.append(-objective.mean() - entropy_coef * dist.entropy().mean())
                    vl, vs = model.values(data["ol"][ids], data["os"][ids], data["state"][ids])
                    value_loss = ((vl - returns[0][ids]) ** 2).mean()
                    loss = sum(losses) + 0.5 * value_loss
                    with torch.no_grad():
                        entropy = (Categorical(logits=model.light(data["ol"][ids])).entropy().mean()
                                   + Categorical(logits=model.shadow(data["os"][ids])).entropy().mean()) / 2
                        new_logl = Categorical(logits=model.light(data["ol"][ids])).log_prob(data["al"][ids].long())
                        new_logs = Categorical(logits=model.shadow(data["os"][ids])).log_prob(data["as"][ids].long())
                        kl = ((data["logl"][ids] - new_logl).mean() + (data["logs"][ids] - new_logs).mean()) / 2
                        update_stats.append((loss.item(), value_loss.item(), entropy.item(), kl.item()))
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    optimizer.step()
            due = team_steps == total_steps or last_validation is None or team_steps // validation_interval > (team_steps - len(rows)) // validation_interval
            validation_rate = None
            promoted = False
            if due:
                validation_stage = schedule.stage if schedule else None
                validation_levels = schedule.current_levels() if schedule else (level,)
                validation_rate = float(np.mean([
                    validation_success(model, validation_level, seed, validation_episodes,
                                       observation_mode, reward_mode, gamma)
                    for validation_level in validation_levels]))
                last_validation = validation_rate
                promoted = schedule.update(validation_rate) if schedule else False
            stats = np.asarray(update_stats)
            record = {"team_steps": team_steps, "device": device, "episodes": len(episode_success),
                      "success_rate": float(np.mean(episode_success)) if episode_success else None,
                      "validation_success_rate": validation_rate,
                      "mean_team_return": float(np.mean(completed_returns)) if completed_returns else None,
                      "death_rate": deaths / len(episode_success) if episode_success else None,
                      "timeout_rate": timeouts / len(episode_success) if episode_success else None,
                      "loss": float(stats[:, 0].mean()), "value_loss": float(stats[:, 1].mean()),
                      "entropy": float(stats[:, 2].mean()), "approx_kl": float(stats[:, 3].mean()),
                      "algorithm": algo, "level": level, "seed": seed,
                      "observation_mode": observation_mode, "reward_mode": reward_mode,
                      "curriculum_stage": schedule.stage if schedule else None, "promoted": promoted}
            record["validation_levels"] = list(validation_levels) if validation_rate is not None else None
            record["mean_route_progress"] = float(np.mean([
                min(1.0, env.world.shadow_x / env.world.level["shadow"]["exit"][0]) for env in envs]))
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(json.dumps(record), flush=True)
            writer.add_scalar("train/loss", record["loss"], team_steps)
            if validation_rate is not None:
                writer.add_scalar("validation/success_rate", validation_rate, team_steps)
            writer.add_scalar("train/value_loss", record["value_loss"], team_steps)
            writer.add_scalar("train/entropy", record["entropy"], team_steps)
            writer.add_scalar("train/approx_kl", record["approx_kl"], team_steps)
            if record["success_rate"] is not None:
                writer.add_scalar("train/success_rate", record["success_rate"], team_steps)
                writer.add_scalar("train/team_return", record["mean_team_return"], team_steps)
            if validation_rate is not None:
                final_stage = schedule is not None and validation_stage == len(schedule.stages) - 1
                eligible = schedule is None or final_stage
                if eligible and (best_stage != validation_stage or validation_rate > best_success):
                    best_success = validation_rate
                    best_stage = validation_stage
                    best = True
                else:
                    best = False
            else:
                best = False
            config = {"algorithm": algo, "layout_version": 2, "training_version": 5,
                      "level": level, "gamma": gamma, "gae_lambda": gae_lambda,
                      "device": device, "observation_mode": observation_mode, "bc_steps": bc_steps,
                      "bc_epochs": bc_epochs, "entropy_coef": entropy_coef, "clip_eps": clip_eps,
                      "reward_mode": reward_mode, "curriculum_stage": schedule.stage if schedule else None,
                      "best_success": best_success, "best_stage": best_stage,
                      "running_returns": running_returns,
                      "last_validation": last_validation}
            save_checkpoint(path / "latest.pt", model, optimizer, team_steps, seed, config, envs)
            if best:
                save_checkpoint(path / "best.pt", model, optimizer, team_steps, seed, config, envs)
    finally:
        log.close()
        writer.close()
        for env in envs:
            env.close()
    return model
