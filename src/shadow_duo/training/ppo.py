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
from .curriculum import Curriculum
from .ppo_safety import actor_parameters, snapshot_actors, restore_actors, policy_kl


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


def train(algo="mappo", level="D01", total_steps=20000, num_envs=4, seed=0,
          rollout_steps=256, epochs=4, minibatch_size=512, gamma=0.99,
          gae_lambda=0.95, learning_rate=3e-4, checkpoint_dir=None, resume=None,
          validation_episodes=10, device="auto", observation_mode="global",
          reward_mode="dense", curriculum=None, validation_interval=16384,
          bc_steps=0, bc_epochs=5, entropy_coef=0.01, clip_eps=0.2,
          bc_learning_rate=1e-3, bc_min_success=0.8, bc_dagger_rounds=3, bc_dagger_epochs=20,
          actor_learning_rate=None, critic_learning_rate=None, target_kl=None,
          critic_warmup_steps=0, validation_guard=False, guard_episodes=1, warm_start=None):
    if resume and warm_start:
        raise ValueError("Use either --resume or --warm-start, not both")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this PyTorch installation")
    family = (curriculum or {}).get("family", "D")
    if family != "D" or not level.startswith("D"):
        raise ValueError("Only diverse D01–D14 training is supported")
    if curriculum and level[0] != family:
        raise ValueError("--level must belong to the curriculum family")
    training_version = {"global":7,"mechanics":8,"planning":9}[observation_mode]
    layout_version = {"global":3,"mechanics":4,"planning":5}[observation_mode]
    model = PolicyBundle(algo, observation_dim={"global":96,"mechanics":128,"planning":192}[observation_mode]).to(device)
    actor_params = actor_parameters(model)
    optimizer = torch.optim.Adam([
        {"params": actor_params, "lr": actor_learning_rate or learning_rate},
        {"params": model.critic.parameters(), "lr": critic_learning_rate or learning_rate}])
    schedule = Curriculum(**curriculum) if curriculum is not None else None
    if schedule and observation_mode not in ("mechanics","planning") and any(name in ("D09", "D10", "D11") for name in schedule.levels):
        raise ValueError("Stage-one curriculum requires --observation-mode mechanics")
    if schedule and observation_mode != "planning" and any(name in ("D12","D13","D14") for name in schedule.levels):
        raise ValueError("Stage-two curriculum requires --observation-mode planning")
    start_step = 0
    if warm_start:
        initial = torch.load(warm_start, map_location=device, weights_only=False)
        model.load_state_dict(initial["model"])
    if resume:
        saved = torch.load(resume, map_location=device, weights_only=False)
        previous = saved.get("config", {})
        if previous.get("bc_gate_passed") is False:
            raise ValueError("This BC checkpoint failed entrance validation; start a new BC run instead of --resume")
        if previous.get("training_version") != training_version:
            raise ValueError("Start a new run: this checkpoint predates the corrected BC/curriculum pipeline")
        if previous.get("layout_version") != layout_version:
            raise ValueError("Checkpoint uses the old short layouts; start a new long-route run")
        expected = {"algorithm": algo, "level": level, "gamma": gamma,
                    "observation_mode": observation_mode, "reward_mode": reward_mode}
        for key, value in expected.items():
            if key in previous and previous[key] != value:
                raise ValueError(f"Resume setting {key} differs from checkpoint")
        if (previous.get("curriculum_stage") is not None) != (schedule is not None):
            raise ValueError("Resume curriculum setting differs from checkpoint")
        if previous.get("curriculum_spec", curriculum) != curriculum:
            raise ValueError("Resume curriculum configuration differs from checkpoint")
        if saved.get("seed") != seed:
            raise ValueError("Resume seed differs from checkpoint")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        start_step = saved["step"]
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"].cpu())
        if saved.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([state.cpu() for state in saved["cuda_rng"]])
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
            if not hasattr(world, "moving_platforms"):
                world.moving_platforms = world._moving_platforms()
            env.level_id = world.level_id
            env.agents = env.possible_agents[:]
    if resume:
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"].cpu())
        if saved.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([state.cpu() for state in saved["cuda_rng"]])
    path = Path(checkpoint_dir or f"runs/{algo}/seed_{seed}")
    path.mkdir(parents=True, exist_ok=True)
    log = (path / "train.jsonl").open("a", encoding="utf-8")
    writer = SummaryWriter(path / "tensorboard")
    baseline_rate = None
    baseline_final_rate = None
    if (bc_steps or warm_start) and not resume:
        from .behavior_clone import behavior_clone
        bc_levels = tuple(schedule.levels) if schedule else (level,)
        bc_validation = schedule.current_levels() if schedule else (level,)
        def score_bc():
            return {lvl: validation_success(model, lvl, seed, validation_episodes,
                    observation_mode, reward_mode, gamma) for lvl in bc_validation}
        def select_bc():
            # Full-suite competence breaks ties among entrance-qualified models.
            selection = schedule.final_levels() if schedule else bc_validation
            return {lvl: validation_success(model, lvl, seed, min(3, validation_episodes),
                    observation_mode, reward_mode, gamma) for lvl in selection}
        bc_stats = behavior_clone(model, optimizer, bc_levels, bc_steps, seed=seed, device=device,
                                  observation_mode=observation_mode, reward_mode=reward_mode,
                                  gamma=gamma, epochs=bc_epochs, minibatch_size=minibatch_size,
                                  learning_rate=bc_learning_rate, validation_fn=select_bc,
                                  entrance_validation_fn=score_bc, min_success=bc_min_success,
                                  dagger_rounds=bc_dagger_rounds, dagger_epochs=bc_dagger_epochs) if not warm_start else {"source": str(warm_start)}
        bc_validation = schedule.current_levels() if schedule else (level,)
        bc_stats["validation_per_level"] = score_bc()
        bc_stats["validation_success_rate"] = float(np.mean(list(bc_stats["validation_per_level"].values())))
        bc_stats["validation_min_success_rate"] = min(bc_stats["validation_per_level"].values())
        bc_stats["gate_threshold"] = bc_min_success
        bc_stats["gate_passed"] = bc_stats["validation_min_success_rate"] >= bc_min_success
        print(json.dumps({"event": "behavior_clone", **bc_stats}), flush=True)
        (path / "bc.json").write_text(json.dumps(bc_stats, indent=2), encoding="utf-8")
        save_checkpoint(path / "bc.pt", model, optimizer, 0, seed,
                        {"algorithm": algo, "observation_mode": observation_mode,
                         "reward_mode": reward_mode, "gamma": gamma, "layout_version": layout_version,
                         "training_version": training_version, "level": level, "bc_steps": bc_steps,
                         "bc_selected_round": bc_stats.get("selected_round"),
                         "bc_validation_per_level": bc_stats["validation_per_level"],
                         "bc_gate_passed": bc_stats["gate_passed"],
                         "curriculum_stage": schedule.stage if schedule else None}, envs)
        if not bc_stats["gate_passed"]:
            log.close()
            writer.close()
            for env in envs:
                env.close()
            failed = {lvl: rate for lvl, rate in bc_stats["validation_per_level"].items() if rate < bc_min_success}
            raise RuntimeError(f"BC validation below {bc_min_success:.0%} per-level threshold: {failed}; "
                               f"selected round {bc_stats.get('selected_round')}; "
                               "saved bc.pt/bc.json. PPO was not started.")
        baseline_rate = bc_stats["validation_success_rate"]
        baseline_levels = schedule.final_levels() if schedule else (level,)
        baseline_final_rate = float(np.mean([validation_success(model, lvl, seed, validation_episodes,
                                   observation_mode, reward_mode, gamma) for lvl in baseline_levels]))
        baseline_config = {"algorithm": algo, "level": level, "gamma": gamma,
                           "observation_mode": observation_mode, "reward_mode": reward_mode,
                           "training_version": training_version, "layout_version": layout_version,
                           "curriculum_stage": schedule.stage if schedule else None,
                           "best_success": baseline_final_rate,
                           "best_stage": len(schedule.stages)-1 if schedule else None,
                           "selection_levels": baseline_levels, "curriculum_spec": curriculum,
                           "checkpoint_source": "warm_start" if warm_start else "bc"}
        save_checkpoint(path / "best.pt", model, optimizer, 0, seed, baseline_config, envs)
    team_steps = start_step
    best_success = saved["config"].get("best_success", -1.0) if resume else baseline_final_rate if baseline_final_rate is not None else -1.0
    best_stage = saved["config"].get("best_stage") if resume else len(schedule.stages)-1 if schedule and baseline_final_rate is not None else None
    running_returns = saved["config"].get("running_returns", [0.0] * num_envs) if resume else [0.0] * num_envs
    last_validation = saved["config"].get("last_validation") if resume else None
    guard_cache = saved["config"].get("guard_scores", {}) if resume else {}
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
                logits_l, logits_s = dl.logits.cpu().numpy(), ds.logits.cpu().numpy()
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
                                 "logits_l": logits_l[env_index], "logits_s": logits_s[env_index],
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
            data = {key: _tensor([r[key] for r in rows], device) for key in ("ol", "os", "state", "al", "as", "logl", "logs", "vl", "vs", "logits_l", "logits_s")}
            advantages = [torch.as_tensor(adv_l, device=device), torch.as_tensor(adv_s, device=device)]
            returns = [advantages[0] + data["vl"], advantages[1] + data["vs"]]
            raw_adv_mean = float(advantages[0].mean())
            raw_adv_std = float(advantages[0].std(unbiased=False))
            advantages = [(a - a.mean()) / (a.std(unbiased=False) + 1e-8) for a in advantages]
            guard_levels = schedule.current_levels() if schedule else (level,)
            if validation_guard:
                for task in guard_levels:
                    if task not in guard_cache:
                        guard_cache[task] = validation_success(model, task, seed, guard_episodes,
                                                              observation_mode, reward_mode, gamma)
            before_update = snapshot_actors(model, optimizer) if validation_guard else None
            with torch.no_grad():
                old_value, _ = model.values(data["ol"], data["os"], data["state"])
                initial_value_error = float(((old_value - returns[0]) ** 2).mean())
            update_stats = []
            actor_updates = kl_rejections = 0
            stop_actor = team_steps <= critic_warmup_steps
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
                    if stop_actor:
                        for p in actor_params:
                            p.grad = None
                    for module in (model.light, model.shadow, model.critic):
                        torch.nn.utils.clip_grad_norm_(module.parameters(), 0.5)
                    step_snapshot = snapshot_actors(model, optimizer) if target_kl is not None and not stop_actor else None
                    optimizer.step()
                    if not stop_actor:
                        measured = policy_kl(model, (data["ol"], data["os"]),
                                             (data["logits_l"], data["logits_s"]))
                        if target_kl is not None and max(measured) > target_kl:
                            restore_actors(model, optimizer, step_snapshot)
                            kl_rejections += 1
                            stop_actor = True
                        else:
                            actor_updates += 1
            guard_rejected = False
            if validation_guard:
                candidate_scores = {task: validation_success(model, task, seed, guard_episodes,
                                      observation_mode, reward_mode, gamma) for task in guard_levels}
                if any(candidate_scores[task] < guard_cache[task] for task in guard_levels):
                    restore_actors(model, optimizer, before_update)
                    guard_rejected = True
                else:
                    guard_cache.update(candidate_scores)
            measured_kl = policy_kl(model, (data["ol"], data["os"]),
                                    (data["logits_l"], data["logits_s"]))
            due = team_steps == total_steps or last_validation is None or team_steps // validation_interval > (team_steps - len(rows)) // validation_interval
            validation_rate = None
            promoted = False
            if due:
                validation_stage = schedule.stage if schedule else None
                validation_levels = schedule.current_levels() if schedule else (level,)
                validation_scores = {
                    validation_level:
                    validation_success(model, validation_level, seed, validation_episodes,
                                       observation_mode, reward_mode, gamma)
                    for validation_level in validation_levels}
                validation_rate = float(np.mean(list(validation_scores.values())))
                last_validation = validation_rate
                promotion_score = min(validation_scores.values())
                promoted = schedule.update(promotion_score) if schedule else False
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
            record.update({"validation_per_level": validation_scores if validation_rate is not None else None,
                           "exact_kl_light": measured_kl[0], "exact_kl_shadow": measured_kl[1],
                           "kl_rejections": kl_rejections, "actor_updates": 0 if guard_rejected else actor_updates,
                           "attempted_actor_updates": actor_updates,
                           "guard_rejected": guard_rejected, "guard_scores": guard_cache.copy(),
                           "critic_warmup": team_steps <= critic_warmup_steps,
                           "raw_advantage_mean": raw_adv_mean, "raw_advantage_std": raw_adv_std,
                           "value_error_before_update": initial_value_error})
            record["mean_route_progress"] = float(np.mean([
                env.world.route_progress() for env in envs]))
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
            config = {"algorithm": algo, "layout_version": layout_version, "training_version": training_version,
                      "curriculum_spec": curriculum,
                      "level": level, "gamma": gamma, "gae_lambda": gae_lambda,
                      "device": device, "observation_mode": observation_mode, "bc_steps": bc_steps,
                      "bc_epochs": bc_epochs, "entropy_coef": entropy_coef, "clip_eps": clip_eps,
                      "reward_mode": reward_mode, "curriculum_stage": schedule.stage if schedule else None,
                      "best_success": best_success, "best_stage": best_stage,
                      "running_returns": running_returns,
                      "last_validation": last_validation, "guard_scores": guard_cache,
                      "actor_learning_rate": optimizer.param_groups[0]["lr"],
                      "critic_learning_rate": optimizer.param_groups[1]["lr"],
                      "target_kl": target_kl, "critic_warmup_steps": critic_warmup_steps,
                      "validation_guard": validation_guard, "warm_start": str(warm_start) if warm_start else None}
            save_checkpoint(path / "latest.pt", model, optimizer, team_steps, seed, config, envs)
            if best:
                save_checkpoint(path / "best.pt", model, optimizer, team_steps, seed, config, envs)
    finally:
        log.close()
        writer.close()
        for env in envs:
            env.close()
    return model
