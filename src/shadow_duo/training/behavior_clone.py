"""Complete-episode witness warm-start across route lengths."""
import json
import copy
import numpy as np
import torch
from torch.distributions import Categorical

from shadow_duo.agents.scripted_agent import scripted_actions
from shadow_duo.envs import ShadowDuoParallelEnv
from shadow_duo.game.world import World


def collect_witness(levels, steps, seed, observation_mode, reward_mode, reward_gamma,
                    policy=None, device="cpu", level_overrides=None):
    """Record transitions labeled by the scripted policy.

    With policy=None the scripted policy also acts (clean witness). Otherwise the
    model acts (argmax actions) while the scripted policy only labels the visited
    states, so compounding errors are corrected where they actually occur (DAgger).
    """
    data = {key: [] for key in ("ol", "os", "state", "al", "as", "ret")}
    level_overrides = level_overrides or {}
    first = level_overrides.get(levels[0])
    env = ShadowDuoParallelEnv(levels[0], observation_mode=observation_mode,
                               reward_mode=reward_mode, reward_gamma=reward_gamma)
    if first is not None:
        env.level_id = levels[0]
        env.world = World(levels[0], level_override=first)
    episode = 0
    while len(data["al"]) < steps or episode < len(levels):
        if episode and len(levels) > 1:
            level_id = levels[episode % len(levels)]
            env.set_level(level_id, level_overrides.get(level_id))
        obs, _ = env.reset(seed=seed * 100000 + episode)
        rows = []
        while env.agents:
            labels = scripted_actions(env.world)
            if policy is None:
                actions = labels
            else:
                with torch.no_grad():
                    al = policy.light(torch.as_tensor(obs["light"], device=device)).argmax()
                    ash = policy.shadow(torch.as_tensor(obs["shadow"], device=device)).argmax()
                actions = {"light": int(al), "shadow": int(ash)}
            rows.append([obs["light"], obs["shadow"], env.state(),
                         labels["light"], labels["shadow"], 0.0])
            obs, rewards, _, _, _ = env.step(actions)
            rows[-1][5] = rewards["light"]
        if policy is None and not env.world.success:
            env.close()
            raise RuntimeError(f"Scripted witness failed for {env.level_id}; refusing incomplete BC data")
        g = 0.0
        for row in reversed(rows):
            g = row[5] + reward_gamma * g
            row[5] = g
        for row in rows:
            for key, value in zip(("ol", "os", "state", "al", "as", "ret"), row):
                data[key].append(value)
        episode += 1
    env.close()
    return data, episode


def _fit(model, optimizer, tensors, epochs, minibatch_size):
    count = len(tensors["al"])
    stats = []
    weights = {}
    for key, size in (("al", 9), ("as", 6)):
        counts = torch.bincount(tensors[key], minlength=size).float()
        weights[key] = counts.clamp_min(1).reciprocal()
    for _ in range(epochs):
        for ids in torch.randperm(count, device=tensors["al"].device).split(minibatch_size):
            policy_loss = 0.0
            for actor, obs_key, act_key in ((model.light, "ol", "al"), (model.shadow, "os", "as")):
                dist = Categorical(logits=actor(tensors[obs_key][ids]))
                labels = tensors[act_key][ids]
                weight = weights[act_key][labels]
                policy_loss = policy_loss - (weight * dist.log_prob(labels)).sum() / weight.sum()
            vl, vs = model.values(tensors["ol"][ids], tensors["os"][ids], tensors["state"][ids])
            value_loss = ((vl - tensors["ret"][ids]) ** 2).mean()
            loss = policy_loss + 0.5 * value_loss
            optimizer.zero_grad()
            loss.backward()
            # Critics must not shrink the actor update through a shared clipping norm.
            for module in (model.light, model.shadow, model.critic):
                torch.nn.utils.clip_grad_norm_(module.parameters(), 0.5)
            optimizer.step()
            stats.append((policy_loss.item(), value_loss.item()))
    return stats


def _validation_scores(result):
    """Accept per-level callbacks and the original scalar validation API."""
    if isinstance(result, dict):
        if not result:
            raise ValueError("BC validation must include at least one level")
        return {str(level): float(score) for level, score in result.items()}
    return {"aggregate": float(result)}


def _diagnostics(model, packed, minibatch_size):
    """Measure the restored model on the entire final aggregated dataset."""
    accuracy = {}
    policy_loss = 0.0
    count = len(packed["al"])
    with torch.no_grad():
        for name, actor, obs_key, act_key, size in (
                ("light", model.light, "ol", "al", 9),
                ("shadow", model.shadow, "os", "as", 6)):
            labels = packed[act_key]
            counts = torch.bincount(labels, minlength=size).float()
            weights = counts.clamp_min(1).reciprocal()
            loss_sum = weight_sum = 0.0
            correct = torch.zeros(size, device=labels.device)
            for start in range(0, count, minibatch_size):
                batch_labels = labels[start:start+minibatch_size]
                logits = actor(packed[obs_key][start:start+minibatch_size])
                weight = weights[batch_labels]
                loss_sum += float((-Categorical(logits=logits).log_prob(batch_labels)*weight).sum())
                weight_sum += float(weight.sum())
                matches = logits.argmax(-1) == batch_labels
                correct += torch.bincount(batch_labels[matches], minlength=size)
            policy_loss += loss_sum / weight_sum
            accuracy[name] = {str(action): float(correct[action]/counts[action])
                              for action in range(size) if counts[action] > 0}
        value_sum = 0.0
        for start in range(0, count, minibatch_size):
            end = start+minibatch_size
            value, _ = model.values(packed["ol"][start:end], packed["os"][start:end],
                                    packed["state"][start:end])
            value_sum += float(((value-packed["ret"][start:end])**2).sum())
    return {"policy_loss": policy_loss, "value_loss": value_sum/count, "action_accuracy": accuracy}


def behavior_clone(model, optimizer, levels, steps, seed=0, device="cpu",
                   observation_mode="global", reward_mode="dense", gamma=0.99,
                   epochs=5, minibatch_size=512, learning_rate=1e-3,
                   dagger_rounds=3, dagger_epochs=20, validation_fn=None,
                   entrance_validation_fn=None, min_success=0.8):
    """Supervised warm-start of both actors (and critics) on witness transitions."""
    data = {key: [] for key in ("ol", "os", "state", "al", "as", "ret")}
    episodes = 0
    witness_steps = []
    stages = (1, 2, 4, 7)
    per_route_steps = max(1, (steps + len(stages) * len(levels) - 1) // (len(stages) * len(levels)))
    for stage_index, count in enumerate(stages):
        for level_index, level_id in enumerate(levels):
            stage_level = f"{level_id}@{count}"
            episode_data, episode_count = collect_witness(
                (stage_level,), per_route_steps, seed + stage_index * 100 + level_index,
                observation_mode, reward_mode, gamma, device=device)
            for key in data:
                data[key].extend(episode_data[key])
            episodes += episode_count
            witness_steps.append({"level": stage_level, "episodes": episode_count,
                                  "transitions": len(episode_data["al"])})
    stats = []

    def tensors():
        packed = {key: torch.as_tensor(np.asarray(value), dtype=torch.float32, device=device)
                  for key, value in data.items()}
        packed["al"] = packed["al"].long()
        packed["as"] = packed["as"].long()
        return packed

    bc_optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    packed = tensors()
    stats += _fit(model, bc_optimizer, packed, epochs, minibatch_size)
    print(json.dumps({"event": "bc_witness_fit", "transitions": len(data["al"]),
                      "epochs": epochs}), flush=True)
    best_key = None
    best_round = None
    best_model = None
    validations = []

    def validate(round_index, fit_stats):
        nonlocal best_key, best_round, best_model
        entrance = _validation_scores(entrance_validation_fn()) if entrance_validation_fn else {}
        final = _validation_scores(validation_fn()) if validation_fn else {}
        entry_min = min(entrance.values()) if entrance else None
        entry_mean = float(np.mean(list(entrance.values()))) if entrance else None
        final_mean = float(np.mean(list(final.values()))) if final else None
        passed = entry_min >= min_success if entrance else True
        # An admissible candidate always outranks an inadmissible one. If none
        # passes, retain the most capable entrance policy for useful diagnostics.
        if entrance:
            key = ((1, final_mean if final else entry_mean, entry_min, entry_mean) if passed
                   else (0, entry_min, entry_mean, final_mean if final else -1.0))
        else:
            key = (final_mean,) if final else (round_index,)
        improved = best_key is None or key > best_key
        if improved:
            best_key, best_round = key, round_index
            best_model = copy.deepcopy(model.state_dict())
        record = {"round": round_index, "transitions": len(data["al"]),
                  "entrance_per_level": entrance, "entrance_mean_success": entry_mean,
                  "entrance_min_success": entry_min, "entrance_passed": passed,
                  "final_per_level": final, "final_mean_success": final_mean,
                  "improved": improved,
                  "fit_tail_policy_loss": float(np.mean([s[0] for s in fit_stats[-50:]])) if fit_stats else None,
                  "fit_tail_value_loss": float(np.mean([s[1] for s in fit_stats[-50:]])) if fit_stats else None}
        validations.append(record)
        print(json.dumps({"event": "bc_validation", **record, "selected_round": best_round}), flush=True)

    validate(0, stats)
    for round_index in range(dagger_rounds):
        for count in stages:
            more, extra = collect_witness(
                tuple(f"{level_id}@{count}" for level_id in levels),
                max(steps // 4, 1), seed + 10000 + round_index * 100 + count,
                observation_mode, reward_mode, gamma, policy=model, device=device)
            for key in data:
                data[key].extend(more[key])
            episodes += extra
        packed = tensors()
        stats = _fit(model, bc_optimizer, packed, dagger_epochs, minibatch_size)
        print(json.dumps({"event": "bc_dagger_fit", "round": round_index + 1,
                          "transitions": len(data["al"]), "epochs": dagger_epochs}), flush=True)
        validate(round_index+1, stats)
    model.load_state_dict(best_model)
    diagnostics = _diagnostics(model, packed, minibatch_size)
    for record in validations:
        record["selected"] = record["round"] == best_round
    return {"levels": list(levels), "episodes": episodes, "transitions": len(data["al"]),
            "requested_transitions": steps, "witnesses": witness_steps, "dagger_rounds": dagger_rounds,
            "learning_rate": learning_rate, **diagnostics,
            "selected_round": best_round, "round_validations": validations,
            "round_validation_success": [r["final_mean_success"] for r in validations] if validation_fn else [],
            "round_entrance_success": [r["entrance_mean_success"] for r in validations] if entrance_validation_fn else [],
            "selection_rule": ("entrance_minimum_then_final_mean" if entrance_validation_fn
                               else "final_mean" if validation_fn else "last_round"),
            "diagnostic_dataset": "all_collected_witness_and_dagger_transitions",
            "diagnostic_round": best_round,
            "last_fit_policy_loss": float(np.mean([s[0] for s in stats[-50:]])) if stats else None,
            "last_fit_value_loss": float(np.mean([s[1] for s in stats[-50:]])) if stats else None}
