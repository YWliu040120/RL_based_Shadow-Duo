import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from shadow_duo.envs import ShadowDuoParallelEnv
from shadow_duo.agents.scripted_agent import scripted_actions


def load_policy(checkpoint):
    import torch
    from shadow_duo.agents.networks import PolicyBundle
    data = torch.load(checkpoint, map_location="cpu", weights_only=False)
    observation_dim = data["model"]["light.0.weight"].shape[1]
    model = PolicyBundle(data["config"]["algorithm"], observation_dim=observation_dim)
    model.load_state_dict(data["model"])
    model.checkpoint_config = data.get("config", {})
    model.eval()
    return model


def policy_actions(model, obs, state=None):
    import torch
    dim = model.observation_dim
    if len(obs["light"]) != dim:
        raise ValueError("Checkpoint observation dimension does not match the diverse environment")
    with torch.no_grad():
        return {"light": model.light(torch.as_tensor(obs["light"][:dim])).argmax().item(),
                "shadow": model.shadow(torch.as_tensor(obs["shadow"][:dim])).argmax().item()}


def evaluate(level="D01", episodes=100, split="test", policy="scripted", checkpoint=None, seed=0,
             observation_mode=None, reward_mode=None, ablation="none"):
    if checkpoint:
        model = load_policy(checkpoint)
    else:
        model = None
    if observation_mode is None:
        observation_mode = getattr(model, "checkpoint_config", {}).get("observation_mode", "global") if model else None
    if reward_mode is None:
        reward_mode = getattr(model, "checkpoint_config", {}).get("reward_mode", "dense") if model else "dense"
    reward_gamma = getattr(model, "checkpoint_config", {}).get("gamma", 0.99) if model else 0.99
    env = ShadowDuoParallelEnv(level, observation_mode=observation_mode,
                               reward_mode=reward_mode, reward_gamma=reward_gamma)
    observation_mode = env.observation_mode
    rng = np.random.default_rng(seed)
    records = []
    offset = {"train": 0, "validation": 10000, "test": 20000}[split]
    rejected = 0
    for episode in range(episodes):
        obs, _ = env.reset(seed=offset + seed * 1000 + episode)
        rejected += env.world.level.get("generation", {}).get("rejected_before_accept", 0)
        team_return = 0.0
        shadow_use = 0
        while env.agents:
            if model is not None:
                actions = policy_actions(model, obs, env.state())
            elif policy == "scripted":
                actions = scripted_actions(env.world)
            else:
                actions = {agent:int(rng.integers(env.action_space(agent).n)) for agent in env.possible_agents}
            if ablation == "fixed_light":
                actions["light"] = 4
            elif ablation == "fixed_shadow":
                actions["shadow"] = 2
            obs, reward, term, trunc, info = env.step(actions)
            team_return += reward["light"]
            shadow_use += env.world.support in env.world.platforms
        w = env.world
        gem_rate=len(w.collected)/max(1,len(w.level["gems"]))
        if w.level.get("planning_version"):
            # Alternative branch gems are optional. Report collected gems on
            # completed nodes; route completion separately captures failure.
            chosen=[n["gem_id"] for n in w.level["route"] if n["id"] in w.visited_nodes]
            gem_rate=sum(g in w.collected for g in chosen)/max(1,len(chosen))
        records.append({"success": w.success, "death": w.dead, "timeout": not (w.success or w.dead),
                        "steps": w.episode_step, "team_return": team_return,
                        "gem_rate": gem_rate,
                        "route_progress":w.route_progress(),
                        "energy_used":getattr(w,"energy_used",0.),
                        "energy_recharged":getattr(w,"energy_recharged",0.),
                        "energy_from_gems":getattr(w,"energy_from_gems",0.),
                        "shadow_use_rate": shadow_use / w.episode_step})
    env.close()
    successful = [r["steps"] for r in records if r["success"]]
    result = {"level": level, "split": split, "episodes": episodes, "policy": policy if model is None else str(checkpoint),
              "seed": seed, "observation_mode": observation_mode, "reward_mode": reward_mode,
              "ablation": ablation,
              "success_rate": float(np.mean([r["success"] for r in records])),
              "team_return": float(np.mean([r["team_return"] for r in records])),
              "completion_steps_mean": float(np.mean(successful)) if successful else None,
              "completion_steps_median": float(np.median(successful)) if successful else None,
              "death_rate": float(np.mean([r["death"] for r in records])),
              "timeout_rate": float(np.mean([r["timeout"] for r in records])),
              "gem_collection_rate": float(np.mean([r["gem_rate"] for r in records])),
              "shadow_use_rate": float(np.mean([r["shadow_use_rate"] for r in records])),
              "generation_rejection_rate": rejected / (rejected + episodes) if level.split("@")[0] in ("D08","D14") else None}
    if env.world.level.get("planning_version"):
        result.update(route_completion_rate=float(np.mean([r["route_progress"] for r in records])),
                      energy_used_mean=float(np.mean([r["energy_used"] for r in records])),
                      energy_recharged_mean=float(np.mean([r["energy_recharged"] for r in records])),
                      energy_from_gems_mean=float(np.mean([r["energy_from_gems"] for r in records])),
                      gem_metric="collected gems on completed chosen-route nodes; unvisited branches excluded")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint")
    parser.add_argument("--policy", choices=["scripted", "random"], default="scripted")
    parser.add_argument("--split", choices=["train", "validation", "test"], default="test")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--level", default="D01")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--observation-mode", choices=["global", "mechanics", "planning"])
    parser.add_argument("--reward-mode", choices=["dense", "sparse", "potential"])
    parser.add_argument("--ablation", choices=["none", "fixed_light", "fixed_shadow"], default="none")
    args = parser.parse_args()
    print(json.dumps(evaluate(**vars(args)), indent=2))
