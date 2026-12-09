"""Portable action replay with deterministic end-state verification."""
import json
from pathlib import Path

from shadow_duo.envs import ShadowDuoParallelEnv


def save_replay(path, level, seed, actions, final_snapshot):
    payload = {"version": 1, "level": level, "seed": seed,
               "actions": actions, "final_snapshot": final_snapshot}
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def replay(path, render_mode=None, frame_callback=None):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    env = ShadowDuoParallelEnv(payload["level"], render_mode=render_mode)
    env.reset(seed=payload["seed"])
    if frame_callback:
        frame_callback(env.render())
    for actions in payload["actions"]:
        if not env.agents:
            raise ValueError("Replay contains actions after the episode ended")
        env.step(actions)
        if frame_callback:
            frame_callback(env.render())
    snapshot = json.dumps(env.world.snapshot())
    env.close()
    if snapshot != payload["final_snapshot"]:
        raise ValueError("Replay final state differs from the recording")
    return payload
