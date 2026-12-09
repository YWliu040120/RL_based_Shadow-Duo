"""Watch the scripted or trained AI play a level."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pygame

from shadow_duo.agents.scripted_agent import scripted_actions
from shadow_duo.envs import ShadowDuoParallelEnv
from evaluate import load_policy, policy_actions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", default="D01")
    parser.add_argument("--checkpoint")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    model = load_policy(args.checkpoint) if args.checkpoint else None
    pygame.init()
    observation_mode = getattr(model, "checkpoint_config", {}).get("observation_mode", "global") if model else "global"
    env = ShadowDuoParallelEnv(args.level, render_mode="human", observation_mode=observation_mode)
    obs, _ = env.reset(seed=args.seed)
    clock = pygame.time.Clock()
    try:
        while env.agents:
            if any(event.type == pygame.QUIT or
                   (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE)
                   for event in pygame.event.get()):
                break
            actions = policy_actions(model, obs, env.state()) if model else scripted_actions(env.world)
            obs, _, _, _, _ = env.step(actions)
            env.render()
            clock.tick(15)
    finally:
        env.close()
        pygame.quit()


if __name__ == "__main__":
    main()
