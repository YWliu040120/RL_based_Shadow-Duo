import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shadow_duo.envs import ShadowDuoParallelEnv
from shadow_duo.agents.scripted_agent import scripted_actions
from evaluate import load_policy, policy_actions
from shadow_duo.evaluation.replay import save_replay, replay


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint")
    parser.add_argument("--level", default="D01")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="demo.mp4")
    parser.add_argument("--save-actions", help="Also save a deterministic action replay as JSON")
    parser.add_argument("--replay", help="Render an existing action replay instead of a policy")
    args = parser.parse_args()
    import imageio.v2 as imageio
    with imageio.get_writer(args.output, fps=15, macro_block_size=1,
                            output_params=["-movflags", "+faststart"]) as writer:
        if args.replay:
            replay(args.replay, render_mode="rgb_array", frame_callback=writer.append_data)
        else:
            model = load_policy(args.checkpoint) if args.checkpoint else None
            observation_mode = getattr(model, "checkpoint_config", {}).get("observation_mode", "global") if model else None
            config = getattr(model, "checkpoint_config", {})
            env = ShadowDuoParallelEnv(args.level, render_mode="rgb_array", observation_mode=observation_mode,
                                       reward_mode=config.get("reward_mode", "dense"),
                                       reward_gamma=config.get("gamma", 0.99))
            obs, _ = env.reset(seed=args.seed)
            actions_record = []
            writer.append_data(env.render())
            while env.agents:
                actions = policy_actions(model, obs, env.state()) if model else scripted_actions(env.world)
                actions_record.append(actions)
                obs, _, _, _, _ = env.step(actions)
                writer.append_data(env.render())
            if args.save_actions:
                import json
                save_replay(args.save_actions, args.level, args.seed, actions_record, json.dumps(env.world.snapshot()))
            print(f"{args.level}: success={env.world.success}, steps={env.world.episode_step}")
            env.close()
    print(args.output)


if __name__ == "__main__":
    main()
