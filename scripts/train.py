import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shadow_duo.training.ppo import train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["mappo"], default="mappo")
    parser.add_argument("--level", default="D01")
    parser.add_argument("--total-steps", type=int, default=20000)
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs" / "diverse_mappo.yaml"))
    parser.add_argument("--resume")
    parser.add_argument("--warm-start", help="Load weights only, then start a new optimizer and validation baseline")
    parser.add_argument("--output-dir", help="Run directory; use separate directories for reward/observation experiments")
    parser.add_argument("--curriculum", help="YAML curriculum configuration")
    parser.add_argument("--observation-mode", choices=["global", "mechanics", "planning"], default="global")
    parser.add_argument("--reward-mode", choices=["dense", "sparse", "potential"], default="potential")
    parser.add_argument("--bc-steps", type=int,
                        help="Behavior-clone the scripted witness for this many transitions before PPO")
    parser.add_argument("--bc-epochs", type=int)
    parser.add_argument("--rollout-steps", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--minibatch-size", type=int)
    parser.add_argument("--validation-episodes", type=int)
    parser.add_argument("--validation-interval", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--entropy-coef", type=float)
    parser.add_argument("--clip-eps", type=float)
    args = parser.parse_args()
    options = {}
    if args.config:
        import yaml
        options = yaml.safe_load(Path(args.config).read_text()) or {}
    if args.curriculum:
        import yaml
        options["curriculum"] = yaml.safe_load(Path(args.curriculum).read_text())
    for key in ("rollout_steps", "epochs", "minibatch_size", "validation_episodes",
                "validation_interval", "learning_rate", "entropy_coef", "clip_eps"):
        value = getattr(args, key)
        if value is not None:
            options[key] = value
    if args.bc_steps is not None:
        options["bc_steps"] = args.bc_steps
    if args.bc_epochs is not None:
        options["bc_epochs"] = args.bc_epochs
    bc_steps = options.pop("bc_steps", 0)
    bc_epochs = options.pop("bc_epochs", 5)
    train(algo=args.algo, level=args.level, total_steps=args.total_steps,
          num_envs=args.num_envs, seed=args.seed, resume=args.resume, warm_start=args.warm_start, device=args.device,
          observation_mode=args.observation_mode, reward_mode=args.reward_mode,
          bc_steps=bc_steps, bc_epochs=bc_epochs,
          checkpoint_dir=args.output_dir, **options)


if __name__ == "__main__":
    main()
