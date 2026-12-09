"""Plot actual training log values; no synthetic points."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", nargs="+", help="train.jsonl files")
    parser.add_argument("--output", default="training_curves.png")
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for log in args.logs:
        rows = [json.loads(line) for line in Path(log).read_text().splitlines() if line.strip()]
        if not rows:
            continue
        label = str(Path(log).parent)
        steps = [row["team_steps"] for row in rows]
        axes[0].plot(steps, [row["validation_success_rate"] for row in rows], label=label)
        axes[1].plot(steps, [row["loss"] for row in rows], label=label)
    axes[0].set_ylabel("Validation success rate")
    axes[1].set_ylabel("PPO loss")
    axes[1].set_xlabel("Team environment steps")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(args.output, dpi=160)
    print(args.output)


if __name__ == "__main__":
    main()
