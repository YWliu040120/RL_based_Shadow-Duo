"""Draw a chart from a saved experiment summary, without generating data."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", default="docs/results/baselines_20261205/summary.json")
    parser.add_argument("--output", default="baseline_success.png")
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    levels = sorted({row["level"] for row in rows})
    algorithms = sorted({row["algorithm"] for row in rows})
    width = 0.8 / max(1, len(algorithms))
    fig, ax = plt.subplots(figsize=(9, 4))
    for index, algorithm in enumerate(algorithms):
        lookup = {row["level"]: row["success_rate_mean"] for row in rows if row["algorithm"] == algorithm}
        ax.bar([i - 0.4 + width * (index + 0.5) for i in range(len(levels))],
               [lookup.get(level, 0) for level in levels], width=width, label=algorithm)
    ax.set_xticks(range(len(levels)), levels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Success rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output, dpi=160)
    print(args.output)


if __name__ == "__main__":
    main()
