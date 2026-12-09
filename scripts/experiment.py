"""Run real baseline/model evaluations and save per-run and aggregate tables."""
import argparse
import csv
import json
from pathlib import Path

from evaluate import evaluate
from shadow_duo.evaluation.metrics import summarize_runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--levels", nargs="+", default=[f"D{i:02d}" for i in range(1, 9)])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--model", action="append", default=[],
                        help="ALGORITHM:TRAIN_SEED:CHECKPOINT; repeat for each trained model")
    parser.add_argument("--ablation", choices=["none", "fixed_light", "fixed_shadow"], default="none")
    parser.add_argument("--output", default="runs/experiment")
    args = parser.parse_args()
    rows = []
    for level in args.levels:
        for policy in ("random", "scripted"):
            for seed in args.seeds:
                result = evaluate(level=level, episodes=args.episodes, split="test", policy=policy,
                                  seed=seed, ablation=args.ablation)
                rows.append({"algorithm": policy, "training_seed": seed, **result})
        for specification in args.model:
            algorithm, train_seed, checkpoint = specification.split(":", 2)
            result = evaluate(level=level, episodes=args.episodes, split="test",
                              checkpoint=checkpoint, seed=0, ablation=args.ablation)
            rows.append({"algorithm": algorithm, "training_seed": int(train_seed), **result})
    destination = Path(args.output)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "runs.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    summary = summarize_runs(rows)
    (destination / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (destination / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]) if summary else [])
        if summary:
            writer.writeheader()
            writer.writerows(summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
