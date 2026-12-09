"""Aggregate per-model results; a training seed is the independent unit."""
import statistics


METRICS = ("success_rate", "team_return", "completion_steps_mean", "death_rate",
           "timeout_rate", "gem_collection_rate", "shadow_use_rate", "generation_rejection_rate")


def summarize_runs(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["algorithm"], row["level"], row["ablation"]), []).append(row)
    summary = []
    for (algorithm, level, ablation), items in sorted(groups.items()):
        result = {"algorithm": algorithm, "level": level, "ablation": ablation,
                  "training_seeds": len(items)}
        for metric in METRICS:
            values = [row[metric] for row in items if row[metric] is not None]
            result[f"{metric}_mean"] = statistics.mean(values) if values else None
            result[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0 if values else None
        summary.append(result)
    return summary
