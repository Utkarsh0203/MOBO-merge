#!/usr/bin/env python3
"""Summarize CLIP preference-weighted test accuracy for 2, 4, and 6 tasks.

For each of 20 fixed random preferences, choose the tested candidate with the
highest weighted accuracy. The same preferences are used for all methods and
search seeds within a task setup. This selects on test, as requested by the
paper-style descriptive metric; it is not a held-out model-selection estimate.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import random
import statistics


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "results" / "clip-task-vector-v2"
METHODS = ("bo", "map", "map_bayesian")


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def preferences(count: int, task_count: int, seed: int) -> list[list[float]]:
    rng = random.Random(seed)  # Reset per task count, as in the original analysis.
    result = []
    for _ in range(count):
        components = [rng.random() for _ in range(task_count)]
        total = sum(components)
        result.append([value / total for value in components])
    return result


def tested_candidates(path: Path, task_count: int, method: str):
    state = load(path / "state.json")
    metrics = load(path / "metrics.json")
    summary = load(path / "summary.json")
    tasks = metrics["objective_order"]
    if len(tasks) != task_count or summary["method"] != method:
        raise ValueError(f"Task or method mismatch in {path}")

    posthoc = path / "test_all_points" / "state.json"
    if method == "bo" and posthoc.exists():
        tested = load(posthoc)
        if tested["configuration_id"] != state["configuration_id"]:
            raise ValueError(f"Post-hoc test scores belong to another configuration: {posthoc}")
        records = tested["records"]
        source = "posthoc_all_points"
    else:
        records = state["records"]
        source = "runner"
        if method != "bo":
            final_ids = set(state["frozen_final_ids"] or [])
            records = [record for record in records if record["id"] in final_ids]

    candidates = []
    for record in records:
        measured = record.get("measurements", {}).get("test", {})
        if not all(task in measured for task in tasks):
            continue
        accuracies = [float(measured[task]["accuracy"]) for task in tasks]
        if not all(math.isfinite(value) and 0 <= value <= 1 for value in accuracies):
            raise ValueError(f"Invalid test accuracy for {record['id']} in {path}")
        candidates.append((record["id"], accuracies))
    if not candidates:
        raise ValueError(f"No complete test-scored candidates in {path}")
    return tasks, candidates, summary["status"], source


def calculate(results_root: Path, model: str, task_counts, seeds, preference_seed, count):
    details = []
    aggregate = []
    saved_preferences = {}
    for task_count in task_counts:
        weights = preferences(count, task_count, preference_seed)
        saved_preferences[str(task_count)] = weights
        for method in METHODS:
            seed_scores = []
            candidate_counts = {}
            statuses = {}
            sources = {}
            for seed in seeds:
                path = results_root / model / f"{task_count}tasks" / f"seed_{seed}" / method
                tasks, candidates, status, source = tested_candidates(path, task_count, method)
                candidate_counts[str(seed)] = len(candidates)
                statuses[str(seed)] = status
                sources[str(seed)] = source
                scores = []
                for index, preference in enumerate(weights):
                    selected_id, selected_accuracy = max(
                        candidates,
                        key=lambda item: sum(w * a for w, a in zip(preference, item[1])))
                    score = 100 * sum(w * a for w, a in zip(preference, selected_accuracy))
                    scores.append(score)
                    details.append({
                        "model": model, "tasks": task_count, "method": method,
                        "search_seed": seed, "split": "test", "preference_seed": preference_seed,
                        "preference_index": index, "preference_weights_json": json.dumps(preference),
                        "task_order_json": json.dumps(tasks), "selected_candidate_id": selected_id,
                        "weighted_accuracy_percent": score, "candidate_count": len(candidates),
                        "search_status": status, "test_source": source,
                    })
                seed_scores.append((seed, statistics.mean(scores)))
            values = [score for _, score in seed_scores]
            aggregate.append({
                "model": model, "tasks": task_count, "method": method,
                "split": "test", "preference_seed": preference_seed,
                "n_preferences": count, "n_seeds": len(seed_scores),
                "seeds": ",".join(str(seed) for seed, _ in seed_scores),
                "mean_weighted_accuracy_percent": statistics.mean(values),
                "sample_sd_across_seeds_percent": statistics.stdev(values) if len(values) > 1 else "",
                "per_seed_mean_percent_json": json.dumps(dict(seed_scores), sort_keys=True),
                "per_seed_candidate_count_json": json.dumps(candidate_counts, sort_keys=True),
                "per_seed_search_status_json": json.dumps(statuses, sort_keys=True),
                "per_seed_test_source_json": json.dumps(sources, sort_keys=True),
            })
    return aggregate, details, saved_preferences


def write_csv(path: Path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--model", default="ViT-B-32")
    parser.add_argument("--tasks", type=int, nargs="+", default=[2, 4, 6], choices=(2, 4, 6))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--preference-seed", type=int, default=0)
    parser.add_argument("--n-preferences", type=int, default=20)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    if args.n_preferences < 1 or len(set(args.tasks)) != len(args.tasks) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Preferences must be positive; tasks and seeds must be unique")
    root = args.results_root.expanduser().resolve()
    output = (args.output_dir or root / args.model).expanduser().resolve()
    aggregate, details, weights = calculate(root, args.model, args.tasks, args.seeds,
                                             args.preference_seed, args.n_preferences)
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / "preference_weighted_accuracy_seed_means.csv"
    detail_path = output / "preference_weighted_accuracy_per_preference.csv"
    weights_path = output / "preference_weights.json"
    write_csv(summary_path, aggregate)
    write_csv(detail_path, details)
    temporary = weights_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps({"seed": args.preference_seed, "split": "test",
                                     "task_counts": weights}, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, weights_path)
    print(f"Saved {len(aggregate)} summaries to {summary_path}")
    print(f"Saved {len(details)} preference scores to {detail_path}")
    print(f"Saved fixed preferences to {weights_path}")
    for row in aggregate:
        print(f"{row['tasks']} tasks  {row['method']:<12}  "
              f"{row['mean_weighted_accuracy_percent']:.4f} ± "
              f"{row['sample_sd_across_seeds_percent']:.4f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
