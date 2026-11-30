#!/usr/bin/env python3
"""Compute test hypervolumes and seed averages from saved CLIP results.

The main metric uses the validation-Pareto subset, as in the experiment runner.
For unfinished BO searches, post-hoc test scores under bo/test_all_points are
used and the validation-Pareto set is determined from the scored snapshot.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import statistics
import sys


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "results" / "clip-task-vector-v2"
TASK_COUNTS = (2, 4, 6, 8)
METHODS = ("bo", "map", "map_bayesian")
SEEDS = (42, 43, 44)


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def vector(record, tasks, split):
    measurements = record.get("measurements", {}).get(split, {})
    if not all(task in measurements for task in tasks):
        return None
    values = [float(measurements[task]["accuracy"]) for task in tasks]
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in values):
        raise ValueError(f"Invalid {split} accuracy in {record.get('id')}")
    return values


def seed_result(path, task_count, method, pareto_indices, hypervolume):
    if not (path / "state.json").exists():
        return None
    state = read(path / "state.json")
    metrics = read(path / "metrics.json")
    summary = read(path / "summary.json")
    tasks = metrics["objective_order"]
    if len(tasks) != task_count or summary["method"] != method:
        raise ValueError(f"Task or method mismatch: {path}")

    posthoc = path / "test_all_points"
    if method == "bo" and (posthoc / "state.json").exists():
        tested = read(posthoc / "state.json")
        if tested["configuration_id"] != state["configuration_id"]:
            raise ValueError(f"Post-hoc configuration differs from search: {posthoc}")
        reference = vector(tested["reference"], tasks, "test")
        records = tested["records"]
        source = "posthoc_all_points"
    else:
        reference = metrics["test_reference"]
        records = state["records"]
        source = "runner"
    if reference is None:
        return None
    if len(reference) != task_count:
        raise ValueError(f"Test reference has wrong dimension: {path}")

    # The runner scores BO's validation-Pareto set and MAP's final proposals.
    # Exclude any unrelated test observations in shared records for MAP.
    if method != "bo":
        allowed = set(state["frozen_final_ids"] or [])
        records = [record for record in records if record["id"] in allowed]
    complete = [record for record in records if vector(record, tasks, "test") is not None]
    if not complete:
        return None
    validation_complete = [record for record in complete
                           if vector(record, tasks, "validation") is not None]
    if len(validation_complete) != len(complete):
        raise ValueError(f"Test-scored points lack complete validation vectors: {path}")
    validation_vectors = [vector(record, tasks, "validation") for record in complete]
    selected = [complete[index] for index in pareto_indices(validation_vectors)]
    selected_hv = hypervolume([vector(record, tasks, "test") for record in selected], reference)
    all_hv = hypervolume([vector(record, tasks, "test") for record in complete], reference)

    # Reproduce the saved metric wherever the original final test pass completed.
    saved = metrics["test_final_hypervolume"]
    if source == "runner" and summary["test_hv_complete"]:
        if saved is None or not math.isclose(selected_hv, saved, rel_tol=1e-8, abs_tol=1e-12):
            raise ValueError(f"Recomputed HV disagrees with saved metric: {path}")
    return {"seed": int(summary["seed"]), "hv": selected_hv, "all_hv": all_hv,
            "test_vectors": len(complete), "selected_vectors": len(selected),
            "source": source, "search_status": summary["status"],
            "search_merges": summary["logical_search_merges"]}


def summarize(results, model, task_counts, seeds, pareto_indices, hypervolume):
    rows = []
    for task_count in task_counts:
        for method in METHODS:
            found = []
            for seed in seeds:
                path = results / model / f"{task_count}tasks" / f"seed_{seed}" / method
                result = seed_result(path, task_count, method, pareto_indices, hypervolume)
                if result is not None:
                    found.append(result)
            hv = [entry["hv"] for entry in found]
            all_hv = [entry["all_hv"] for entry in found]
            rows.append({
                "model": model, "tasks": task_count, "method": method, "split": "test",
                "n_seeds": len(found),
                "seeds": ",".join(str(entry["seed"]) for entry in found),
                "missing_seeds": ",".join(str(seed) for seed in seeds
                                          if seed not in {entry["seed"] for entry in found}),
                "mean_hv": statistics.mean(hv) if hv else "",
                "sample_sd_hv": statistics.stdev(hv) if len(hv) > 1 else "",
                "mean_all_tested_hv_diagnostic": statistics.mean(all_hv) if all_hv else "",
                "sample_sd_all_tested_hv_diagnostic": statistics.stdev(all_hv) if len(all_hv) > 1 else "",
                "per_seed_hv_json": json.dumps({str(entry["seed"]): entry["hv"] for entry in found},
                                                sort_keys=True),
                "per_seed_test_vectors_json": json.dumps(
                    {str(entry["seed"]): entry["test_vectors"] for entry in found}, sort_keys=True),
                "per_seed_selected_vectors_json": json.dumps(
                    {str(entry["seed"]): entry["selected_vectors"] for entry in found}, sort_keys=True),
                "per_seed_search_status_json": json.dumps(
                    {str(entry["seed"]): entry["search_status"] for entry in found}, sort_keys=True),
                "per_seed_search_merges_json": json.dumps(
                    {str(entry["seed"]): entry["search_merges"] for entry in found}, sort_keys=True),
                "per_seed_test_source_json": json.dumps(
                    {str(entry["seed"]): entry["source"] for entry in found}, sort_keys=True),
            })
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--model", default="ViT-B-32")
    parser.add_argument("--tasks", type=int, nargs="+", default=list(TASK_COUNTS),
                        choices=TASK_COUNTS)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--output", type=Path,
                        default=DEFAULT_RESULTS / "ViT-B-32" / "hypervolume_seed_means.csv")
    args = parser.parse_args(argv)
    if len(set(args.tasks)) != len(args.tasks) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Task counts and seeds must be unique")
    sys.path.insert(0, os.environ.get("MAP_ROOT", str(ROOT)))
    from clip_map_surrogate import hypervolume, pareto_indices
    rows = summarize(args.results_root, args.model, args.tasks, args.seeds,
                     pareto_indices, hypervolume)
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, output)
    print(f"Wrote {len(rows)} rows to {output}")
    for row in rows:
        print(f"{row['tasks']:>2} tasks  {row['method']:<12} "
              f"n={row['n_seeds']}  mean test HV={row['mean_hv']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
