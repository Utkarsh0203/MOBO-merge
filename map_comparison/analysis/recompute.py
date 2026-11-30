#!/usr/bin/env python3
"""Rebuild the AB MAP-comparison tables (Tables 2-3) and validation curves from measured scores only.

Run with Python's standard library; plotting is a separate entry point.
Every input is read-only. Only seeds 42, 43, 44 and the active bo directories
are eligible. Fail on incomplete runs or ambiguous validation/test mappings.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAP_ROOT = HERE.parent                # map_comparison
REPO_ROOT = HERE.parents[1]
MOBO_ACQUISITIONS = 100              # every MOBO run in the comparison
SEEDS = (42, 43, 44)
MODELS = {"qwen3_4b": "Qwen3-4B", "llama3_8b": "Llama-3.1-8B"}
METHODS = {"mobo": "MOBO (NEHVI)", "plain": "Plain MAP", "bayesian": "Bayesian MAP"}
REFERENCES = {"qwen3_4b": (0.32, 0.64), "llama3_8b": (0.31, 0.48)}
OBJECTIVES = ("ifeval", "gsm8k")
EXPERIMENTS = {"task_arithmetic": 2, "linear": 3}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b):
    return math.isclose(a, b, rel_tol=0, abs_tol=1e-12)


def nondominated_indices(points):
    """Maximization; retain distinct candidates tied in validation scores."""
    return [i for i, p in enumerate(points) if not any(
        all(a >= b for a, b in zip(q, p)) and any(a > b for a, b in zip(q, p))
        for q in points)]


def hypervolume(points, reference):
    """Exact union area of maximization rectangles, in raw score fractions."""
    require(len(reference) == 2, "Only two-objective AB runs are supported")
    for p in points:
        require(len(p) == 2 and all(math.isfinite(v) and 0 <= v <= 1 for v in p),
                f"Invalid measured objective vector: {p}")
    eligible = sorted({tuple(p) for p in points
                       if p[0] > reference[0] and p[1] > reference[1]}, reverse=True)
    height = reference[1]
    areas = []
    for x, y in eligible:
        if y > height:
            areas.append((x - reference[0]) * (y - height))
            height = y
    return math.fsum(areas)


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def fingerprint(path):
    return {"path": str(path.resolve().relative_to(REPO_ROOT)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def vector(row, prefix, suffix=""):
    return tuple(float(row[f"{prefix}{obj}{suffix}"]) for obj in OBJECTIVES)


def check_objectives(config, *, mobo, seed=42):
    require(tuple(o["name"] for o in config["objectives"]) == OBJECTIVES,
            "Objective ordering is not IFEval/GSM8K")
    for obj in config["objectives"]:
        require(obj["split_seed"] == 4203 and close(obj["split_ratio"], 0.3),
                "Unexpected benchmark partition")
        if mobo:
            require(obj["split_partition"] == "primary" and obj["seed"] == seed,
                    "Unexpected MOBO validation partition or evaluation seed")


def load_map(model, experiment, method, seed):
    suffix = "_linear" if experiment == "linear" else ""
    directory = MAP_ROOT / f"results/map_llm/{model}_ab{suffix}/seed-{seed}/{method}"
    paths = [directory / n for n in ("run_config.json", "status.json", "evaluations.jsonl",
                                     "pareto_evaluations.csv", "summary.json")]
    manifest, status, summary = read_json(paths[0]), read_json(paths[1]), read_json(paths[4])
    cfg = manifest["config"]
    ref = REFERENCES[model]
    require(status["state"] == "completed", f"Incomplete MAP run: {directory}")
    require(cfg["map"]["seed"] == seed and cfg["evaluation"]["seed"] == 42,
            f"Unexpected MAP seeds: {directory}")
    require(tuple(cfg["map"]["ref_point"]) == ref, f"Reference mismatch: {directory}")
    require(cfg["merge"]["strategy"] == experiment, f"Merge-space mismatch: {directory}")
    check_objectives(cfg, mobo=False)
    records = [json.loads(line) for line in paths[2].read_text().splitlines() if line.strip()]
    processes = {}
    for row in records:
        require(row["search_seed"] == seed and row["evaluation_seed"] == 42,
                f"Mixed seeds in {paths[2]}")
        key = row["candidate_evaluation_id"]
        process = processes.setdefault(key, {"phase": row["phase"], "coefficients": tuple(row["coefficients"]),
                                            "first_timestamp": row["timestamp_utc"], "values": {}})
        require(process["phase"] == row["phase"] and process["coefficients"] == tuple(row["coefficients"]),
                f"Inconsistent candidate process: {key}")
        slot = (row["partition"], row["objective"])
        require(slot not in process["values"], f"Duplicate measurement: {directory} {key} {slot}")
        process["values"][slot] = float(row["value"])
    ordered = sorted(processes.values(), key=lambda p: p["first_timestamp"])
    final_phase = f"{method}-pareto"
    finals = [p for p in ordered if p["phase"] == final_phase]
    require(len(finals) == cfg["map"]["pareto_eval_points"] == 25,
            f"Expected exactly25 final candidate processes: {directory}")
    require(ordered[-25:] == finals, f"Final25 are not the last25 processes: {directory}")
    table = read_csv(paths[3])
    require(len(table) == 25, f"Final-candidate CSV must have25 rows: {paths[3]}")
    # Linear JSONL stores the single search parameter alpha; the CSV also
    # exposes the two derived expert weights [alpha, 1-alpha].
    coefficient_columns = (["alpha"] if experiment == "linear" else
                           [c for c in table[0] if c.startswith("coefficient_")])
    table_by_coeff = {tuple(float(r[c]) for c in coefficient_columns): r for r in table}
    require(len(table_by_coeff) == 25, f"Duplicate final coefficients: {directory}")
    validation, test = [], []
    for p in finals:
        require(set(p["values"]) == {(part, obj) for part in ("primary", "complement") for obj in OBJECTIVES},
                f"Incomplete final vector: {directory}")
        v = tuple(p["values"][("primary", obj)] for obj in OBJECTIVES)
        t = tuple(p["values"][("complement", obj)] for obj in OBJECTIVES)
        csv_row = table_by_coeff[p["coefficients"]]
        require(all(close(a,b) for a,b in zip(v + t, vector(csv_row,"primary_") + vector(csv_row,"complement_"))),
                f"JSONL/CSV score mismatch: {directory}")
        validation.append(v)
        test.append(t)
    selected = nondominated_indices(validation)
    heldout = [test[i] for i in selected]
    val_hv, test_hv = hypervolume(validation, ref), hypervolume(heldout, ref)
    require(close(val_hv, summary["hypervolume"]["primary"])
            and close(test_hv, summary["hypervolume"]["complement"]),
            f"Recomputed/saved-summary mismatch: {directory}")
    phase_counts = Counter(p["phase"] for p in ordered)
    if method == "plain":
        expected_training = cfg["map"]["plain_points"]
    else:
        initial_count = phase_counts["bayesian-initial"]
        rounds = cfg["map"]["bayesian_iterations"] - (initial_count - cfg["map"]["bayesian_initial_points"])
        for n in range(1, rounds + 1):
            for obj in OBJECTIVES:
                require(phase_counts[f"bayesian-update-{n}-{obj}"] == cfg["map"]["bayesian_update_points"],
                        f"Incomplete Bayesian update round: {directory} {n} {obj}")
        expected_training = initial_count + 2 * rounds * cfg["map"]["bayesian_update_points"]
    require(len(ordered) == expected_training + 25, f"Budget mismatch: {directory}")
    candidates = [{"candidate_index": len(ordered)-25+i+1, "parameters": list(p["coefficients"]),
                   "validation": validation[i], "test": test[i], "selected_on_validation": i in selected}
                  for i,p in enumerate(finals)]
    curves = {}
    for scope in ("final25", "all_candidates"):
        points, progress = [], [0.0]
        for p in ordered:
            if (scope == "all_candidates" or p["phase"] == final_phase) and all(
                    ("primary", obj) in p["values"] for obj in OBJECTIVES):
                points.append(tuple(p["values"][("primary", obj)] for obj in OBJECTIVES))
            progress.append(hypervolume(points, ref))
        curves[scope] = progress
    require(close(curves["final25"][-1], val_hv), "Final curve/table eligibility mismatch")
    return {"experiment": experiment, "model": model, "method": method, "seed": seed,
            "merge_evaluations": len(ordered), "candidate_pool_size": 25,
            "validation_front_size": len(selected), "validation_hv": val_hv, "test_hv": test_hv,
            "new_materialized_merges": len({r["candidate_evaluation_id"] for r in records if r.get("merge_materialized")}),
            "training_phase_counts": dict(phase_counts),
            "candidates": candidates, "curves": curves, "sources": [fingerprint(p) for p in paths]}


def load_mobo(root, model, experiment, seed):
    family = {"qwen3_4b": "qwen3_4B", "llama3_8b": "llama3_8B"}[model]
    strategy = "tv_linear" if experiment == "task_arithmetic" else "linear"
    directory = root / f"results/{family}_all/{strategy}/AB/bo"
    paths = list(directory.glob(f"*_s{seed}_*__progress_*.csv"))
    require(len(paths) == 1, f"Expected unique MOBO run seed{seed}: {paths}")
    source = paths[0]
    configs = sorted((directory / "configs").glob(f"*_s{seed}_*.json"))
    require(bool(configs), f"Missing config snapshot: {directory}, seed {seed}")
    snapshot = read_json(configs[0])
    require(all(read_json(path) == snapshot for path in configs[1:]),
            f"Conflicting config snapshots: {configs}")
    result_path = directory / (source.name.split("__progress_")[0] + ".json")
    # The released tree keeps the progress CSVs but not the result JSONs. When
    # the JSON is absent, the per-seed config snapshot supplies the settings.
    result = read_json(result_path) if result_path.exists() else None
    cfg = result["config"] if result else snapshot
    ref = REFERENCES[model]
    require(cfg["bo"]["seed"] == seed and tuple(cfg["bo"]["ref_point"]) == ref,
            f"MOBO reference/seed mismatch: {source}")
    check_objectives(snapshot, mobo=True, seed=seed)
    rows = read_csv(source)
    n_iter = cfg["bo"]["n_iter"] if result else MOBO_ACQUISITIONS
    require(len(rows) == cfg["bo"]["n_init"] + n_iter * cfg["bo"]["q"],
            f"Incomplete MOBO run: {source}")
    validation = [vector(row, "obj_") for row in rows]
    selected = nondominated_indices(validation)
    test_path = directory / "test" / f"{source.stem}__pareto_test.csv"
    test_rows = read_csv(test_path)
    # source_row is one-based over data rows (excluding the CSV header).
    by_source_row = {int(row["source_row"])-1: row for row in test_rows}
    require(len(test_rows) == len(by_source_row), f"Duplicate test candidate: {test_path}")
    require(set(by_source_row) == set(selected), f"Test coverage differs from validation front: {test_path}")
    test = {}
    for index, row in by_source_row.items():
        original = rows[index]
        require(Path(row["source_csv"]).name == source.name and row["key"] == original["key"]
                and row["config_signature"] == original["config_signature"],
                f"Wrong test/validation candidate mapping: {test_path}:{index}")
        require(all(close(a,b) for a,b in zip(vector(row,"obj_"), validation[index])),
                f"Test CSV validation values disagree: {test_path}:{index}")
        settings = json.loads(row["test_record_json"])["pareto_test_config"]["objective_settings"]
        for obj in settings:
            require(obj["split_partition"] == "complement" and obj["split_seed"] == 4203
                    and close(obj["split_ratio"], 0.3) and obj["seed"] == seed,
                    f"Unexpected held-out evaluation settings: {test_path}")
        test[index] = vector(row, "obj_", "_test")
        measured = {o["objective"]: o["value"] for o in json.loads(row["test_record_json"])["objectives"]}
        require(all(close(test[index][j], measured[obj]) for j,obj in enumerate(OBJECTIVES)),
                f"Test score/embedded evaluation mismatch: {test_path}:{index}")
    # The historical linear result JSON can contain extra cached/model points.
    # The matched progress/test CSV pair defines this comparison's candidate pool.
    if result:
        require(all(any(all(close(a,b) for a,b in zip(point,saved)) for saved in result["all_Y"])
                    for point in validation), f"Progress scores absent from saved result: {source}")
    progress = [hypervolume(validation[:i], ref) for i in range(len(validation)+1)]
    candidates = [{"candidate_index": i+1, "parameters": json.loads(row["key"]),
                   "validation": validation[i], "test": test.get(i), "selected_on_validation": i in selected}
                  for i,row in enumerate(rows)]
    return {"experiment": experiment, "model": model, "method": "mobo", "seed": seed,
            "merge_evaluations": len(rows), "candidate_pool_size": len(rows),
            "validation_front_size": len(selected), "validation_hv": progress[-1],
            "test_hv": hypervolume(list(test.values()), ref),
            "snapshot_n_iter": snapshot["bo"]["n_iter"], "effective_n_iter": n_iter,
            "saved_result_point_count": len(result["all_Y"]) if result else None,
            "training_phase_counts": {"initial": cfg["bo"]["n_init"], "acquisition": cfg["bo"]["n_iter"]},
            "candidates": candidates, "curves": {"all_candidates": progress},
            "sources": [fingerprint(p) for p in (source, *configs, *([result_path] if result else []), test_path)]}


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(runs):
    rows = []
    for experiment in EXPERIMENTS:
        for method in METHODS:
            for model in MODELS:
                group = [r for r in runs if (r["experiment"],r["method"],r["model"]) == (experiment,method,model)]
                require(sorted(r["seed"] for r in group) == list(SEEDS), "Not exactly three seeds per cell")
                row = {"table": EXPERIMENTS[experiment], "experiment": experiment, "method": method,
                       "model": model, "n_seeds": 3, "seeds": "42,43,44"}
                for metric in ("test_hv", "validation_hv"):
                    values = [r[metric] for r in group]
                    row[f"{metric}_mean"] = statistics.mean(values)
                    row[f"{metric}_std"] = statistics.stdev(values)
                rows.append(row)
    return rows


def write_tables(summary):
    for experiment, number in EXPERIMENTS.items():
        subset = [r for r in summary if r["experiment"] == experiment]
        lookup = {(r["method"], r["model"]): r for r in subset}
        best = {model: max(lookup[method, model]["test_hv_mean"] for method in METHODS) for model in MODELS}
        md = ["| Pareto-search strategy | Qwen3-4B | Llama-3.1-8B |", "|---|---:|---:|"]
        tex = [r"\begin{table}[t]", r"\centering", r"\begin{tabular}{lcc}", r"\toprule",
               r"Pareto-search strategy & Qwen3-4B & Llama-3.1-8B \\", r"\midrule"]
        for method, label in METHODS.items():
            md_cells, tex_cells = [], []
            for model in MODELS:
                row = lookup[method, model]
                mean, std = row["test_hv_mean"], row["test_hv_std"]
                cell = f"{mean:.6f} ± {std:.6f}"
                md_cells.append(f"**{cell}**" if mean == best[model] else cell)
                tex_cell = f"{mean:.6f} \\pm {std:.6f}"
                tex_cells.append("$" + (r"\mathbf{"+tex_cell+"}" if mean == best[model] else tex_cell) + "$")
            md.append("| " + " | ".join([label] + md_cells) + " |")
            tex.append(" & ".join([label] + tex_cells) + r" \\")
        space = "MAP's task-arithmetic formulation" if experiment == "task_arithmetic" else r"the constraint $c_A+c_B=1$"
        caption = (f"Held-out hypervolume under {space} in the AB setting. Mean $\\pm$ sample standard deviation "
                   "over search seeds 42--44. Candidates are selected on validation scores; hypervolume is computed "
                   "from their held-out scores. MAP selection is restricted to its final 25 candidates. "
                   "Higher is better; compare methods within each model family.")
        tex += [r"\bottomrule", r"\end{tabular}", r"\caption{" + caption + "}",
                r"\label{tab:map_ab_" + experiment + "}", r"\end{table}"]
        (HERE/f"table{number}.md").write_text("\n".join(md)+"\n\nMean ± sample SD; seeds 42–44; validation-selected, test-scored.\n")
        (HERE/f"table{number}.tex").write_text("\n".join(tex)+"\n")
        write_csv(HERE/f"table{number}.csv", subset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bayopt-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args()
    runs = []
    for experiment in EXPERIMENTS:
        for model in MODELS:
            for seed in SEEDS:
                runs.append(load_mobo(args.bayopt_root.resolve(), model, experiment, seed))
                for method in ("plain", "bayesian"):
                    runs.append(load_map(model, experiment, method, seed))
    metrics, candidates, curves = [], [], []
    for run in runs:
        identity = {key: run[key] for key in ("experiment", "model", "method", "seed")}
        metrics.append({**identity, **{key:run[key] for key in ("merge_evaluations", "candidate_pool_size",
                        "validation_front_size", "validation_hv", "test_hv")}})
        for candidate in run["candidates"]:
            candidates.append({**identity, "candidate_index": candidate["candidate_index"],
                               "parameters": json.dumps(candidate["parameters"]),
                               "validation_ifeval": candidate["validation"][0], "validation_gsm8k": candidate["validation"][1],
                               "test_ifeval": candidate["test"][0] if candidate["test"] else "",
                               "test_gsm8k": candidate["test"][1] if candidate["test"] else "",
                               "selected_on_validation": candidate["selected_on_validation"]})
        for scope, values in run["curves"].items():
            for n,hv in enumerate(values):
                curves.append({**identity, "merge_evaluations": n, "validation_hv": hv, "scope": scope})
    summary = aggregate(runs)
    write_csv(HERE/"hv_by_seed.csv", metrics)
    write_csv(HERE/"hv_summary.csv", summary)
    write_csv(HERE/"candidates.csv", candidates)
    write_csv(HERE/"validation_selected_candidates.csv", [r for r in candidates if r["selected_on_validation"]])
    write_csv(HERE/"hv_curves.csv", curves)
    write_tables(summary)
    document = {"seeds": SEEDS, "reference_points": REFERENCES, "objective_order": OBJECTIVES,
                "test_selection": "Validation nondominated candidates, restricted to final25 for MAP; all observed candidates for MOBO",
                "standard_deviation": "Sample standard deviation across three independently computed seed HVs (ddof=1)",
                "curve_scopes": {"final25": "Only MAP final-phase candidates contribute; all earlier candidate processes count on x-axis",
                                 "all_candidates": "All fully measured validation vectors contribute; Bayesian single-objective updates count only on x-axis"},
                "runs": runs}
    (HERE/"audit.json").write_text(json.dumps(document,indent=2)+"\n")
    for number in (2,3):
        print(f"Table {number}")
        print((HERE/f"table{number}.md").read_text())
    print(f"Validated {len(runs)} complete runs; outputs in {HERE}")


if __name__ == "__main__":
    main()
