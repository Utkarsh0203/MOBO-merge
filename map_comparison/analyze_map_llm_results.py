#!/usr/bin/env python3
"""Analyze complete or partial plain/Bayesian MAP LLM evaluation caches."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from map_llm.pareto import hypervolume as map_hypervolume



REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_EVALUATIONS = (
    REPO_ROOT
    / "results/map_llm/qwen3_4b_ab/seed-42/bayesian/evaluations.jsonl"
)
DEFAULT_CONFIG = DEFAULT_EVALUATIONS.with_name("run_config.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Calculate maximization hypervolumes and verify expected evaluation "
            "budgets for plain or Bayesian MAP records."
        )
    )
    parser.add_argument(
        "--evaluations",
        type=Path,
        default=DEFAULT_EVALUATIONS,
        help=f"evaluations.jsonl path (default: {DEFAULT_EVALUATIONS})",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"run_config.json path (default: {DEFAULT_CONFIG})",
    )
    parser.add_argument(
        "--reference",
        type=float,
        nargs="+",
        metavar="VALUE",
        help="Override the reference point with one value per objective",
    )
    parser.add_argument(
        "--show-front",
        action="store_true",
        help="Print every nondominated coefficient and objective pair",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable JSON instead of a text table",
    )
    return parser.parse_args()


def load_records(path: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    with path.expanduser().open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from error
    if not records:
        raise ValueError(f"No evaluation records found in {path}")
    return records


def load_run_metadata(
    path: Path,
) -> tuple[
    list[str], tuple[float, ...], str, dict[str, object], str, str, list[str]
]:
    with path.expanduser().open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    config = manifest["config"]
    objectives = [item["name"] for item in config["objectives"]]
    reference = tuple(float(value) for value in config["map"]["ref_point"])
    if len(reference) != len(objectives):
        raise ValueError("The reference point must contain one value per objective")
    method = str(manifest.get("method", path.expanduser().parent.name))
    if method not in {"plain", "bayesian"}:
        raise ValueError("The run manifest method must be 'plain' or 'bayesian'")
    strategy = config.get("merge", {}).get("strategy", "task_arithmetic")
    parameter_order = (
        ["alpha"] if strategy == "linear" else config["models"]["expert_names"]
    )
    return (
        objectives,
        reference,
        method,
        config["map"],
        str(manifest.get("active_config_sha256", "")),
        strategy,
        parameter_order,
    )


def nondominated(points: Iterable[Sequence[float]]) -> list[tuple[float, ...]]:
    unique = sorted({tuple(float(value) for value in point) for point in points})
    return [
        point
        for point in unique
        if not any(
            all(right >= left for right, left in zip(other, point))
            and any(right > left for right, left in zip(other, point))
            for other in unique
        )
    ]


def hypervolume_nd(
    points: Iterable[Sequence[float]], reference: tuple[float, ...]
) -> float:
    values = [tuple(float(value) for value in point) for point in points]
    if not values:
        return 0.0
    return map_hypervolume(np.asarray(values, dtype=float), reference)


def group_records(
    records: Sequence[dict[str, object]],
) -> dict[tuple[str, tuple[float, ...]], dict[tuple[str, str], float]]:
    grouped: dict[
        tuple[str, tuple[float, ...]], dict[tuple[str, str], float]
    ] = defaultdict(dict)
    for record in records:
        key = (
            str(record["phase"]),
            tuple(float(value) for value in record["coefficients"]),
        )
        grouped[key][
            (str(record["objective"]), str(record["partition"]))
        ] = float(record["value"])
    return grouped


def collect_set(
    grouped: dict[
        tuple[str, tuple[float, ...]], dict[tuple[str, str], float]
    ],
    *,
    phases: set[str],
    partition: str,
    objectives: Sequence[str],
) -> list[dict[str, object]]:
    collected: list[dict[str, object]] = []
    for (phase, coefficients), values in grouped.items():
        if phase not in phases:
            continue
        keys = [(objective, partition) for objective in objectives]
        if not all(key in values for key in keys):
            continue
        collected.append(
            {
                "phase": phase,
                "coefficients": coefficients,
                "objectives": tuple(values[key] for key in keys),
            }
        )
    return collected


def summarize_set(
    items: Sequence[dict[str, object]],
    reference: tuple[float, ...],
) -> dict[str, object]:
    by_coefficients = {tuple(item["coefficients"]): item for item in items}
    deduplicated = list(by_coefficients.values())
    objective_points = [item["objectives"] for item in deduplicated]
    front_values = set(nondominated(objective_points))
    front = [
        item for item in deduplicated if tuple(item["objectives"]) in front_values
    ]
    front.sort(key=lambda item: tuple(item["objectives"])[0], reverse=True)
    maximum_box = float(np.prod([1.0 - value for value in reference]))
    hv = hypervolume_nd(objective_points, reference)
    return {
        "candidate_count": len(deduplicated),
        "nondominated_count": len(front),
        "hypervolume": hv,
        "fraction_of_unit_box": hv / maximum_box if maximum_box > 0 else None,
        "front": [
            {
                "phase": item["phase"],
                "coefficients": list(item["coefficients"]),
                "objectives": list(item["objectives"]),
            }
            for item in front
        ],
    }


def complement_on_primary_front(
    primary_items: Sequence[dict[str, object]],
    complement_items: Sequence[dict[str, object]],
) -> tuple[list[dict[str, object]], list[tuple[float, ...]]]:
    """Keep complement scores only for primary-nondominated coefficients."""
    primary_front_values = set(
        nondominated(item["objectives"] for item in primary_items)
    )
    selected_coefficients = {
        tuple(item["coefficients"])
        for item in primary_items
        if tuple(item["objectives"]) in primary_front_values
    }
    complement_by_coefficients = {
        tuple(item["coefficients"]): item for item in complement_items
    }
    selected_complement = [
        complement_by_coefficients[coefficients]
        for coefficients in sorted(selected_coefficients)
        if coefficients in complement_by_coefficients
    ]
    missing = sorted(selected_coefficients - set(complement_by_coefficients))
    return selected_complement, missing


def main() -> None:
    arguments = parse_args()
    records = load_records(arguments.evaluations)
    (
        objectives,
        configured_reference,
        method,
        map_config,
        active_config_snapshot,
        merge_strategy,
        parameter_order,
    ) = load_run_metadata(arguments.config)
    reference = (
        tuple(arguments.reference)
        if arguments.reference is not None
        else configured_reference
    )
    if len(reference) != len(objectives):
        raise ValueError("--reference must provide one value per objective")
    grouped = group_records(records)
    available_phases = {phase for phase, _ in grouped}
    if method == "plain":
        training_phases = {"plain-training"}
    else:
        training_phases = {
            phase
            for phase in available_phases
            if phase == "bayesian-initial" or phase.startswith("bayesian-update-")
        }
    pareto_phase = f"{method}-pareto"

    training_primary = collect_set(
        grouped,
        phases=training_phases,
        partition="primary",
        objectives=objectives,
    )
    pareto_primary = collect_set(
        grouped,
        phases={pareto_phase},
        partition="primary",
        objectives=objectives,
    )
    pareto_complement = collect_set(
        grouped,
        phases={pareto_phase},
        partition="complement",
        objectives=objectives,
    )
    heldout_from_primary, primary_front_missing_heldout = (
        complement_on_primary_front(pareto_primary, pareto_complement)
    )

    sets = {
        f"{method}_training_complete_primary": summarize_set(
            training_primary, reference
        ),
        f"{method}_pareto_primary": summarize_set(pareto_primary, reference),
        "heldout_from_primary_front": summarize_set(
            heldout_from_primary, reference
        ),
        "complement_independent_diagnostic": summarize_set(
            pareto_complement, reference
        ),
        "all_measured_primary_union": summarize_set(
            training_primary + pareto_primary, reference
        ),
    }
    expected_keys = {
        (objective, partition)
        for objective in objectives
        for partition in ("primary", "complement")
    }
    incomplete_pareto = [
        {
            "coefficients": list(coefficients),
            "missing": [list(key) for key in sorted(expected_keys - set(values))],
        }
        for (phase, coefficients), values in grouped.items()
        if phase == pareto_phase and expected_keys - set(values)
    ]
    objective_count = len(objectives)
    if method == "plain":
        expected_training_records = (
            int(map_config.get("plain_points") or 30) * objective_count
        )
    else:
        dimension = len(parameter_order)
        minimum_initial = (
            4 if merge_strategy == "linear" else (dimension + 1) * (dimension + 2) // 2
        )
        initial = int(map_config.get("bayesian_initial_points") or minimum_initial)
        updates = (
            int(map_config["bayesian_iterations"])
            * int(map_config["bayesian_update_points"])
        )
        expected_training_records = objective_count * (initial + updates)
    target_pareto_candidates = int(map_config["pareto_eval_points"])
    method_root = arguments.evaluations.expanduser().resolve().parent
    summary_path = method_root / "summary.json"
    selected_pareto_candidates = target_pareto_candidates
    summary_manifest: dict[str, object] | None = None
    if summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as handle:
            loaded_summary = json.load(handle)
        summary_snapshot = str(loaded_summary.get("config_snapshot_sha256", ""))
        if not active_config_snapshot or summary_snapshot == active_config_snapshot:
            summary_manifest = loaded_summary
            selected_pareto_candidates = len(
                summary_manifest["evaluated_pareto_candidates"]["coefficients"]
            )
    expected_pareto_records = 2 * objective_count * selected_pareto_candidates
    if summary_manifest is not None:
        actual_training_records = sum(
            int(value)
            for value in summary_manifest["training_point_counts"].values()
        )
        actual_pareto_records = 2 * objective_count * selected_pareto_candidates
        budget_count_source = "active_summary"
    else:
        actual_training_records = sum(
            1
            for row in records
            if str(row["phase"]) in training_phases
        )
        actual_pareto_records = sum(
            1
            for row in records
            if str(row["phase"]) == pareto_phase
        )
    status_path = method_root / "status.json"
    run_state = "unknown"
    if status_path.exists():
        with status_path.open("r", encoding="utf-8") as handle:
            run_state = str(json.load(handle).get("state", "unknown"))
    budget = {
        "expected_training_records": expected_training_records,
        "actual_training_records": actual_training_records,
        "missing_training_records": max(
            0, expected_training_records - actual_training_records
        ),
        "target_pareto_candidates": target_pareto_candidates,
        "selected_pareto_candidates": selected_pareto_candidates,
        "expected_pareto_records": expected_pareto_records,
        "actual_pareto_records": actual_pareto_records,
        "missing_pareto_records": max(
            0, expected_pareto_records - actual_pareto_records
        ),
        "run_state": run_state,
        "is_complete": (
            run_state == "completed"
            and actual_training_records == expected_training_records
            and actual_pareto_records == expected_pareto_records
            and summary_path.exists()
        ),
    }
    payload = {
        "evaluations": str(arguments.evaluations.expanduser().resolve()),
        "method": method,
        "merge_strategy": merge_strategy,
        "parameter_order": parameter_order,
        "record_count": len(records),
        "budget": budget,
        "phase_counts": dict(Counter(str(row["phase"]) for row in records)),
        "objective_order": objectives,
        "reference_point": list(reference),
        "maximum_unit_box_hypervolume": float(
            np.prod([1.0 - value for value in reference])
        ),
        "sets": sets,
        "primary_front_candidates_missing_heldout": [
            list(coefficients) for coefficients in primary_front_missing_heldout
        ],
        "incomplete_pareto_candidates": incomplete_pareto,
    }

    if arguments.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return

    print(f"Evaluations: {payload['evaluations']}")
    print(f"Method: {method} / {merge_strategy}")
    print(f"Parameters: {', '.join(parameter_order)}")
    print(f"Records: {payload['record_count']}")
    print(
        "Budget records: "
        f"training {budget['actual_training_records']}/{budget['expected_training_records']}, "
        f"Pareto {budget['actual_pareto_records']}/{budget['expected_pareto_records']}"
    )
    print(f"Phase counts: {payload['phase_counts']}")
    print(f"Objectives: {', '.join(objectives)}")
    print(f"Reference point: {reference}")
    print(f"Run state: {budget['run_state']} (complete={budget['is_complete']})")
    print()
    print(
        f"{'Set':36} {'Candidates':>10} {'Nondom':>8} "
        f"{'Hypervolume':>14} {'Max box %':>10}"
    )
    for name, summary in sets.items():
        fraction = summary["fraction_of_unit_box"]
        percentage = 100.0 * fraction if fraction is not None else float("nan")
        print(
            f"{name:36} {summary['candidate_count']:10d} "
            f"{summary['nondominated_count']:8d} "
            f"{summary['hypervolume']:14.9f} {percentage:9.2f}%"
        )

    print(
        "\nIncomplete Pareto candidates: "
        f"{len(incomplete_pareto)}"
    )
    print(
        "Primary-front candidates missing held-out scores: "
        f"{len(primary_front_missing_heldout)}"
    )
    if arguments.show_front:
        for name, summary in sets.items():
            print(f"\n{name} nondominated front:")
            for item in summary["front"]:
                print(
                    f"  parameters={dict(zip(parameter_order, item['coefficients']))} "
                    f"objectives={item['objectives']}"
                )


if __name__ == "__main__":
    main()
