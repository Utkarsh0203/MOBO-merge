#!/usr/bin/env python3
"""Compute validation/test hypervolumes from progress and Pareto-test CSVs.

The script scans completed source progress CSVs under a results root, recomputes
the validation Pareto front, validates matching Pareto-test CSV rows when
present, and writes per-run plus grouped summary CSVs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


ROUND_DIGITS = 8
FLOAT_TOLERANCE = 1e-9
# Fallbacks mirror configs/llama3_8B in case a matching config file is missing.
DEFAULT_REF_POINTS = {
    2: (0.31, 0.48),
    3: (0.23, 0.46, 0.31),
}


@dataclass(frozen=True)
class RunContext:
    strategy: str
    case: str
    search_method: str


@dataclass(frozen=True)
class SourceRow:
    source_row: int
    key: Tuple[float, ...]
    params: Tuple[float, ...]
    objectives: Tuple[float, ...]


@dataclass(frozen=True)
class SourceCsv:
    path: Path
    param_columns: List[str]
    objective_columns: List[str]
    rows: List[SourceRow]


@dataclass(frozen=True)
class TestRow:
    key: Tuple[float, ...]
    source_row: Optional[int]
    source_csv: str
    validation_objectives: Tuple[float, ...]
    test_objectives: Tuple[float, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("results/llama3_8B_all"),
        help="Root containing llama3_8B scenario result directories.",
    )
    parser.add_argument(
        "--config-root",
        type=Path,
        default=Path("configs/llama3_8B"),
        help="Root containing llama3_8B experiment configs.",
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        default=("AB", "ABC"),
        help="Case names to include from the results tree.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=("bo", "random"),
        help="Search methods to include.",
    )
    parser.add_argument(
        "--detail-out",
        type=Path,
        default=None,
        help="Per-run CSV output path. Defaults under --results-root.",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=None,
        help="Grouped summary CSV output path. Defaults under --results-root.",
    )
    return parser.parse_args()


def parse_key(value: Optional[str], params: Sequence[float]) -> Tuple[float, ...]:
    if value:
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list) and all(isinstance(item, (int, float)) for item in parsed):
            return tuple(float(item) for item in parsed)
    return tuple(round(float(item), ROUND_DIGITS) for item in params)


def infer_seed(path: Path) -> Optional[int]:
    match = re.search(r"_s(-?\d+)_", path.stem)
    return int(match.group(1)) if match else None


def objective_name(column: str) -> str:
    return column.removeprefix("obj_").removesuffix("_test")


def dominates(candidate: Sequence[float], other: Sequence[float]) -> bool:
    return all(c >= o for c, o in zip(candidate, other)) and any(
        c > o for c, o in zip(candidate, other)
    )


def pareto_rows(rows: Sequence[SourceRow]) -> List[SourceRow]:
    front: List[SourceRow] = []
    for index, row in enumerate(rows):
        if any(
            other_index != index and dominates(other.objectives, row.objectives)
            for other_index, other in enumerate(rows)
        ):
            continue
        front.append(row)

    seen: set[Tuple[float, ...]] = set()
    unique: List[SourceRow] = []
    for row in front:
        if row.key in seen:
            continue
        seen.add(row.key)
        unique.append(row)
    return unique


def non_dominated_points(points: Sequence[Sequence[float]]) -> List[Tuple[float, ...]]:
    unique = list(dict.fromkeys(tuple(float(value) for value in point) for point in points))
    front: List[Tuple[float, ...]] = []
    for index, point in enumerate(unique):
        if any(
            other_index != index and dominates(other, point)
            for other_index, other in enumerate(unique)
        ):
            continue
        front.append(point)
    return front


def hypervolume(points: Sequence[Sequence[float]], ref_point: Sequence[float]) -> float:
    if not points:
        return math.nan
    if not ref_point:
        return math.nan

    dim = len(ref_point)
    usable = [
        tuple(float(value) for value in point)
        for point in points
        if len(point) == dim and all(float(value) > float(ref) for value, ref in zip(point, ref_point))
    ]
    if not usable:
        return 0.0

    front = non_dominated_points(usable)
    return hv_recursive(front, tuple(float(value) for value in ref_point))


def hv_recursive(points: Sequence[Sequence[float]], ref_point: Tuple[float, ...]) -> float:
    if not points:
        return 0.0
    dim = len(ref_point)
    if dim == 1:
        return max(max(point[0] for point in points) - ref_point[0], 0.0)

    coords = sorted({point[-1] for point in points if point[-1] > ref_point[-1]})
    total = 0.0
    previous = ref_point[-1]
    for coord in coords:
        width = coord - previous
        if width > 0:
            active = [point[:-1] for point in points if point[-1] >= coord]
            total += width * hv_recursive(active, ref_point[:-1])
        previous = coord
    return total


def load_source_csv(path: Path) -> SourceCsv:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        param_columns = [name for name in fieldnames if name.startswith("param_")]
        objective_columns = [
            name
            for name in fieldnames
            if name.startswith("obj_") and not name.endswith("_test")
        ]
        if not param_columns or not objective_columns:
            raise ValueError("missing param_ or obj_ columns")

        rows: List[SourceRow] = []
        for row_index, row in enumerate(reader, start=1):
            params = tuple(float(row[column]) for column in param_columns)
            objectives = tuple(float(row[column]) for column in objective_columns)
            rows.append(
                SourceRow(
                    source_row=row_index,
                    key=parse_key(row.get("key"), params),
                    params=params,
                    objectives=objectives,
                )
            )

    if not rows:
        raise ValueError("source CSV has no data rows")
    return SourceCsv(path, param_columns, objective_columns, rows)


def load_test_rows(
    path: Path,
    *,
    param_columns: Sequence[str],
    objective_columns: Sequence[str],
) -> List[TestRow]:
    test_columns = [f"{column}_test" for column in objective_columns]
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or [])
        required = set(param_columns) | set(objective_columns) | set(test_columns)
        missing = sorted(required - fieldnames)
        if missing:
            raise ValueError(f"test CSV missing columns: {missing}")

        rows: List[TestRow] = []
        for row in reader:
            params = tuple(float(row[column]) for column in param_columns)
            source_row: Optional[int]
            try:
                source_row = int(row["source_row"]) if row.get("source_row") else None
            except ValueError:
                source_row = None
            rows.append(
                TestRow(
                    key=parse_key(row.get("key"), params),
                    source_row=source_row,
                    source_csv=row.get("source_csv", ""),
                    validation_objectives=tuple(float(row[column]) for column in objective_columns),
                    test_objectives=tuple(float(row[column]) for column in test_columns),
                )
            )
    return rows


def parse_context(path: Path, results_root: Path, cases: Sequence[str], methods: Sequence[str]) -> Optional[RunContext]:
    try:
        parts = path.relative_to(results_root).parts
    except ValueError:
        return None

    for index, part in enumerate(parts):
        if part not in cases:
            continue
        if index == 0 or index + 1 >= len(parts):
            continue
        strategy = parts[index - 1]
        search_method = parts[index + 1]
        if search_method not in methods:
            return None
        return RunContext(strategy=strategy, case=part, search_method=search_method)
    return None


def should_skip_source(path: Path, results_root: Path) -> bool:
    try:
        parts = path.relative_to(results_root).parts
    except ValueError:
        return True
    skip_parts = {"test", "configs", "logs"}
    if any(part in skip_parts for part in parts):
        return True
    if any(part.endswith("_old") or part.endswith("_err") for part in parts):
        return True
    return False


def iter_source_csvs(
    results_root: Path,
    *,
    cases: Sequence[str],
    methods: Sequence[str],
) -> Iterable[Tuple[Path, RunContext]]:
    for path in sorted(results_root.rglob("*.csv")):
        if should_skip_source(path, results_root):
            continue
        context = parse_context(path, results_root, cases, methods)
        if context is None:
            continue
        yield path, context


def config_path_for(context: RunContext, config_root: Path) -> Path:
    strategy = context.strategy
    if context.case == "ABC" and strategy.endswith("_3way"):
        strategy = strategy.removesuffix("_3way")
    if context.case == "ABC":
        return config_root / "ABC" / f"{strategy}_{context.case}.json"
    return config_root / f"{strategy}_{context.case}.json"


def ref_point_from_config(path: Path) -> Optional[Tuple[float, ...]]:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    ref_point = (payload.get("bo") or {}).get("ref_point")
    if isinstance(ref_point, list) and all(isinstance(value, (int, float)) for value in ref_point):
        return tuple(float(value) for value in ref_point)
    return None


def ref_point_from_result_json(source_csv: Path) -> Optional[Tuple[float, ...]]:
    candidates = [source_csv.with_suffix(".json")]
    if "__progress_" in source_csv.name:
        stem = source_csv.name.split("__progress_", 1)[0]
        candidates.append(source_csv.with_name(f"{stem}.json"))

    for candidate in candidates:
        if not candidate.exists():
            continue
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        ref_point = ((payload.get("config") or {}).get("bo") or {}).get("ref_point")
        if isinstance(ref_point, list) and all(isinstance(value, (int, float)) for value in ref_point):
            return tuple(float(value) for value in ref_point)
    return None


def resolve_ref_point(source_csv: Path, context: RunContext, config_root: Path, objective_count: int) -> Tuple[float, ...]:
    config_ref = ref_point_from_config(config_path_for(context, config_root))
    if config_ref is not None and len(config_ref) == objective_count:
        return config_ref

    default = DEFAULT_REF_POINTS.get(objective_count)
    if default is not None:
        return default

    json_ref = ref_point_from_result_json(source_csv)
    if json_ref is not None and len(json_ref) == objective_count:
        return json_ref

    raise ValueError(f"no ref point available for {objective_count} objectives")


def first_rows_by_key(test_rows: Sequence[TestRow]) -> Tuple[Dict[Tuple[float, ...], TestRow], int]:
    by_key: Dict[Tuple[float, ...], TestRow] = {}
    duplicates = 0
    for row in test_rows:
        if row.key in by_key:
            duplicates += 1
            continue
        by_key[row.key] = row
    return by_key, duplicates


def finite_or_blank(value: float) -> str:
    if isinstance(value, float) and math.isnan(value):
        return ""
    return f"{value:.17g}"


def compute_one(
    source_csv: Path,
    context: RunContext,
    *,
    config_root: Path,
) -> Dict[str, object]:
    source = load_source_csv(source_csv)
    ref_point = resolve_ref_point(
        source_csv,
        context,
        config_root,
        objective_count=len(source.objective_columns),
    )
    front = pareto_rows(source.rows)
    front_by_key = {row.key: row for row in front}
    front_keys = set(front_by_key)
    validation_hv = hypervolume([row.objectives for row in front], ref_point)

    test_csv = source_csv.parent / "test" / f"{source_csv.stem}__pareto_test.csv"
    test_exists = test_csv.exists()
    test_rows: List[TestRow] = []
    test_error = ""
    if test_exists:
        try:
            test_rows = load_test_rows(
                test_csv,
                param_columns=source.param_columns,
                objective_columns=source.objective_columns,
            )
        except Exception as exc:  # noqa: BLE001 - report per-run CSV problems and keep scanning.
            test_error = str(exc)

    test_by_key, duplicate_test_keys = first_rows_by_key(test_rows)
    test_keys = set(test_by_key)
    completed_keys = sorted(front_keys & test_keys)
    missing_keys = front_keys - test_keys
    extra_keys = test_keys - front_keys

    source_row_mismatches = 0
    source_csv_mismatches = 0
    validation_objective_mismatches = 0
    max_validation_objective_abs_diff = 0.0
    for key in completed_keys:
        expected = front_by_key[key]
        actual = test_by_key[key]
        if actual.source_row is not None and actual.source_row != expected.source_row:
            source_row_mismatches += 1
        if actual.source_csv and Path(actual.source_csv).name != source_csv.name:
            source_csv_mismatches += 1
        diffs = [
            abs(float(actual_value) - float(expected_value))
            for actual_value, expected_value in zip(actual.validation_objectives, expected.objectives)
        ]
        if diffs:
            max_diff = max(diffs)
            max_validation_objective_abs_diff = max(max_validation_objective_abs_diff, max_diff)
            if max_diff > FLOAT_TOLERANCE:
                validation_objective_mismatches += 1

    completed_test_points = [test_by_key[key].test_objectives for key in completed_keys]
    completed_validation_points = [test_by_key[key].validation_objectives for key in completed_keys]
    test_hv = hypervolume(completed_test_points, ref_point)
    validation_hv_from_test_rows = hypervolume(completed_validation_points, ref_point)

    if test_error:
        status = "test_read_error"
    elif not test_exists:
        status = "missing_test"
    elif missing_keys:
        status = "partial_test"
    elif source_row_mismatches or source_csv_mismatches or validation_objective_mismatches or duplicate_test_keys:
        status = "complete_with_warnings"
    else:
        status = "complete"

    return {
        "case": context.case,
        "strategy": context.strategy,
        "search_method": context.search_method,
        "seed": infer_seed(source_csv),
        "source_csv": str(source_csv),
        "test_csv": str(test_csv) if test_exists else "",
        "status": status,
        "objectives": ",".join(objective_name(column) for column in source.objective_columns),
        "ref_point": json.dumps(list(ref_point)),
        "source_rows": len(source.rows),
        "validation_pareto_rows": len(front),
        "test_rows": len(test_rows),
        "completed_pareto_test_rows": len(completed_keys),
        "missing_pareto_test_rows": len(missing_keys),
        "extra_test_rows": len(extra_keys),
        "duplicate_test_keys": duplicate_test_keys,
        "source_row_mismatches": source_row_mismatches,
        "source_csv_mismatches": source_csv_mismatches,
        "validation_objective_mismatches": validation_objective_mismatches,
        "max_validation_objective_abs_diff": max_validation_objective_abs_diff,
        "validation_hv": validation_hv,
        "validation_hv_from_test_rows": validation_hv_from_test_rows,
        "validation_hv_abs_diff": abs(validation_hv - validation_hv_from_test_rows)
        if not math.isnan(validation_hv_from_test_rows)
        else math.nan,
        "test_hv": test_hv,
        "test_error": test_error,
    }


DETAIL_FIELDNAMES = [
    "case",
    "strategy",
    "search_method",
    "seed",
    "status",
    "objectives",
    "ref_point",
    "source_rows",
    "validation_pareto_rows",
    "test_rows",
    "completed_pareto_test_rows",
    "missing_pareto_test_rows",
    "extra_test_rows",
    "duplicate_test_keys",
    "source_row_mismatches",
    "source_csv_mismatches",
    "validation_objective_mismatches",
    "max_validation_objective_abs_diff",
    "validation_hv",
    "validation_hv_from_test_rows",
    "validation_hv_abs_diff",
    "test_hv",
    "source_csv",
    "test_csv",
    "test_error",
]


SUMMARY_FIELDNAMES = [
    "case",
    "strategy",
    "search_method",
    "runs",
    "complete_test_runs",
    "warning_runs",
    "missing_or_partial_test_runs",
    "validation_hv_mean",
    "validation_hv_std",
    "validation_hv_min",
    "validation_hv_max",
    "test_hv_mean",
    "test_hv_std",
    "test_hv_min",
    "test_hv_max",
]


def csv_value(value: object) -> object:
    if isinstance(value, float):
        return finite_or_blank(value)
    if value is None:
        return ""
    return value


def write_detail(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=DETAIL_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: csv_value(row.get(name, "")) for name in DETAIL_FIELDNAMES})


def stat_values(values: Sequence[float]) -> Dict[str, float]:
    finite = [value for value in values if not math.isnan(value)]
    if not finite:
        return {"mean": math.nan, "std": math.nan, "min": math.nan, "max": math.nan}
    return {
        "mean": statistics.fmean(finite),
        "std": statistics.stdev(finite) if len(finite) > 1 else 0.0,
        "min": min(finite),
        "max": max(finite),
    }


def build_summary(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped: Dict[Tuple[str, str, str], List[Dict[str, object]]] = {}
    for row in rows:
        key = (str(row["case"]), str(row["strategy"]), str(row["search_method"]))
        grouped.setdefault(key, []).append(row)

    summaries: List[Dict[str, object]] = []
    for (case, strategy, search_method), group_rows in sorted(grouped.items()):
        complete_rows = [
            row
            for row in group_rows
            if row.get("status") in {"complete", "complete_with_warnings"}
            and int(row.get("missing_pareto_test_rows") or 0) == 0
        ]
        warning_rows = [row for row in group_rows if row.get("status") == "complete_with_warnings"]
        missing_or_partial = [
            row
            for row in group_rows
            if row.get("status") not in {"complete", "complete_with_warnings"}
        ]
        validation_stats = stat_values([float(row["validation_hv"]) for row in group_rows])
        test_stats = stat_values([float(row["test_hv"]) for row in complete_rows])
        summaries.append(
            {
                "case": case,
                "strategy": strategy,
                "search_method": search_method,
                "runs": len(group_rows),
                "complete_test_runs": len(complete_rows),
                "warning_runs": len(warning_rows),
                "missing_or_partial_test_runs": len(missing_or_partial),
                "validation_hv_mean": validation_stats["mean"],
                "validation_hv_std": validation_stats["std"],
                "validation_hv_min": validation_stats["min"],
                "validation_hv_max": validation_stats["max"],
                "test_hv_mean": test_stats["mean"],
                "test_hv_std": test_stats["std"],
                "test_hv_min": test_stats["min"],
                "test_hv_max": test_stats["max"],
            }
        )
    return summaries


def write_summary(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: csv_value(row.get(name, "")) for name in SUMMARY_FIELDNAMES})


def main() -> None:
    args = parse_args()
    results_root = args.results_root
    detail_out = args.detail_out or results_root / "validation_test_hypervolumes_by_run.csv"
    summary_out = args.summary_out or results_root / "validation_test_hypervolumes_summary_llama.csv"

    rows: List[Dict[str, object]] = []
    for source_csv, context in iter_source_csvs(
        results_root,
        cases=tuple(args.cases),
        methods=tuple(args.methods),
    ):
        try:
            rows.append(compute_one(source_csv, context, config_root=args.config_root))
        except Exception as exc:  # noqa: BLE001 - keep the audit complete even with one bad file.
            rows.append(
                {
                    "case": context.case,
                    "strategy": context.strategy,
                    "search_method": context.search_method,
                    "seed": infer_seed(source_csv),
                    "source_csv": str(source_csv),
                    "test_csv": "",
                    "status": "source_read_error",
                    "objectives": "",
                    "ref_point": "",
                    "source_rows": 0,
                    "validation_pareto_rows": 0,
                    "test_rows": 0,
                    "completed_pareto_test_rows": 0,
                    "missing_pareto_test_rows": 0,
                    "extra_test_rows": 0,
                    "duplicate_test_keys": 0,
                    "source_row_mismatches": 0,
                    "source_csv_mismatches": 0,
                    "validation_objective_mismatches": 0,
                    "max_validation_objective_abs_diff": math.nan,
                    "validation_hv": math.nan,
                    "validation_hv_from_test_rows": math.nan,
                    "validation_hv_abs_diff": math.nan,
                    "test_hv": math.nan,
                    "test_error": str(exc),
                }
            )

    rows.sort(
        key=lambda row: (
            str(row.get("case", "")),
            str(row.get("strategy", "")),
            str(row.get("search_method", "")),
            int(row["seed"]) if row.get("seed") not in {"", None} else 10**9,
            str(row.get("source_csv", "")),
        )
    )
    write_detail(detail_out, rows)
    write_summary(summary_out, build_summary(rows))

    complete = sum(1 for row in rows if row.get("status") == "complete")
    warning = sum(1 for row in rows if row.get("status") == "complete_with_warnings")
    incomplete = len(rows) - complete - warning
    print(f"[hv] wrote per-run rows: {detail_out} ({len(rows)} rows)")
    print(f"[hv] wrote summary: {summary_out}")
    print(f"[hv] complete={complete} complete_with_warnings={warning} incomplete={incomplete}")


if __name__ == "__main__":
    main()
