#!/usr/bin/env python3
"""Evaluate validation-Pareto CSV rows on the complementary split."""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

import bo_multi_objective as two_way
import bo_multi_objective_3way as three_way


ROUND_DIGITS = two_way.ROUND_DIGITS


@dataclass(frozen=True)
class SourceRow:
    source_row: int
    key: Tuple[float, ...]
    params: List[float]
    objectives: List[float]
    raw: Dict[str, str]


@dataclass(frozen=True)
class LoadedCsv:
    fieldnames: List[str]
    source_fieldnames: List[str]
    param_columns: List[str]
    objective_columns: List[str]
    rows: List[SourceRow]


@dataclass(frozen=True)
class ConfigSelection:
    path: Path
    config: Any
    is_three_way: bool
    discovered: bool


def parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got: {value}")


def parse_key(value: Optional[str], params: Sequence[float]) -> Tuple[float, ...]:
    if value:
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list) and all(isinstance(item, (int, float)) for item in parsed):
            return tuple(float(item) for item in parsed)
    return tuple(round(float(item), ROUND_DIGITS) for item in params)


def objective_name(column_name: str) -> str:
    return column_name.removeprefix("obj_").removesuffix("_test")


def load_source_csv(path: Path) -> LoadedCsv:
    if not path.exists():
        raise FileNotFoundError(f"Source CSV not found: {path}")

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        if not fieldnames:
            raise ValueError(f"CSV has no header: {path}")

        param_columns = [name for name in fieldnames if name.startswith("param_")]
        objective_columns = [
            name
            for name in fieldnames
            if name.startswith("obj_") and not name.endswith("_test")
        ]
        if not param_columns:
            raise ValueError(f"CSV has no parameter columns prefixed with param_: {path}")
        if len(objective_columns) not in {2, 3}:
            raise ValueError(
                "Expected two or three validation objective columns prefixed with obj_, "
                f"found {len(objective_columns)} in {path}: {objective_columns}"
            )

        source_fieldnames = [
            name
            for name in fieldnames
            if not (name.startswith("obj_") and name.endswith("_test"))
            and name not in {"source_csv", "source_row", "pareto_index", "test_record_json"}
        ]

        rows: List[SourceRow] = []
        for row_index, row in enumerate(reader, start=1):
            try:
                params = [float(row[column]) for column in param_columns]
                objectives = [float(row[column]) for column in objective_columns]
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Could not parse numeric values on data row {row_index} of {path}"
                ) from exc

            rows.append(
                SourceRow(
                    source_row=row_index,
                    key=parse_key(row.get("key"), params),
                    params=params,
                    objectives=objectives,
                    raw={name: row.get(name, "") for name in source_fieldnames},
                )
            )

    if not rows:
        raise ValueError(f"No rows found in source CSV: {path}")

    return LoadedCsv(
        fieldnames=fieldnames,
        source_fieldnames=source_fieldnames,
        param_columns=param_columns,
        objective_columns=objective_columns,
        rows=rows,
    )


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
    return front


def dedupe_rows(rows: Sequence[SourceRow]) -> List[SourceRow]:
    seen: set[Tuple[float, ...]] = set()
    unique: List[SourceRow] = []
    for row in rows:
        if row.key in seen:
            continue
        seen.add(row.key)
        unique.append(row)
    return unique


def infer_seed(csv_path: Path) -> Optional[int]:
    match = re.search(r"_s(-?\d+)_", csv_path.stem)
    if not match:
        return None
    return int(match.group(1))


def config_is_three_way(config_path: Path) -> bool:
    with config_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    base_models = raw.get("base_models") or {}
    merge = raw.get("merge") or {}
    strategy = str(merge.get("strategy") or "")
    return "model_c" in base_models or strategy.endswith("_3way")


def load_config(config_path: Path) -> Tuple[Any, bool]:
    if config_is_three_way(config_path):
        return three_way.load_experiment_config(str(config_path)), True
    return two_way.load_experiment_config(str(config_path)), False


def make_runner(config: Any, *, is_three_way: bool):
    if is_three_way:
        return three_way.ThreeWayExperimentRunner(config)
    return two_way.ExperimentRunner(config)


def apply_eval_overrides(
    config: Any,
    *,
    seed: Optional[int],
    eval_batch_size: Optional[int],
    max_model_len: Optional[int],
    max_num_seqs: Optional[int],
    gpu_memory_utilization: Optional[float],
    enforce_eager: Optional[bool],
    keep_merge_artifacts: bool,
    eval_output_path_template: Optional[str],
) -> None:
    if seed is not None:
        config.bo.seed = seed

    config.merge.cleanup_after_eval = not keep_merge_artifacts

    for objective in config.objectives:
        if objective.split_ratio is None:
            raise ValueError(
                f"Objective '{objective.name}' does not define split_ratio; "
                "cannot evaluate its complementary partition."
            )
        objective.split_partition = "complement"
        objective.output_path_template = eval_output_path_template
        if seed is not None:
            objective.seed = seed
        if eval_batch_size is not None:
            objective.batch_size = eval_batch_size

        model_kwargs = dict(objective.model_kwargs)
        if max_model_len is not None:
            model_kwargs["max_model_len"] = max_model_len
        if max_num_seqs is not None:
            model_kwargs["max_num_seqs"] = max_num_seqs
        if gpu_memory_utilization is not None:
            model_kwargs["gpu_memory_utilization"] = gpu_memory_utilization
        if enforce_eager is not None:
            model_kwargs["enforce_eager"] = enforce_eager
        objective.model_kwargs = model_kwargs


def objective_eval_settings(config: Any) -> List[Dict[str, Any]]:
    settings: List[Dict[str, Any]] = []
    for objective in config.objectives:
        settings.append(
            {
                "name": objective.name,
                "task": objective.task,
                "metric": objective.metric,
                "seed": objective.seed,
                "sample_seed": objective.sample_seed
                if objective.sample_seed is not None
                else objective.seed,
                "split_seed": objective.split_seed
                if objective.split_seed is not None
                else objective.seed,
                "split_ratio": objective.split_ratio,
                "split_partition": objective.split_partition,
                "output_path_template": objective.output_path_template,
            }
        )
    return settings


def annotate_records(
    records: Sequence[Dict[str, Any]],
    *,
    active_config: Path,
    fallback_config: Path,
    active_config_discovered: bool,
    objective_settings: Sequence[Dict[str, Any]],
) -> None:
    metadata = {
        "active_config": str(active_config),
        "fallback_config": str(fallback_config),
        "active_config_source": "saved_run_config"
        if active_config_discovered
        else "fallback_config",
        "objective_settings": list(objective_settings),
    }
    for record in records:
        record["pareto_test_config"] = metadata


def validate_csv_matches_config(loaded: LoadedCsv, config: Any) -> None:
    csv_param_names = [name.removeprefix("param_") for name in loaded.param_columns]
    config_param_names = [param.name for param in config.merge.params]
    if csv_param_names != config_param_names:
        raise ValueError(
            "CSV parameter columns do not match config merge parameters: "
            f"csv={csv_param_names}, config={config_param_names}"
        )

    csv_objective_names = [objective_name(name) for name in loaded.objective_columns]
    config_objective_names = [objective.name for objective in config.objectives]
    if csv_objective_names != config_objective_names:
        raise ValueError(
            "CSV objective columns do not match config objective order: "
            f"csv={csv_objective_names}, config={config_objective_names}"
        )


def _unique_paths(paths: Sequence[Path]) -> List[Path]:
    seen: set[Path] = set()
    unique: List[Path] = []
    for path in paths:
        if path in seen:
            continue
        seen.add(path)
        unique.append(path)
    return unique


def _config_out_stem(config: Any) -> Optional[str]:
    out_path = getattr(getattr(config, "bo", None), "out_path", None)
    if not out_path:
        return None
    return Path(str(out_path)).stem


def discover_run_config(
    *,
    source_csv: Path,
    loaded: LoadedCsv,
    fallback_config: Path,
    enabled: bool,
) -> ConfigSelection:
    fallback_config = fallback_config.expanduser()
    if not enabled:
        config, is_three_way = load_config(fallback_config)
        return ConfigSelection(fallback_config, config, is_three_way, discovered=False)

    seed = infer_seed(source_csv)
    configs_dir = source_csv.parent / "configs"
    if not configs_dir.is_dir():
        config, is_three_way = load_config(fallback_config)
        return ConfigSelection(fallback_config, config, is_three_way, discovered=False)

    patterns = ["*.json"]
    if seed is not None:
        patterns = [f"*_s{seed}_*.json", f"*_s{seed}.json", f"*_s{seed}*.json"]

    candidates = _unique_paths(
        path for pattern in patterns for path in sorted(configs_dir.glob(pattern))
    )
    matches: List[ConfigSelection] = []
    for candidate in candidates:
        try:
            config, is_three_way = load_config(candidate)
            validate_csv_matches_config(loaded, config)
        except Exception:  # noqa: BLE001 - non-matching config candidates are expected here.
            continue
        matches.append(ConfigSelection(candidate, config, is_three_way, discovered=True))

    if not matches:
        config, is_three_way = load_config(fallback_config)
        return ConfigSelection(fallback_config, config, is_three_way, discovered=False)

    exact_out_matches = [
        selection
        for selection in matches
        if (out_stem := _config_out_stem(selection.config)) is not None
        and source_csv.stem.startswith(f"{out_stem}__progress_")
    ]
    if len(exact_out_matches) == 1:
        return exact_out_matches[0]
    if len(matches) == 1:
        return matches[0]

    formatted = "\n".join(f"  {selection.path}" for selection in matches)
    raise ValueError(
        "Multiple saved run configs match this source CSV. Refusing to guess because "
        "merge/eval seed provenance must stay exact. Re-run with --no-discover-run-config "
        f"and pass the intended --config explicitly.\nMatches:\n{formatted}"
    )


def output_fieldnames(loaded: LoadedCsv) -> List[str]:
    test_columns = [f"{column}_test" for column in loaded.objective_columns]
    return (
        ["source_csv", "source_row", "pareto_index"]
        + loaded.source_fieldnames
        + test_columns
        + ["test_record_json"]
    )


def load_completed_keys(output_csv: Path) -> set[Tuple[float, ...]]:
    if not output_csv.exists():
        return set()
    with output_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        completed: set[Tuple[float, ...]] = set()
        for row in reader:
            params = [
                float(row[column])
                for column in (reader.fieldnames or [])
                if column.startswith("param_")
            ]
            completed.add(parse_key(row.get("key"), params))
        return completed


def append_results(
    output_csv: Path,
    *,
    loaded: LoadedCsv,
    source_csv: Path,
    rows: Sequence[Tuple[int, SourceRow]],
    records: Sequence[Dict[str, Any]],
    test_values: torch.Tensor,
) -> None:
    fieldnames = output_fieldnames(loaded)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    file_exists = output_csv.exists()

    if file_exists:
        with output_csv.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            existing_header = next(reader, [])
        if existing_header and existing_header != fieldnames:
            raise ValueError(
                f"Existing output CSV has a different header: {output_csv}"
            )

    with output_csv.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()

        test_columns = [f"{column}_test" for column in loaded.objective_columns]
        for (pareto_index, source_row), record, value_row in zip(
            rows, records, test_values.detach().cpu()
        ):
            output_row: Dict[str, Any] = {
                "source_csv": str(source_csv),
                "source_row": source_row.source_row,
                "pareto_index": pareto_index,
                "test_record_json": json.dumps(record),
            }
            output_row.update(source_row.raw)
            for column, value in zip(test_columns, value_row.tolist()):
                output_row[column] = float(value)
            writer.writerow(output_row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Experiment config JSON")
    parser.add_argument("--csv", type=Path, required=True, help="Source progress CSV")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output CSV. Defaults to <source-dir>/test/<source-stem>__pareto_test.csv",
    )
    parser.add_argument("--seed", type=int, default=None, help="Override eval random seed")
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--max-num-seqs", type=int, default=None)
    parser.add_argument("--gpu-memory-utilization", type=float, default=None)
    parser.add_argument("--enforce-eager", type=parse_bool, default=None)
    parser.add_argument("--dtype", type=str, default="double")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rewrite the output CSV instead of resuming missing Pareto rows",
    )
    parser.add_argument(
        "--keep-merge-artifacts",
        action="store_true",
        help="Leave merged checkpoints on disk after evaluation",
    )
    parser.add_argument(
        "--no-eval-json",
        action="store_true",
        help="Do not save raw per-objective lm-eval JSON outputs for test evaluations",
    )
    parser.add_argument(
        "--eval-json-dir",
        type=Path,
        default=None,
        help=(
            "Directory for raw per-objective test eval JSON files. Defaults to "
            "artifacts/pareto_test/<source-csv-stem>."
        ),
    )
    parser.add_argument(
        "--no-discover-run-config",
        action="store_true",
        help=(
            "Use --config directly instead of preferring a matching per-seed config "
            "from the source CSV's sibling configs/ directory."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_csv = args.csv.expanduser()
    config_path = args.config.expanduser()
    output_csv = (
        args.out.expanduser()
        if args.out is not None
        else source_csv.parent / "test" / f"{source_csv.stem}__pareto_test.csv"
    )

    loaded = load_source_csv(source_csv)

    inferred_seed = infer_seed(source_csv)
    eval_json_dir = (
        args.eval_json_dir.expanduser()
        if args.eval_json_dir is not None
        else Path("artifacts") / "pareto_test" / source_csv.stem
    )
    eval_output_path_template = None
    if not args.no_eval_json:
        eval_output_path_template = str(eval_json_dir / "{slug}_{objective}.json")

    selection = discover_run_config(
        source_csv=source_csv,
        loaded=loaded,
        fallback_config=config_path,
        enabled=not args.no_discover_run_config,
    )
    seed_override = args.seed
    if seed_override is None and not selection.discovered:
        seed_override = inferred_seed

    apply_eval_overrides(
        selection.config,
        seed=seed_override,
        eval_batch_size=args.eval_batch_size,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=args.enforce_eager,
        keep_merge_artifacts=args.keep_merge_artifacts,
        eval_output_path_template=eval_output_path_template,
    )
    config = selection.config
    runner = make_runner(config, is_three_way=selection.is_three_way)
    validate_csv_matches_config(loaded, config)
    objective_settings = objective_eval_settings(config)

    front_rows = dedupe_rows(pareto_rows(loaded.rows))
    ranked_front_rows = list(enumerate(front_rows, start=1))
    if args.overwrite and output_csv.exists():
        output_csv.unlink()

    completed_keys = set() if args.overwrite else load_completed_keys(output_csv)
    pending_rows = [
        (pareto_index, row)
        for pareto_index, row in ranked_front_rows
        if row.key not in completed_keys
    ]

    print(f"[pareto-test] source: {source_csv}")
    print(f"[pareto-test] fallback config: {config_path}")
    print(f"[pareto-test] active config: {selection.path}")
    print(f"[pareto-test] active config source: {'saved run config' if selection.discovered else 'fallback'}")
    print(f"[pareto-test] output: {output_csv}")
    print(
        "[pareto-test] artifacts dir: "
        f"{eval_json_dir if eval_output_path_template is not None else '<disabled>'}"
    )
    print(
        "[pareto-test] seed override: "
        f"{seed_override if seed_override is not None else '<from active config>'}"
    )
    print(f"[pareto-test] inferred seed from source: {inferred_seed if inferred_seed is not None else '<none>'}")
    for setting in objective_settings:
        print(
            "[pareto-test] objective "
            f"{setting['name']}: seed={setting['seed']} "
            f"sample_seed={setting['sample_seed']} split_seed={setting['split_seed']} "
            f"split_partition={setting['split_partition']}"
        )
    print(f"[pareto-test] rows: {len(loaded.rows)}")
    print(f"[pareto-test] validation Pareto rows: {len(front_rows)}")
    print(f"[pareto-test] already completed: {len(completed_keys)}")
    print(f"[pareto-test] pending complement evals: {len(pending_rows)}")

    if not pending_rows:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        if not output_csv.exists():
            with output_csv.open("w", encoding="utf-8", newline="") as handle:
                csv.DictWriter(handle, fieldnames=output_fieldnames(loaded)).writeheader()
        print("[pareto-test] nothing to evaluate")
        return

    dtype = two_way.resolve_torch_dtype(args.dtype)
    device = torch.device(args.device)
    for row_index, pending_row in enumerate(pending_rows, start=1):
        _, source_row = pending_row
        print(
            f"[pareto-test] evaluating Pareto row {row_index}/{len(pending_rows)} "
            f"(source row {source_row.source_row})",
            flush=True,
        )
        X = torch.tensor([source_row.params], dtype=dtype, device=device)
        test_Y, records = runner.evaluate_batch(X, dtype=dtype, device=device)
        annotate_records(
            records,
            active_config=selection.path,
            fallback_config=config_path,
            active_config_discovered=selection.discovered,
            objective_settings=objective_settings,
        )
        append_results(
            output_csv,
            loaded=loaded,
            source_csv=source_csv,
            rows=[pending_row],
            records=records,
            test_values=test_Y,
        )
    print(f"[pareto-test] wrote {len(pending_rows)} rows -> {output_csv}")


if __name__ == "__main__":
    main()
