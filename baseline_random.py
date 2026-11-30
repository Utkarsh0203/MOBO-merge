#!/usr/bin/env python3
"""Run baseline random-search evaluations for merge experiments."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Type

import torch

import bo_multi_objective_two_stage as two_stage
from bo_multi_objective import (
    ExperimentRunner,
    append_progress_rows as append_progress_rows_single_stage,
    load_cached_progress,
    load_experiment_config,
    make_param_key_from_sequence,
    resolve_torch_dtype,
)


def compute_random_signature(
    config,  # ExperimentConfig, but avoid circular import for type hints
    *,
    dtype: str,
    device: str,
    batch_size: int,
    seed: int,
    evaluation_mode: str,
) -> str:
    payload = {
        "base_models": asdict(config.base_models),
        "merge": asdict(config.merge),
        "objectives": [asdict(obj) for obj in config.objectives],
        "random": {
            "dtype": dtype,
            "device": device,
            "batch_size": batch_size,
            "seed": seed,
        },
        "evaluation_mode": evaluation_mode,
    }
    data = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha1(data.encode("utf-8")).hexdigest()


def default_output_paths(
    config,
    signature: str,
    *,
    csv_override: Optional[str],
    json_override: Optional[str],
    suffix: Optional[str] = None,
) -> Tuple[Path, Path]:
    strategy = config.merge.strategy or "baseline"
    if strategy == "block_linear":
        num_blocks = len(config.merge.params)
        strategy = f"block_linear_{num_blocks}x"
    if strategy == "block_slerp":
        num_blocks = len(config.merge.params)
        strategy = f"block_slerp_{num_blocks}x"
    if suffix:
        base_dir = Path("results") / strategy / suffix / "random"
    else:
        base_dir = Path("results") / strategy / "random"
    base_dir.mkdir(parents=True, exist_ok=True)
    if csv_override:
        csv_path = Path(csv_override)
    else:
        csv_path = base_dir / f"random_{strategy}__progress_{signature}.csv"
    if json_override:
        json_path = Path(json_override)
    else:
        json_path = base_dir / f"random_{strategy}__records_{signature}.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    return csv_path, json_path


def sanitize_record_for_json(record: Dict) -> Dict:
    sanitized = deepcopy(record)
    key_value = sanitized.get("key")
    if isinstance(key_value, tuple):
        sanitized["key"] = list(key_value)
    return sanitized


def expected_csv_fieldnames(
    *,
    param_names: List[str],
    objective_names: List[str],
    two_stage_mode: bool,
) -> List[str]:
    fieldnames = (
        ["config_signature", "key"]
        + [f"param_{name}" for name in param_names]
        + [f"obj_{name}" for name in objective_names]
    )
    if two_stage_mode:
        fieldnames += [f"obj_{name}_test" for name in objective_names]
    fieldnames += ["record_json"]
    return fieldnames


def validate_existing_progress_schema(
    csv_path: Path,
    *,
    param_names: List[str],
    objective_names: List[str],
    two_stage_mode: bool,
) -> None:
    if not csv_path.exists():
        return

    with open(csv_path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        existing_header = next(reader, [])

    expected_header = expected_csv_fieldnames(
        param_names=param_names,
        objective_names=objective_names,
        two_stage_mode=two_stage_mode,
    )
    if existing_header and existing_header != expected_header:
        mode_label = "two-stage" if two_stage_mode else "single-stage"
        raise ValueError(
            f"Existing CSV header for {csv_path} does not match the {mode_label} random-search "
            "schema. Use a fresh output path or remove the old progress CSV before rerunning."
        )


def resolve_random_runner(
    *,
    two_stage_mode: bool,
) -> Tuple[str, Type[ExperimentRunner], Callable[..., None]]:
    if two_stage_mode:
        return (
            two_stage.TWO_STAGE_EVAL_MODE,
            two_stage.TwoStageExperimentRunner,
            two_stage.append_progress_rows,
        )
    return (
        "primary_only",
        ExperimentRunner,
        append_progress_rows_single_stage,
    )


def sample_uniform(
    param_space,
    num: int,
    *,
    generator: torch.Generator,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    if num <= 0:
        raise ValueError("num must be positive")
    bounds = param_space.bounds_tensor(dtype=dtype, device=device)
    lower, upper = bounds[0], bounds[1]
    width = upper - lower
    if torch.any(width < 0):
        raise ValueError("Invalid parameter bounds: upper bound below lower bound")
    rand = torch.rand((num, param_space.dim), generator=generator, dtype=dtype, device=device)
    return lower + width * rand


def run_random_search(args: argparse.Namespace) -> None:
    if args.num_samples <= 0:
        raise ValueError("--num-samples must be at least 1")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be at least 1")

    config = load_experiment_config(args.config)

    dtype = resolve_torch_dtype(args.dtype)
    device = torch.device(args.device)
    evaluation_mode, runner_cls, append_progress_rows = resolve_random_runner(
        two_stage_mode=False,
    )

    if not config.merge.params:
        raise ValueError("Experiment config has no merge parameters to sample")

    runner = runner_cls(config)
    param_space = runner.space

    signature = compute_random_signature(
        config,
        dtype=args.dtype,
        device=args.device,
        batch_size=args.batch_size,
        seed=args.seed,
        evaluation_mode=evaluation_mode,
    )

    # Derive suffix (e.g. "AC", "BC") directly from the config path.
    suffix = None
    if args.config:
        cfg_name = Path(args.config).stem
        if cfg_name.endswith("AB"):
            suffix = "AB"
        elif cfg_name.endswith("AC"):
            suffix = "AC"
        elif cfg_name.endswith("BC"):
            suffix = "BC"
        elif cfg_name.endswith("ACprime"):
            suffix = "ACprime"
        elif cfg_name.endswith("BCprime"):
            suffix = "BCprime"

    csv_path, json_path = default_output_paths(
        config,
        signature,
        csv_override=args.csv,
        json_override=args.json,
        suffix=suffix,
    )

    param_names = list(param_space.names)
    objective_names = [obj.name for obj in config.objectives]

    validate_existing_progress_schema(
        csv_path,
        param_names=param_names,
        objective_names=objective_names,
        two_stage_mode=False,
    )

    _, _, _, cache_by_key = load_cached_progress(
        csv_path,
        param_names=param_names,
        objective_names=objective_names,
        dtype=dtype,
        device=device,
    )

    existing_keys = set(cache_by_key.keys())
    print(f"[random] evaluation mode: {evaluation_mode}")
    if existing_keys:
        print(f"[random] found {len(existing_keys)} previously evaluated points in {csv_path}")

    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed)
    sample_device = torch.device("cpu")

    total_requested = args.num_samples
    evaluated = 0
    duplicate_attempts = 0

    def sample_batch(needed: int) -> List[List[float]]:
        nonlocal duplicate_attempts
        batch: List[List[float]] = []
        attempts = 0
        max_attempts = max(needed * 25, 100)
        while len(batch) < needed and attempts < max_attempts:
            remaining = needed - len(batch)
            sample_count = max(remaining * 3, remaining)
            random_vals = sample_uniform(
                param_space,
                sample_count,
                generator=generator,
                dtype=torch.double,
                device=sample_device,
            )
            for vector in random_vals:
                values = [float(v) for v in vector.tolist()]
                key = make_param_key_from_sequence(values)
                if key in existing_keys:
                    duplicate_attempts += 1
                    continue
                existing_keys.add(key)
                batch.append(values)
                if len(batch) >= needed:
                    break
            attempts += 1
        return batch

    while evaluated < total_requested:
        needed = min(args.batch_size, total_requested - evaluated)
        batch_values = sample_batch(needed)
        if not batch_values:
            print(
                "[random] unable to sample additional unique parameter combinations; stopping early."
            )
            break

        X = torch.tensor(batch_values, dtype=dtype, device=device)
        Y, records = runner.evaluate_batch(X, dtype=dtype, device=device)

        append_progress_rows(
            csv_path,
            config_signature=signature,
            param_names=param_names,
            objective_names=objective_names,
            records=records,
            objectives=Y,
        )

        for record, vector, objectives in zip(records, X, Y):
            key_tuple: Tuple[float, ...]
            key_data = record.get("key")
            if isinstance(key_data, tuple):
                key_tuple = key_data
            else:
                key_tuple = tuple(key_data)
            cache_by_key[key_tuple] = {
                "vector": vector.detach().clone(),
                "objectives": objectives.detach().clone(),
                "record": deepcopy(record),
            }
        evaluated += len(batch_values)
        print(f"[random] evaluated {evaluated}/{total_requested} random points", flush=True)

    records_payload = []
    for key_tuple, entry in sorted(cache_by_key.items(), key=lambda item: item[0]):
        vector_list = [float(v) for v in entry["vector"].detach().cpu().tolist()]
        objectives_list = [float(v) for v in entry["objectives"].detach().cpu().tolist()]
        record = sanitize_record_for_json(entry["record"])
        records_payload.append(
            {
                "key": [float(v) for v in key_tuple],
                "vector": vector_list,
                "objectives": objectives_list,
                "record": record,
            }
        )

    summary = {
        "config_signature": signature,
        "param_names": param_names,
        "objective_names": objective_names,
        "seed": args.seed,
        "requested_samples": total_requested,
        "evaluated_new": evaluated,
        "duplicate_samples_skipped": duplicate_attempts,
        "total_records": len(records_payload),
        "dtype": args.dtype,
        "device": args.device,
        "evaluation_mode": evaluation_mode,
        "csv_path": str(csv_path),
        "records": records_payload,
    }

    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(
        f"[random] finished. evaluated_new={evaluated}, duplicates={duplicate_attempts}, "
        f"total_records={len(records_payload)}, csv={csv_path}, json={json_path}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to experiment config JSON. Defaults to internal sample config if omitted.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=51,
        help="Number of random parameter samples to evaluate (default: 51)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for parameter sampling (default: 42)",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Destination CSV path. Defaults to results/<strategy>/random/random_<strategy>__progress_<sig>.csv",
    )
    parser.add_argument(
        "--json",
        type=str,
        default=None,
        help="Destination JSON path. Defaults to results/<strategy>/random/random_<strategy>__records_<sig>.json",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="double",
        help="Torch dtype for optimization bookkeeping (default: double)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device for parameter tensors (default: cpu)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Number of random points to evaluate per batch (default: 1)",
    )
    args = parser.parse_args()
    run_random_search(args)


if __name__ == "__main__":
    main()
