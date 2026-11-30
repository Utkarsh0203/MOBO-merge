#!/usr/bin/env python3
"""Run baseline random-search evaluations for 3-way merge experiments."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from typing import List, Tuple

import torch
from botorch.utils.sampling import sample_simplex

import bo_multi_objective_3way as three_way
from baseline_random import (
    compute_random_signature,
    default_output_paths,
    sample_uniform,
    sanitize_record_for_json,
    validate_existing_progress_schema,
)
from bo_multi_objective import (
    append_progress_rows,
    load_cached_progress,
    make_param_key_from_sequence,
    resolve_torch_dtype,
)


def sample_three_way(
    param_space,
    strategy: str,
    num: int,
    *,
    seed: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    if num <= 0:
        raise ValueError("num must be positive")

    samples = sample_uniform(
        param_space,
        num,
        generator=torch.Generator(device="cpu").manual_seed(seed),
        dtype=dtype,
        device=device,
    )
    constraints = three_way.STRATEGY_CONSTRAINT_REGISTRY.get(strategy)
    if not constraints:
        return samples

    params_by_name = {param.name: param for param in param_space.params}
    for constraint_index, (param_names, rhs) in enumerate(constraints):
        if len(param_names) != 2 or rhs != 1.0:
            raise ValueError(
                f"Unsupported 3-way random constraint for {strategy}: "
                f"params={param_names}, rhs={rhs}"
            )

        param_indices = []
        for name in param_names:
            param = params_by_name[name]
            if param.lower != 0.0 or param.upper != 1.0:
                raise ValueError(
                    f"{strategy} simplex sampling expects {name} bounds [0, 1], "
                    f"got [{param.lower}, {param.upper}]"
                )
            param_indices.append(param_space.names.index(name))

        simplex = sample_simplex(
            d=3,
            n=num,
            seed=seed + 1_000_003 * (constraint_index + 1),
            device=device,
            dtype=dtype,
        )
        samples[:, param_indices[0]] = simplex[:, 0]
        samples[:, param_indices[1]] = simplex[:, 1]

    return samples


def run_random_search(args: argparse.Namespace) -> None:
    if args.num_samples <= 0:
        raise ValueError("--num-samples must be at least 1")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be at least 1")

    config = three_way.load_experiment_config(args.config)

    dtype = resolve_torch_dtype(args.dtype)
    device = torch.device(args.device)
    evaluation_mode = "primary_only_3way"

    if not config.merge.params:
        raise ValueError("Experiment config has no merge parameters to sample")

    runner = three_way.ThreeWayExperimentRunner(config)
    param_space = runner.space
    strategy = (config.merge.strategy or "").strip()

    signature = compute_random_signature(
        config,
        dtype=args.dtype,
        device=args.device,
        batch_size=args.batch_size,
        seed=args.seed,
        evaluation_mode=evaluation_mode,
    )

    csv_path, json_path = default_output_paths(
        config,
        signature,
        csv_override=args.csv,
        json_override=args.json,
        suffix=three_way.derive_config_suffix(args.config),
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

    total_requested = args.num_samples
    evaluated = 0
    duplicate_attempts = 0
    draw_index = 0

    def sample_batch(needed: int) -> List[List[float]]:
        nonlocal draw_index, duplicate_attempts
        batch: List[List[float]] = []
        attempts = 0
        max_attempts = max(needed * 25, 100)
        while len(batch) < needed and attempts < max_attempts:
            remaining = needed - len(batch)
            sample_count = max(remaining * 3, remaining)
            random_vals = sample_three_way(
                param_space,
                strategy,
                sample_count,
                seed=args.seed + draw_index,
                dtype=torch.double,
                device=torch.device("cpu"),
            )
            draw_index += 1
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
            key_data = record.get("key")
            key_tuple: Tuple[float, ...]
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
        required=True,
        help="Path to 3-way experiment config JSON.",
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
        help="Destination CSV path.",
    )
    parser.add_argument(
        "--json",
        type=str,
        default=None,
        help="Destination JSON path.",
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
