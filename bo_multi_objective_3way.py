#!/usr/bin/env python3
"""Three-way multi-objective BO runner for model merge experiments.

This module leaves bo_multi_objective.py untouched. It reuses the existing BO
loop and evaluation machinery, while adding 3-model config parsing, 3-model
merge spec construction, and simplex-constrained acquisition optimization for
strategies that derive weight_c as 1 - weight_a - weight_b.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from botorch.optim import optimize_acqf
from botorch.utils.sampling import draw_sobol_samples

import bo_multi_objective as base
import merging.block_linear_3way  # noqa: F401 - register strategy on import
import merging.linear_3way  # noqa: F401 - register strategy on import
import merging.ties_3way  # noqa: F401 - register strategy on import
from bo_multi_objective import (
    BOConfig,
    BOSettings,
    MergeParamConfig,
    MergeSettings,
    ObjectiveConfig,
    resolve_torch_dtype,
)
from merging import MergeSpec, run_merge

StrategyConstraint = Tuple[Tuple[str, ...], float]
BLOCK_LINEAR_3WAY_STRATEGIES = {
    "block_linear_2x_3way": 2,
    "block_linear_4x_3way": 4,
    "block_linear_6x_3way": 6,
}
STRATEGY_CONSTRAINT_REGISTRY: Dict[str, Tuple[StrategyConstraint, ...]] = {
    "linear_3way": ((("weight_a", "weight_b"), 1.0),),
    "slerp_3way": ((("weight_a", "weight_b"), 1.0),),
    "ties_3way": ((("weight_a", "weight_b"), 1.0),),
    **{
        strategy: tuple(
            ((f"weight_a_{idx}", f"weight_b_{idx}"), 1.0)
            for idx in range(num_blocks)
        )
        for strategy, num_blocks in BLOCK_LINEAR_3WAY_STRATEGIES.items()
    },
}
THREE_WAY_WEIGHT_STRATEGIES = set(STRATEGY_CONSTRAINT_REGISTRY)
SimplexConstraint = Tuple[torch.Tensor, torch.Tensor, float]
CONSTRAINT_SNAP_TOLERANCE = 1e-6

_ORIGINAL_GENERATE_INITIAL_DATA = base.generate_initial_data
_ORIGINAL_OPTIMIZE_ACQF_AND_GET_CANDIDATES = base.optimize_acqf_and_get_candidates
_ORIGINAL_STRATEGY_EXTREME_POINTS = base.strategy_extreme_points
_ACTIVE_RUNNER: Optional["ThreeWayExperimentRunner"] = None


@dataclass
class BaseModels3WayConfig:
    model_a: str
    model_b: str
    model_c: str
    base_model: Optional[str] = None
    tokenizer_source: Optional[str] = None


@dataclass
class Experiment3WayConfig:
    base_models: BaseModels3WayConfig
    merge: MergeSettings
    objectives: List[ObjectiveConfig]
    bo: BOSettings

    @property
    def param_names(self) -> List[str]:
        return [p.name for p in self.merge.params]


def load_experiment_config(path: Optional[str]) -> Experiment3WayConfig:
    if not path:
        raise ValueError("The 3-way runner requires an explicit JSON config path")

    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)

    base_cfg = BaseModels3WayConfig(**raw["base_models"])

    merge_raw = dict(raw["merge"])
    params_raw = merge_raw.pop("params")
    params_cfg = [MergeParamConfig(**item) for item in params_raw]
    merge_cfg = MergeSettings(params=params_cfg, **merge_raw)

    objectives_cfg = [ObjectiveConfig(**obj) for obj in raw["objectives"]]
    bo_cfg = BOSettings(**raw["bo"])

    if len(bo_cfg.ref_point) != len(objectives_cfg):
        raise ValueError("Length of bo.ref_point must match number of objectives")

    return Experiment3WayConfig(
        base_models=base_cfg,
        merge=merge_cfg,
        objectives=objectives_cfg,
        bo=bo_cfg,
    )


def derive_config_suffix(config_path: Optional[str]) -> Optional[str]:
    if not config_path:
        return None
    stem = Path(config_path).stem
    for suffix in ("ACprime", "BCprime", "ABC", "AB", "AC", "BC"):
        if stem.endswith(suffix):
            return suffix
    return None


class ThreeWayExperimentRunner(base.ExperimentRunner):
    def __init__(self, config: Experiment3WayConfig):
        super().__init__(config)
        self._validate_three_way_weights()

    def _validate_three_way_weights(self) -> None:
        strategy = (self.config.merge.strategy or "").strip()
        strategy_constraints = STRATEGY_CONSTRAINT_REGISTRY.get(strategy)
        if not strategy_constraints:
            return

        params_by_name = {param.name: param for param in self.config.merge.params}
        constrained_names = {
            name for param_names, _ in strategy_constraints for name in param_names
        }
        missing = sorted(constrained_names - set(params_by_name))
        if missing:
            raise ValueError(
                f"{strategy} requires constrained params in merge.params; missing {missing}"
            )
        if "weight_c" in params_by_name:
            raise ValueError(
                f"{strategy} derives weight_c as 1 - weight_a - weight_b; "
                "remove weight_c from merge.params"
            )
        for name in constrained_names:
            param = params_by_name[name]
            if param.lower < 0.0 or param.upper > 1.0:
                raise ValueError(
                    f"{strategy} expects {name} bounds inside [0, 1], "
                    f"got [{param.lower}, {param.upper}]"
                )

    def _run_merge(self, params: Dict[str, float]) -> Tuple[str, str]:
        slug = self.space.slug(params)
        out_dir = self.merge_root / slug
        models = {
            "model_a": self.config.base_models.model_a,
            "model_b": self.config.base_models.model_b,
            "model_c": self.config.base_models.model_c,
        }
        if self.config.base_models.base_model:
            models["base_model"] = self.config.base_models.base_model

        spec = MergeSpec(
            strategy=self.config.merge.strategy,
            models=models,
            params=params,
            output_dir=str(out_dir),
            dtype=self.config.merge.dtype,
            tokenizer_source=self.config.base_models.tokenizer_source,
            reuse_if_exists=self.config.merge.reuse,
            extra=self.config.merge.extra,
        )
        merged_path = run_merge(spec, verbose=False)
        return merged_path, slug


def _active_inequality_constraints(bounds: torch.Tensor) -> Optional[List[SimplexConstraint]]:
    if _ACTIVE_RUNNER is None:
        return None
    strategy = (_ACTIVE_RUNNER.config.merge.strategy or "").strip()
    strategy_constraints = STRATEGY_CONSTRAINT_REGISTRY.get(strategy)
    if not strategy_constraints:
        return None

    names = _ACTIVE_RUNNER.space.names
    constraints: List[SimplexConstraint] = []
    for param_names, rhs in strategy_constraints:
        try:
            param_indices = [names.index(name) for name in param_names]
        except ValueError as exc:
            raise ValueError(f"{strategy} requires params {list(param_names)} in merge.params") from exc

        # BoTorch constraints use sum(coeff * x) >= rhs, so this encodes
        # -sum(params) >= -rhs, i.e. sum(params) <= rhs.
        constraints.append(
            (
                torch.tensor(param_indices, dtype=torch.long, device=bounds.device),
                torch.full((len(param_indices),), -1.0, dtype=bounds.dtype, device=bounds.device),
                -float(rhs),
            )
        )
    return constraints


def _snap_registered_constraint_violations(X: torch.Tensor) -> torch.Tensor:
    if _ACTIVE_RUNNER is None or X.numel() == 0:
        return X

    strategy = (_ACTIVE_RUNNER.config.merge.strategy or "").strip()
    strategy_constraints = STRATEGY_CONSTRAINT_REGISTRY.get(strategy)
    if not strategy_constraints:
        return X

    snapped = X.detach().clone()
    flat = snapped.reshape(-1, snapped.shape[-1])
    names = _ACTIVE_RUNNER.space.names

    for param_names, rhs in strategy_constraints:
        try:
            param_indices = [names.index(name) for name in param_names]
        except ValueError as exc:
            raise ValueError(f"{strategy} requires params {list(param_names)} in merge.params") from exc

        index_tensor = torch.tensor(param_indices, dtype=torch.long, device=flat.device)
        constrained_sum = flat.index_select(-1, index_tensor).sum(dim=-1)
        rhs_tensor = torch.as_tensor(rhs, dtype=flat.dtype, device=flat.device)
        too_high = constrained_sum > rhs_tensor + CONSTRAINT_SNAP_TOLERANCE
        if bool(too_high.any().item()):
            row_index = int(too_high.nonzero(as_tuple=False)[0].item())
            raise ValueError(
                f"{strategy} candidate violates sum({list(param_names)}) <= {rhs}: "
                f"sum={float(constrained_sum[row_index].item())}"
            )

        near_boundary = constrained_sum > rhs_tensor
        if bool(near_boundary.any().item()):
            rows = near_boundary.nonzero(as_tuple=False).flatten()
            original_sums = constrained_sum.index_select(0, rows)
            scale = rhs_tensor / constrained_sum.index_select(0, rows)
            for row, original_sum, row_scale in zip(
                rows.tolist(),
                original_sums.tolist(),
                scale.tolist(),
            ):
                print(
                    "[constraint-snap] "
                    f"strategy={strategy} params={list(param_names)} row={row} "
                    f"sum_before={float(original_sum):.17g} rhs={float(rhs):.17g} "
                    f"scale={float(row_scale):.17g}",
                    flush=True,
                )
            for param_index in param_indices:
                flat[rows, param_index] = flat[rows, param_index] * scale

    return snapped


def _satisfies_inequality_constraints(
    X: torch.Tensor,
    inequality_constraints: Optional[List[SimplexConstraint]],
    *,
    tolerance: float = CONSTRAINT_SNAP_TOLERANCE,
) -> torch.Tensor:
    mask = torch.ones(X.shape[0], dtype=torch.bool, device=X.device)
    if not inequality_constraints:
        return mask

    for indices, coefficients, rhs in inequality_constraints:
        indices = indices.to(device=X.device)
        coefficients = coefficients.to(device=X.device, dtype=X.dtype)
        lhs = (X.index_select(-1, indices) * coefficients).sum(dim=-1)
        mask &= lhs >= float(rhs) - tolerance
    return mask


def generate_initial_data(
    n: int,
    bounds: torch.Tensor,
    *,
    seed: Optional[int] = None,
) -> torch.Tensor:
    inequality_constraints = _active_inequality_constraints(bounds)
    if not inequality_constraints:
        return _ORIGINAL_GENERATE_INITIAL_DATA(n, bounds, seed=seed)

    dim = bounds.shape[-1]
    unit_bounds = torch.stack(
        [
            torch.zeros(dim, dtype=bounds.dtype, device=bounds.device),
            torch.ones(dim, dtype=bounds.dtype, device=bounds.device),
        ]
    )
    accepted: List[torch.Tensor] = []
    accepted_count = 0
    pool_size = max(n * 8, 64)
    attempts = 0

    while accepted_count < n and attempts < 20:
        attempt_seed = None if seed is None else seed + attempts
        unit_X = draw_sobol_samples(
            bounds=unit_bounds,
            n=pool_size,
            q=1,
            seed=attempt_seed,
        ).squeeze(1)
        X = bounds[0] + (bounds[1] - bounds[0]) * unit_X
        valid_X = X[_satisfies_inequality_constraints(X, inequality_constraints)]
        if valid_X.numel() > 0:
            needed = n - accepted_count
            chunk = valid_X[:needed]
            accepted.append(chunk)
            accepted_count += chunk.shape[0]
        attempts += 1
        pool_size *= 2

    if accepted_count < n:
        raise RuntimeError(
            f"Unable to generate {n} initial constrained points after {attempts} attempts"
        )
    return _snap_registered_constraint_violations(torch.cat(accepted, dim=0)[:n])


def optimize_acqf_and_get_candidates(
    acqf,
    bounds: torch.Tensor,
    q: int = 1,
    num_restarts: Optional[int] = None,
    raw_samples: Optional[int] = None,
) -> torch.Tensor:
    inequality_constraints = _active_inequality_constraints(bounds)
    if not inequality_constraints:
        return _ORIGINAL_OPTIMIZE_ACQF_AND_GET_CANDIDATES(
            acqf,
            bounds,
            q=q,
            num_restarts=num_restarts,
            raw_samples=raw_samples,
        )

    d = bounds.shape[-1]
    num_restarts = 5 * d if num_restarts is None else num_restarts
    raw_samples = 50 * d if raw_samples is None else raw_samples

    candidates, _ = optimize_acqf(
        acq_function=acqf,
        bounds=bounds,
        q=q,
        num_restarts=num_restarts,
        raw_samples=raw_samples,
        inequality_constraints=inequality_constraints,
        options={"batch_limit": 5, "maxiter": 200},
        sequential=True,
    )
    return _snap_registered_constraint_violations(candidates.detach())


def strategy_extreme_points(
    space: base.ParameterSpace,
    strategy: str,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> List[torch.Tensor]:
    strategy_constraints = STRATEGY_CONSTRAINT_REGISTRY.get(strategy)
    if not strategy_constraints:
        return _ORIGINAL_STRATEGY_EXTREME_POINTS(space, strategy, dtype=dtype, device=device)

    if any(len(param_names) != 2 for param_names, _ in strategy_constraints):
        return []
    first_weight_names = {param_names[0] for param_names, _ in strategy_constraints}
    second_weight_names = {param_names[1] for param_names, _ in strategy_constraints}
    all_weight_names = first_weight_names | second_weight_names
    names = set(space.names)
    if all_weight_names - names:
        return []

    density_names = {p.name for p in space.params if p.name.startswith("density_")}
    lambda_names = {p.name for p in space.params if p.name == "lambda"}
    points: List[torch.Tensor] = []

    for weight_a, weight_b in ((1.0, 0.0), (0.0, 1.0), (0.0, 0.0)):
        values: List[float] = []
        for cfg in space.params:
            if cfg.name in first_weight_names:
                value = weight_a
            elif cfg.name in second_weight_names:
                value = weight_b
            elif cfg.name in density_names or cfg.name in lambda_names:
                value = 1.0
            else:
                value = 0.5 * (cfg.lower + cfg.upper)
            value = min(max(value, cfg.lower), cfg.upper)
            values.append(value)
        points.append(torch.tensor(values, dtype=dtype, device=device))

    return points


def run_bo_loop(cfg: BOConfig, runner: ThreeWayExperimentRunner):
    global _ACTIVE_RUNNER

    previous_runner = _ACTIVE_RUNNER
    old_generate = base.generate_initial_data
    old_optimize = base.optimize_acqf_and_get_candidates
    old_extremes = base.strategy_extreme_points

    _ACTIVE_RUNNER = runner
    base.generate_initial_data = generate_initial_data
    base.optimize_acqf_and_get_candidates = optimize_acqf_and_get_candidates
    base.strategy_extreme_points = strategy_extreme_points
    try:
        return base.run_bo_loop(cfg, runner)
    finally:
        base.generate_initial_data = old_generate
        base.optimize_acqf_and_get_candidates = old_optimize
        base.strategy_extreme_points = old_extremes
        _ACTIVE_RUNNER = previous_runner


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Three-way multi-objective BO for model merge experiments")
    p.add_argument("--config", type=str, required=True, help="Path to 3-way experiment JSON config")
    p.add_argument("--n-init", type=int, help="Override: initial Sobol evaluations")
    p.add_argument("--n-iter", type=int, help="Override: BO iterations")
    p.add_argument("--q", type=int, help="Override: candidates per iteration")
    p.add_argument("--seed", type=int, help="Override: random seed")
    p.add_argument("--device", type=str, help="Override: torch device for BO tensors")
    p.add_argument("--dtype", type=str, help="Override: torch dtype for BO tensors")
    p.add_argument("--ref-point", type=float, nargs="+", help="Override: hypervolume reference point")
    p.add_argument("--out", type=str, help="Override: output JSON path")
    p.add_argument(
        "--random-run",
        type=str,
        help="Path to random-run CSV progress file; used to seed initial points when available",
    )
    p.add_argument(
        "--include-model-points",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="If true, seed BO initial design with the three expert model parameter points",
    )
    p.add_argument(
        "--target-progress-rows",
        type=int,
        help="Continue BO attempts until the progress CSV has this many unique rows.",
    )
    return p


def main() -> None:
    args = build_argparser().parse_args()
    exp_cfg = load_experiment_config(args.config)
    bo_settings = base.apply_overrides(exp_cfg.bo, args, num_objectives=len(exp_cfg.objectives))

    runner = ThreeWayExperimentRunner(exp_cfg)
    suffix = derive_config_suffix(args.config)

    bo_cfg = BOConfig(
        dim=runner.space.dim,
        n_init=bo_settings.n_init,
        n_iter=bo_settings.n_iter,
        q=bo_settings.q,
        seed=bo_settings.seed,
        device=bo_settings.device,
        dtype=resolve_torch_dtype(bo_settings.dtype),
        ref_point=tuple(bo_settings.ref_point),
        out_path=bo_settings.out_path,
        results_suffix=suffix,
        include_model_points=bo_settings.include_model_points,
        random_run_path=args.random_run,
        target_progress_rows=bo_settings.target_progress_rows,
    )
    run_bo_loop(bo_cfg, runner)


if __name__ == "__main__":
    main()
