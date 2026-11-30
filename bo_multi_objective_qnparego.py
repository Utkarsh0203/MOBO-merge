"""
Multi-objective Bayesian Optimization (qNParEGO) for merging two models.

This module delegates shared experiment/config/runner/loop logic to
`bo_multi_objective.py` and only keeps the qNParEGO-specific acquisition setup
plus the `results_qnparego` output routing.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional

import torch
from botorch.acquisition.monte_carlo import qNoisyExpectedImprovement
from botorch.acquisition.objective import GenericMCObjective
from botorch.models import SingleTaskGP
from botorch.optim import optimize_acqf
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.multi_objective.scalarization import get_chebyshev_scalarization
from botorch.utils.sampling import sample_simplex

import bo_multi_objective as shared
from bo_multi_objective import (
    BOConfig,
    BOSettings,
    DEFAULT_EXPERIMENT_CONFIG,
    BaseModelsConfig,
    ExperimentConfig,
    ExperimentRunner,
    MergeParamConfig,
    MergeSettings,
    ObjectiveConfig,
    ParameterSpace,
    apply_overrides,
    build_argparser as build_shared_argparser,
    compute_config_signature,
    compute_hv,
    compute_pareto,
    derive_config_suffix,
    generate_initial_data,
    key_from_str,
    key_to_str,
    load_cached_progress,
    load_experiment_config,
    make_param_key,
    make_param_key_from_sequence,
    resolve_torch_dtype,
    seed_everything,
    strategy_extreme_points,
)

RESULTS_DIR = Path("results_qnparego")
ROUND_DIGITS = shared.ROUND_DIGITS
get_model = shared.get_model
append_progress_rows = shared.append_progress_rows


# Re-export the shared BO building blocks so this module remains a thin
# specialization instead of maintaining a forked copy.
__all__ = [
    "BOConfig",
    "BOSettings",
    "DEFAULT_EXPERIMENT_CONFIG",
    "BaseModelsConfig",
    "ExperimentConfig",
    "ExperimentRunner",
    "MergeParamConfig",
    "MergeSettings",
    "ObjectiveConfig",
    "ParameterSpace",
    "ROUND_DIGITS",
    "append_progress_rows",
    "apply_overrides",
    "build_argparser",
    "compute_config_signature",
    "compute_hv",
    "compute_pareto",
    "derive_config_suffix",
    "generate_initial_data",
    "get_model",
    "get_nehi_acqf",
    "get_progress_csv_path",
    "key_from_str",
    "key_to_str",
    "load_cached_progress",
    "load_experiment_config",
    "main",
    "make_param_key",
    "make_param_key_from_sequence",
    "optimize_acqf_and_get_candidates",
    "resolve_torch_dtype",
    "run_bo_loop",
    "seed_everything",
    "strategy_extreme_points",
]


@dataclass(frozen=True)
class QNParEGOAcqfSpec:
    model: SingleTaskGP
    train_X: torch.Tensor
    train_Y: torch.Tensor
    pred: torch.Tensor


def get_progress_csv_path(
    bo_cfg: BOConfig,
    config_signature: str,
    *,
    strategy: str,
    suffix: Optional[str],
) -> Path:
    out_path = Path(bo_cfg.out_path)
    stem = out_path.stem or "bo_progress"
    csv_name = f"{stem}__progress_{config_signature}.csv"
    base_dir = RESULTS_DIR / strategy
    if suffix:
        base_dir = base_dir / suffix
    base_dir = base_dir / "bo"
    requested_results_dir = Path("results")
    if RESULTS_DIR in out_path.parents or requested_results_dir in out_path.parents:
        base_dir = out_path.parent
    return base_dir / csv_name


def get_nehi_acqf(
    model: SingleTaskGP,
    train_X: torch.Tensor,
    train_Y: torch.Tensor,
    ref_point: List[float],
) -> QNParEGOAcqfSpec:
    del ref_point
    with torch.no_grad():
        pred = model.posterior(train_X).mean
    return QNParEGOAcqfSpec(
        model=model,
        train_X=train_X,
        train_Y=train_Y,
        pred=pred,
    )


def _build_qnparego_acqf(
    spec: QNParEGOAcqfSpec,
    sampler: SobolQMCNormalSampler,
) -> qNoisyExpectedImprovement:
    weights = sample_simplex(
        spec.train_Y.shape[-1],
        dtype=spec.train_Y.dtype,
        device=spec.train_Y.device,
    ).squeeze(0)
    objective = GenericMCObjective(
        get_chebyshev_scalarization(weights=weights, Y=spec.pred)
    )
    return qNoisyExpectedImprovement(
        model=spec.model,
        objective=objective,
        X_baseline=spec.train_X,
        sampler=sampler,
        prune_baseline=True,
    )


def optimize_acqf_and_get_candidates(
    acqf: QNParEGOAcqfSpec,
    bounds: torch.Tensor,
    q: int = 1,
    num_restarts: Optional[int] = None,
    raw_samples: Optional[int] = None,
) -> torch.Tensor:
    d = bounds.shape[-1]
    num_restarts = 5 * d if num_restarts is None else num_restarts
    raw_samples = 50 * d if raw_samples is None else raw_samples

    sampler = SobolQMCNormalSampler(sample_shape=torch.Size([128]))
    acqf_list = [_build_qnparego_acqf(acqf, sampler) for _ in range(q)]
    candidates: List[torch.Tensor] = []
    pending: Optional[torch.Tensor] = None

    for index, acqf_fn in enumerate(acqf_list):
        if pending is not None:
            acqf_fn.set_X_pending(pending)

        candidate, _ = optimize_acqf(
            acq_function=acqf_fn,
            bounds=bounds,
            q=1,
            num_restarts=num_restarts,
            raw_samples=raw_samples,
            options={"batch_limit": 5, "maxiter": 200},
            sequential=True,
        )
        candidate = candidate.detach()
        candidates.append(candidate)
        pending = candidate if pending is None else torch.cat([pending, candidate], dim=0)

        for future_acqf in acqf_list[index + 1 :]:
            future_acqf.set_X_pending(pending)

    if not candidates:
        return torch.empty(0, bounds.shape[-1], dtype=bounds.dtype, device=bounds.device)
    return torch.cat(candidates, dim=0)


def _shared_path(*parts: object) -> Path:
    if len(parts) == 1 and str(parts[0]) == "results":
        return RESULTS_DIR
    return Path(*parts)


@contextmanager
def _patched_shared_runtime(*, patch_results_path: bool = True) -> Iterator[None]:
    originals = {
        "Path": shared.Path,
        "get_progress_csv_path": shared.get_progress_csv_path,
        "get_nehi_acqf": shared.get_nehi_acqf,
        "optimize_acqf_and_get_candidates": shared.optimize_acqf_and_get_candidates,
    }
    shared.Path = _shared_path if patch_results_path else originals["Path"]
    shared.get_progress_csv_path = get_progress_csv_path
    shared.get_nehi_acqf = get_nehi_acqf
    shared.optimize_acqf_and_get_candidates = optimize_acqf_and_get_candidates
    try:
        yield
    finally:
        for name, value in originals.items():
            setattr(shared, name, value)


def run_bo_loop(cfg: BOConfig, runner: ExperimentRunner):
    out_path = Path(cfg.out_path)
    explicit_results_path = Path("results") in out_path.parents
    with _patched_shared_runtime(patch_results_path=not explicit_results_path):
        return shared.run_bo_loop(cfg, runner)


def build_argparser() -> argparse.ArgumentParser:
    parser = build_shared_argparser()
    parser.description = "Multi-objective qNParEGO for model merge experiments"
    for action in parser._actions:
        if action.dest == "random_run" and "--init-from-csv" not in action.option_strings:
            action.option_strings.append("--init-from-csv")
            parser._option_string_actions["--init-from-csv"] = action
            break
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    exp_cfg = load_experiment_config(args.config)
    bo_settings = apply_overrides(exp_cfg.bo, args, num_objectives=len(exp_cfg.objectives))

    runner = ExperimentRunner(exp_cfg)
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
        resume_matching_progress=args.resume_matching_progress,
        target_progress_rows=bo_settings.target_progress_rows,
    )
    run_bo_loop(bo_cfg, runner)


if __name__ == "__main__":
    main()
