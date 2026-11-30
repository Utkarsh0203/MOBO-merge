#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from map_llm.config import ExperimentConfig, load_config

DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs/map_llm/qwen3_4b_ab.json"


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run plain MAP and/or Bayesian MAP with task-arithmetic or linear LLM merges "
            "and lm-eval objectives."
        )
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
        help=f"MAP LLM JSON config (default: {DEFAULT_CONFIG})",
    )
    parser.add_argument(
        "--method",
        choices=("plain", "bayesian", "both"),
        default="bayesian",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Override map.seed (search/merge seed); evaluation.seed is unchanged",
    )
    parser.add_argument(
        "--results-root", help="Override map.results_root from the config"
    )
    parser.add_argument(
        "--keep-merges",
        action="store_true",
        help="Keep materialized merged checkpoints after evaluation",
    )
    parser.add_argument(
        "--no-reuse-plain-initial",
        action="store_true",
        help=(
            "Re-evaluate Bayesian MAP's initial design instead of taking the "
            "values plain MAP already measured for the same points and seed"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print the resolved experiment without loading models",
    )
    return parser.parse_args()


def _apply_overrides(
    config: ExperimentConfig, arguments: argparse.Namespace
) -> ExperimentConfig:
    map_config = config.map
    merge_config = config.merge
    if arguments.seed is not None:
        map_config = replace(map_config, seed=arguments.seed)
    if arguments.results_root is not None:
        map_config = replace(map_config, results_root=arguments.results_root)
    if arguments.keep_merges:
        merge_config = replace(merge_config, cleanup_after_eval=False)
    resolved = replace(config, map=map_config, merge=merge_config)
    resolved.validate()
    return resolved


def _merge_output_root(config: ExperimentConfig, method: str) -> Path:
    # Seed and method both namespace the scratch merges so that several seeds
    # of the same experiment can run concurrently without one run deleting a
    # checkpoint another is still loading.
    return Path(config.merge.output_root) / f"seed-{config.map.seed}" / method


def _with_method_merge_output(
    config: ExperimentConfig, method: str
) -> ExperimentConfig:
    output_root = _merge_output_root(config, method)
    resolved = replace(config, merge=replace(config.merge, output_root=str(output_root)))
    resolved.validate()
    return resolved


def _plan(
    config: ExperimentConfig, method: str, *, reuse_plain_initial: bool = True
) -> dict[str, object]:
    methods = ["plain", "bayesian"] if method == "both" else [method]
    objective_count = len(config.objectives)
    # The linear design adds a point per angular bin BayOpt's opening points
    # leave empty, and pays for each with one update round.
    from map_llm.sampling import bayesian_initial_design

    initial_design = len(
        bayesian_initial_design(
            config.resolved_bayesian_initial_points,
            config.dimension,
            config.map.seed,
        )
    )
    bayesian_updates = (
        config.bayesian_rounds(initial_design) * config.map.bayesian_update_points
    )
    bayesian_update_candidates = objective_count * bayesian_updates
    pareto_objective_evaluations = (
        2 * config.map.pareto_eval_points * objective_count
    )
    plain_training_evaluations = config.resolved_plain_points * objective_count
    bayesian_training_evaluations = objective_count * (
        initial_design + bayesian_updates
    )
    return {
        "experiment": config.name,
        "methods": methods,
        "search_seed": config.map.seed,
        "evaluation_seed": config.evaluation.seed,
        "base_model": config.models.base_model,
        "experts": dict(
            zip(config.models.expert_names, config.models.experts)
        ),
        "objectives": [
            {
                "name": item.name,
                "task": item.task,
                "metric": item.metric,
                "split_ratio": item.split_ratio,
                "split_seed": item.split_seed,
            }
            for item in config.objectives
        ],
        "merge_strategy": config.merge.strategy,
        "merge_equation": config.merge_equation,
        "parameter_order": config.parameter_names,
        "decision_dimension": config.dimension,
        "quadratic_parameter_count": config.quadratic_parameter_count,
        "coefficient_bounds": [0.0, 1.0],
        "plain_training_candidates": config.resolved_plain_points,
        "plain_training_objective_evaluations": plain_training_evaluations,
        "plain_pareto_objective_evaluations": pareto_objective_evaluations,
        "plain_total_objective_evaluations": (
            plain_training_evaluations + pareto_objective_evaluations
        ),
        "plain_pareto_merge_processes_upper_bound": config.map.pareto_eval_points,
        "plain_materialized_candidates_upper_bound": (
            config.resolved_plain_points + config.map.pareto_eval_points
        ),
        "bayesian_initial_candidates": initial_design,
        "bayesian_initial_shared_with_bayopt": config.resolved_bayesian_initial_points,
        "bayesian_updates_per_objective": bayesian_updates,
        "bayesian_update_merge_processes_upper_bound": bayesian_update_candidates,
        "bayesian_training_objective_evaluations": bayesian_training_evaluations,
        "bayesian_pareto_objective_evaluations": pareto_objective_evaluations,
        "bayesian_total_objective_evaluations": (
            bayesian_training_evaluations + pareto_objective_evaluations
        ),
        "bayesian_pareto_merge_processes_upper_bound": config.map.pareto_eval_points,
        "bayesian_materialized_candidates_upper_bound": (
            initial_design
            + bayesian_update_candidates
            + config.map.pareto_eval_points
        ),
        "pareto_candidates_evaluated_per_method": config.map.pareto_eval_points,
        "pareto_partitions": ["primary", "complement"],
        "results_root": config.map.results_root,
        "merge_output_roots": {
            item: str(_merge_output_root(config, item)) for item in methods
        },
        "cleanup_after_eval": config.merge.cleanup_after_eval,
        "reference_point": config.map.ref_point,
        "reuse_plain_initial": reuse_plain_initial,
    }


def _validate_local_models(config: ExperimentConfig) -> None:
    configured = list(config.models.experts)
    if config.merge.strategy == "task_arithmetic" and config.models.base_model:
        configured.append(config.models.base_model)
    if config.models.tokenizer_source is not None:
        configured.append(config.models.tokenizer_source)

    missing = sorted(
        {
            str(path)
            for value in configured
            if (path := Path(value).expanduser()).is_absolute()
            and not path.exists()
        }
    )
    if missing:
        formatted = "\n  - ".join(missing)
        raise FileNotFoundError(
            "Configured checkpoint directories are missing:\n"
            f"  - {formatted}\n"
            "MAP reads the same checkpoint folders as the MOBO configs. Edit the "
            "paths under `models` in the config (see docs/REPRODUCING.md)."
        )



def main() -> None:
    arguments = _parse_arguments()
    config = _apply_overrides(load_config(arguments.config), arguments)
    reuse_plain_initial = not arguments.no_reuse_plain_initial
    plan = _plan(config, arguments.method, reuse_plain_initial=reuse_plain_initial)
    print(json.dumps(plan, indent=2))
    if arguments.dry_run:
        return

    _validate_local_models(config)

    # Keep heavyweight lm-eval/vLLM imports out of validation-only runs.
    from map_llm.runner import run_method

    methods = (
        ["plain", "bayesian"]
        if arguments.method == "both"
        else [arguments.method]
    )
    for method in methods:
        run_method(
            _with_method_merge_output(config, method),
            method,
            reuse_plain_initial=reuse_plain_initial,
        )


if __name__ == "__main__":
    main()
