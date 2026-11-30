#!/usr/bin/env python3
"""Shared seaborn-styled HV plotting for benchmark result folders."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
import torch
from botorch.utils.multi_objective.hypervolume import Hypervolume
from botorch.utils.multi_objective.pareto import is_non_dominated

DEFAULT_REF_POINT = [0.25, 0.5]
FONT_SIZE = 28
TITLE_FONTSIZE = FONT_SIZE
LABEL_FONTSIZE = FONT_SIZE
LEGEND_FONTSIZE = 22
TICK_FONTSIZE = 20
LINE_WIDTH = 3
SEED_PATTERN = re.compile(r"_s(\d+)")

sns.set()
sns.set_style("whitegrid")
plt.rc("xtick", labelsize=FONT_SIZE)
plt.rc("ytick", labelsize=FONT_SIZE)

STRATEGY_LABELS = {
    "linear": "Linear",
    "linear_3way": "Linear",
    "slerp": "SLERP",
    "ties": "TIES",
    "ties_3way": "TIES",
    "block_linear_2x": "Block Linear 2x",
    "block_linear_2x_3way": "Block Linear 2x",
    "block_linear_4x": "Block Linear 4x",
    "block_linear_4x_3way": "Block Linear 4x",
    "block_linear_6x": "Block Linear 6x",
    "block_linear_6x_3way": "Block Linear 6x",
    "block_linear_8x": "Block Linear 8x",
    "block_linear_8x_3way": "Block Linear 8x",
}

STRATEGY_COLORS = {
    "linear": "#1f77b4",
    "linear_3way": "#1f77b4",
    "slerp": "#ff7f0e",
    "ties": "#2ca02c",
    "ties_3way": "#2ca02c",
    "block_linear_2x": "#8c564b",
    "block_linear_2x_3way": "#8c564b",
    "block_linear_4x": "#d62728",
    "block_linear_4x_3way": "#d62728",
    "block_linear_6x": "#9467bd",
    "block_linear_6x_3way": "#9467bd",
    "block_linear_8x": "#9467bd",
    "block_linear_8x_3way": "#9467bd",
}

TEST_HV_MARKERS = {
    "bo": "o",
    "random": "s",
    "qnparego": "^",
}


@dataclass(frozen=True)
class BORun:
    seed: int
    csv_path: Path
    config_path: Path
    n_init: int


@dataclass(frozen=True)
class RandomRun:
    seed: int
    csv_path: Path
    prefill_csv: Path
    prefill_count: int


@dataclass(frozen=True)
class StrategyData:
    key: str
    label: str
    ref_point: List[float]
    max_points: Optional[int]
    bo_runs: List[BORun]
    random_runs: List[RandomRun]
    qnparego_runs: List[BORun]


@dataclass(frozen=True)
class TestHVSummary:
    mean: float
    sem: float
    seeds: Tuple[int, ...]
    expected_run_count: int


def parse_seed(path: Path) -> Optional[int]:
    match = SEED_PATTERN.search(path.name)
    if not match:
        return None
    return int(match.group(1))


def load_objective_points(csv_path: Path, limit: Optional[int] = None) -> List[List[float]]:
    points: List[List[float]] = []
    try:
        with csv_path.open("r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                return points
            objective_columns = [name for name in reader.fieldnames if name and name.startswith("obj_")]
            if not objective_columns:
                return points

            for row in reader:
                try:
                    point = [float(row[column]) for column in objective_columns]
                except (TypeError, ValueError):
                    continue
                points.append(point)
                if limit is not None and len(points) >= limit:
                    break
    except OSError:
        return []
    return points


def load_test_objective_points(csv_path: Path) -> List[List[float]]:
    points: List[List[float]] = []
    try:
        with csv_path.open("r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                return points
            objective_columns = [
                name
                for name in reader.fieldnames
                if name and name.startswith("obj_") and name.endswith("_test")
            ]
            if not objective_columns:
                return points

            for row in reader:
                try:
                    point = [float(row[column]) for column in objective_columns]
                except (TypeError, ValueError):
                    continue
                if all(math.isfinite(value) for value in point):
                    points.append(point)
    except OSError:
        return []
    return points


def load_run_config(config_path: Path) -> Tuple[List[float], int]:
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return list(DEFAULT_REF_POINT), 0

    bo_cfg = payload.get("bo") or {}
    ref_point = bo_cfg.get("ref_point")
    if (
        not isinstance(ref_point, list)
        or len(ref_point) < 2
        or not all(isinstance(value, (int, float)) for value in ref_point)
    ):
        parsed_ref_point = list(DEFAULT_REF_POINT)
    else:
        parsed_ref_point = [float(value) for value in ref_point]

    n_init_raw = bo_cfg.get("n_init")
    if not isinstance(n_init_raw, int):
        for key in ("num_initial_points", "n_initial_points", "num_sobol", "n_init_points"):
            candidate = bo_cfg.get(key)
            if isinstance(candidate, int):
                n_init_raw = candidate
                break

    n_init = n_init_raw if isinstance(n_init_raw, int) and n_init_raw > 0 else 0
    return parsed_ref_point, n_init


def hypervolume_from_points(points: Sequence[Sequence[float]], ref_point: Sequence[float]) -> float:
    if not points:
        return math.nan
    tensor = torch.tensor(points, dtype=torch.double)
    pareto_mask = is_non_dominated(tensor)
    pareto_front = tensor[pareto_mask]
    hv = Hypervolume(ref_point=torch.tensor(ref_point, dtype=pareto_front.dtype, device=pareto_front.device))
    return float(hv.compute(pareto_front))


def hypervolume_progress(points: Sequence[Sequence[float]], ref_point: Sequence[float]) -> List[float]:
    hv_values: List[float] = []
    evaluations: List[Sequence[float]] = []
    for point in points:
        evaluations.append(point)
        hv_values.append(hypervolume_from_points(evaluations, ref_point))
    return hv_values


def prepend_prefill_points(
    base_points: Sequence[Sequence[float]],
    prefill_points: Sequence[Sequence[float]],
    count: int,
) -> List[List[float]]:
    if count <= 0 or not prefill_points:
        return [list(point) for point in base_points]
    combined: List[List[float]] = [list(point) for point in prefill_points[:count]]
    combined.extend(list(point) for point in base_points)
    return combined


def aggregate_series(series_list: Sequence[Sequence[float]]) -> Tuple[List[int], List[float], List[float]]:
    trimmed = [list(series) for series in series_list if series]
    if not trimmed:
        return [], [], []
    min_len = min(len(series) for series in trimmed)
    trimmed = [series[:min_len] for series in trimmed]
    iterations = list(range(1, min_len + 1))
    means: List[float] = []
    sems: List[float] = []

    for idx in range(min_len):
        samples = [series[idx] for series in trimmed]
        means.append(statistics.fmean(samples))
        if len(samples) > 1:
            sems.append(statistics.pstdev(samples) / math.sqrt(len(samples)))
        else:
            sems.append(0.0)

    return iterations, means, sems


def offset_progress_with_prefill_anchor(progress: Sequence[float], prefill_count: int) -> Tuple[int, List[float]]:
    if prefill_count <= 0:
        return 0, list(progress)

    if len(progress) < prefill_count:
        return 0, []

    anchored_progress = [progress[prefill_count - 1]]
    anchored_progress.extend(progress[prefill_count:])
    return 0, anchored_progress


def aggregate_offset_series(
    series_list: Sequence[Tuple[int, Sequence[float]]],
) -> Tuple[List[int], List[float], List[float]]:
    normalized = [(start, list(series)) for start, series in series_list if series]
    if not normalized:
        return [], [], []

    iteration_sets = [set(range(start, start + len(series))) for start, series in normalized]
    common_iterations = sorted(set.intersection(*iteration_sets))
    if not common_iterations:
        return [], [], []

    means: List[float] = []
    sems: List[float] = []
    for iteration in common_iterations:
        samples = [series[iteration - start] for start, series in normalized]
        means.append(statistics.fmean(samples))
        if len(samples) > 1:
            sems.append(statistics.pstdev(samples) / math.sqrt(len(samples)))
        else:
            sems.append(0.0)

    return common_iterations, means, sems


def discover_seeded_files(directory: Path, suffix: str) -> Dict[int, Path]:
    if not directory.exists():
        return {}
    seeded_files: Dict[int, Path] = {}
    for path in sorted(directory.glob(f"*{suffix}")):
        seed = parse_seed(path)
        if seed is None:
            continue
        seeded_files[seed] = path
    return seeded_files


def filter_seeds_by_relative_length(
    seeds: Sequence[int],
    csv_by_seed: Dict[int, Path],
    *,
    min_run_length_ratio: Optional[float],
    require_full_run_length: bool,
    run_label: str,
) -> Tuple[List[int], Dict[int, int]]:
    lengths = {seed: len(load_objective_points(csv_by_seed[seed])) for seed in seeds}
    kept_seeds = list(seeds)
    if not lengths:
        return kept_seeds, lengths

    largest_length = max(lengths.values())
    if min_run_length_ratio is not None:
        minimum_length = math.ceil(largest_length * min_run_length_ratio)
        ratio_kept_seeds: List[int] = []
        for seed in kept_seeds:
            run_length = lengths[seed]
            if run_length >= minimum_length:
                ratio_kept_seeds.append(seed)
            else:
                print(
                    f"[warn] Skipping {run_label} seed {seed}: {run_length} objective rows is below "
                    f"{min_run_length_ratio:.0%} of the largest run ({largest_length} objective rows)."
                )
        kept_seeds = ratio_kept_seeds

    if require_full_run_length:
        before_full_filter = list(kept_seeds)
        kept_seeds = [seed for seed in before_full_filter if lengths[seed] == largest_length]
        excluded_seeds = [seed for seed in before_full_filter if lengths[seed] != largest_length]
        if excluded_seeds:
            excluded_details = ", ".join(f"s{seed}={lengths[seed]}" for seed in excluded_seeds)
            print(
                f"[info] {run_label}: excluded {len(excluded_seeds)}/{len(before_full_filter)} "
                f"incomplete CSV(s) below full length ({largest_length} objective rows): "
                f"{excluded_details}."
            )
        else:
            print(
                f"[info] {run_label}: excluded 0/{len(before_full_filter)} incomplete CSV(s); "
                f"full length is {largest_length} objective rows."
            )
    return kept_seeds, lengths


def strategy_label(strategy: str) -> str:
    return STRATEGY_LABELS.get(strategy, strategy.replace("_", " ").title())


def build_strategy_data(
    results_root: Path,
    strategy: str,
    *,
    benchmark_group: str,
    drop_last_seed_runs: bool,
    min_run_length_ratio: Optional[float],
    require_full_run_length: bool,
) -> Optional[StrategyData]:
    strategy_root = results_root / strategy / benchmark_group
    bo_dir = strategy_root / "bo"
    random_dir = strategy_root / "random"
    qnparego_dir = strategy_root / "qnparego"
    bo_csv_by_seed = discover_seeded_files(bo_dir, ".csv")
    bo_config_by_seed = discover_seeded_files(bo_dir / "configs", ".json")

    bo_seeds = sorted(set(bo_csv_by_seed) & set(bo_config_by_seed))
    if drop_last_seed_runs and bo_seeds:
        bo_seeds = bo_seeds[:-1]
    if not bo_seeds:
        return None

    bo_runs_by_seed: Dict[int, BORun] = {}
    ref_point = list(DEFAULT_REF_POINT)
    for seed in bo_seeds:
        csv_path = bo_csv_by_seed[seed]
        config_path = bo_config_by_seed[seed]
        run_ref_point, n_init = load_run_config(config_path)
        ref_point = run_ref_point
        bo_runs_by_seed[seed] = BORun(
            seed=seed,
            csv_path=csv_path,
            config_path=config_path,
            n_init=n_init,
        )

    bo_seeds, bo_lengths = filter_seeds_by_relative_length(
        bo_seeds,
        bo_csv_by_seed,
        min_run_length_ratio=min_run_length_ratio,
        require_full_run_length=require_full_run_length,
        run_label=f"{strategy} BO",
    )
    bo_runs = [bo_runs_by_seed[seed] for seed in bo_seeds]
    if not bo_runs:
        return None
    max_points = min(bo_lengths[seed] for seed in bo_seeds)

    random_csv_by_seed = discover_seeded_files(random_dir, ".csv")
    random_seeds = sorted(random_csv_by_seed)
    if drop_last_seed_runs and random_seeds:
        random_seeds = random_seeds[:-1]
    random_seeds, _ = filter_seeds_by_relative_length(
        random_seeds,
        random_csv_by_seed,
        min_run_length_ratio=min_run_length_ratio,
        require_full_run_length=require_full_run_length,
        run_label=f"{strategy} random",
    )

    random_runs: List[RandomRun] = []
    for seed in random_seeds:
        bo_run = bo_runs_by_seed.get(seed)
        if bo_run is None:
            continue
        random_runs.append(
            RandomRun(
                seed=seed,
                csv_path=random_csv_by_seed[seed],
                prefill_csv=bo_run.csv_path,
                prefill_count=bo_run.n_init,
            )
        )

    qnparego_csv_by_seed = discover_seeded_files(qnparego_dir, ".csv")
    qnparego_config_by_seed = discover_seeded_files(qnparego_dir / "configs", ".json")
    qnparego_seeds = sorted(set(qnparego_csv_by_seed) & set(qnparego_config_by_seed))
    if drop_last_seed_runs and qnparego_seeds:
        qnparego_seeds = qnparego_seeds[:-1]
    qnparego_seeds, _ = filter_seeds_by_relative_length(
        qnparego_seeds,
        qnparego_csv_by_seed,
        min_run_length_ratio=min_run_length_ratio,
        require_full_run_length=require_full_run_length,
        run_label=f"{strategy} qNParEGO",
    )

    qnparego_runs: List[BORun] = []
    for seed in qnparego_seeds:
        _, n_init = load_run_config(qnparego_config_by_seed[seed])
        qnparego_runs.append(
            BORun(
                seed=seed,
                csv_path=qnparego_csv_by_seed[seed],
                config_path=qnparego_config_by_seed[seed],
                n_init=n_init,
            )
        )

    return StrategyData(
        key=strategy,
        label=strategy_label(strategy),
        ref_point=ref_point,
        max_points=max_points,
        bo_runs=bo_runs,
        random_runs=random_runs,
        qnparego_runs=qnparego_runs,
    )


def gather_method_series(strategy_data: StrategyData) -> Dict[str, Tuple[List[int], List[float], List[float]]]:
    ref_point = strategy_data.ref_point
    max_points = strategy_data.max_points
    points_cache: Dict[Path, List[List[float]]] = {}

    def get_points(csv_path: Path) -> List[List[float]]:
        if csv_path not in points_cache:
            points_cache[csv_path] = load_objective_points(csv_path)
        return points_cache[csv_path]

    bo_runs: List[Tuple[int, List[float]]] = []
    for run in strategy_data.bo_runs:
        points = list(get_points(run.csv_path))
        if isinstance(max_points, int) and max_points > 0:
            points = points[:max_points]
        bo_runs.append(offset_progress_with_prefill_anchor(hypervolume_progress(points, ref_point), run.n_init))

    random_runs: List[Tuple[int, List[float]]] = []
    for run in strategy_data.random_runs:
        random_points = list(get_points(run.csv_path))
        prefill_points = get_points(run.prefill_csv)
        combined_points = prepend_prefill_points(random_points, prefill_points, run.prefill_count)
        if isinstance(max_points, int) and max_points > 0:
            combined_points = combined_points[:max_points]
        random_runs.append(
            offset_progress_with_prefill_anchor(hypervolume_progress(combined_points, ref_point), run.prefill_count)
        )

    qnparego_runs: List[Tuple[int, List[float]]] = []
    for run in strategy_data.qnparego_runs:
        qnparego_points = list(get_points(run.csv_path))
        if isinstance(max_points, int) and max_points > 0:
            qnparego_points = qnparego_points[:max_points]
        qnparego_runs.append(
            offset_progress_with_prefill_anchor(hypervolume_progress(qnparego_points, ref_point), run.n_init)
        )

    return {
        "bo": aggregate_offset_series(bo_runs),
        "random": aggregate_offset_series(random_runs),
        "qnparego": aggregate_offset_series(qnparego_runs),
    }


def gather_test_hv_summaries(strategy_data: StrategyData) -> Dict[str, TestHVSummary]:
    summaries: Dict[str, TestHVSummary] = {}
    method_runs = {
        "bo": strategy_data.bo_runs,
        "random": strategy_data.random_runs,
        "qnparego": strategy_data.qnparego_runs,
    }

    for method, runs in method_runs.items():
        hypervolumes: List[float] = []
        seeds: List[int] = []
        for run in runs:
            source_csv = run.csv_path
            test_csv = source_csv.parent / "test" / f"{source_csv.stem}__pareto_test.csv"
            if not test_csv.is_file():
                continue
            points = load_test_objective_points(test_csv)
            if not points:
                print(f"[warn] Skipping empty or invalid Pareto-test CSV: {test_csv}")
                continue
            if any(len(point) != len(strategy_data.ref_point) for point in points):
                print(
                    f"[warn] Skipping Pareto-test CSV with objective dimension mismatch: "
                    f"{test_csv}"
                )
                continue
            hypervolumes.append(hypervolume_from_points(points, strategy_data.ref_point))
            seeds.append(run.seed)

        if not hypervolumes:
            continue

        mean = statistics.fmean(hypervolumes)
        sem = (
            statistics.pstdev(hypervolumes) / math.sqrt(len(hypervolumes))
            if len(hypervolumes) > 1
            else 0.0
        )
        summaries[method] = TestHVSummary(
            mean=mean,
            sem=sem,
            seeds=tuple(seeds),
            expected_run_count=len(runs),
        )
        coverage = f"{len(hypervolumes)}/{len(runs)}"
        message = (
            f"[info] {strategy_data.label} ({method} held-out test): "
            f"using {coverage} seed CSV(s), mean HV={mean:.6f}, "
            f"95% CI=±{1.96 * sem:.6f}."
        )
        if len(hypervolumes) < len(runs):
            message += " Missing or invalid test CSVs were skipped."
        print(message)

    return summaries


def plot_single_style(
    output_path: Path,
    strategies: Sequence[str],
    strategy_data_by_key: Dict[str, StrategyData],
    *,
    title: str,
    include_qnparego: bool = False,
    include_test_hv: bool = False,
) -> None:
    series_by_strategy = {
        strategy: gather_method_series(strategy_data_by_key[strategy])
        for strategy in strategies
        if strategy in strategy_data_by_key
    }
    test_hv_by_strategy = (
        {
            strategy: gather_test_hv_summaries(strategy_data_by_key[strategy])
            for strategy in strategies
            if strategy in strategy_data_by_key
        }
        if include_test_hv
        else {}
    )
    test_hv_methods = {
        method
        for summaries in test_hv_by_strategy.values()
        for method in summaries
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))

    method_styles = [("random", "Random", 0.6)]
    if include_qnparego:
        method_styles.append(("qnparego", "MOBO-Merge qNParEGO", 0.85))
    method_styles.append(("bo", "MOBO-Merge NEHVI", 0.9))

    palette = sns.color_palette("tab10", n_colors=4)
    method_colors = {
        "bo": "tab:blue",
        "random": "tab:orange",
        "qnparego": palette[3],
    }

    for strategy in strategies:
        strategy_data = strategy_data_by_key.get(strategy)
        if strategy_data is None:
            continue
        series_bundle = series_by_strategy.get(strategy, {})
        for series_key, suffix, alpha in method_styles:
            iterations, means, sems = series_bundle.get(series_key, ([], [], []))
            if not iterations:
                continue
            run_count = len(getattr(strategy_data, f"{series_key}_runs"))
            print(
                f"[info] {strategy_data.label} ({suffix}): "
                f"using {run_count} run CSV file(s)."
            )
            color = method_colors[series_key]
            zorder = 3 if series_key == "bo" else 2.5 if series_key == "qnparego" else 2
            lower = [m - 1.96 * s for m, s in zip(means, sems)]
            upper = [m + 1.96 * s for m, s in zip(means, sems)]
            ax.fill_between(
                iterations,
                lower,
                upper,
                color=color,
                alpha=0.18 * alpha,
                linewidth=0.0,
                zorder=zorder,
            )
            ax.plot(
                iterations,
                means,
                label=f"{strategy_data.label} ({suffix})",
                color=color,
                linestyle="-",
                linewidth=LINE_WIDTH,
                alpha=alpha,
                zorder=zorder + 0.1,
            )
            test_summary = test_hv_by_strategy.get(strategy, {}).get(series_key)
            if test_summary is not None:
                ax.errorbar(
                    iterations[-1],
                    test_summary.mean,
                    yerr=1.96 * test_summary.sem,
                    color=color,
                    marker=TEST_HV_MARKERS[series_key],
                    markersize=11,
                    markerfacecolor="white",
                    markeredgewidth=2.2,
                    linestyle="none",
                    elinewidth=2.2,
                    capsize=7,
                    capthick=2.2,
                    alpha=1.0,
                    zorder=6,
                )

    ax.set_xlabel("Iteration", fontsize=LABEL_FONTSIZE)
    ax.set_ylabel("Hypervolume", fontsize=LABEL_FONTSIZE)
    # ax.set_title(title, fontsize=TITLE_FONTSIZE)
    ax.tick_params(labelsize=TICK_FONTSIZE)
    ax.legend(
        loc="lower right",
        fontsize=LEGEND_FONTSIZE,
        title="Markers: held-out test HV (95% CI)" if test_hv_methods else None,
        title_fontsize=LEGEND_FONTSIZE,
    )
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[info] Saved plot to {output_path}")


def save_all_style_legend(
    output_path: Path,
    strategies: Sequence[str],
    strategy_data_by_key: Dict[str, StrategyData],
    colors: Sequence[Tuple[float, float, float]],
    *,
    test_hv_methods: Sequence[str],
) -> None:
    legend_path = output_path.with_name(f"{output_path.stem}_legend.pdf")
    fig, ax = plt.subplots(figsize=(5, 7))
    ax.axis("off")

    method_handles = (
        Line2D(
            [0],
            [0],
            color="black",
            linestyle="-",
            linewidth=LINE_WIDTH,
            marker=TEST_HV_MARKERS["bo"] if "bo" in test_hv_methods else None,
            markerfacecolor="white",
            markeredgewidth=2.0,
            markersize=10,
            label="MOBO-Merge",
        ),
        Line2D(
            [0],
            [0],
            color="black",
            linestyle=":",
            linewidth=LINE_WIDTH,
            marker=TEST_HV_MARKERS["random"] if "random" in test_hv_methods else None,
            markerfacecolor="white",
            markeredgewidth=2.0,
            markersize=10,
            label="Random",
        ),
    )
    method_legend = ax.legend(
        handles=method_handles,
        title=(
            "Search method\n(markers: held-out test HV ±95% CI)"
            if test_hv_methods
            else "Search method"
        ),
        loc="upper center",
        ncol=1,
        fontsize=LEGEND_FONTSIZE,
        title_fontsize=LEGEND_FONTSIZE,
        frameon=True,
        framealpha=1.0,
        edgecolor="black",
    )
    ax.add_artist(method_legend)

    strategy_handles = [
        Line2D(
            [0],
            [0],
            color=colors[idx % len(colors)],
            linewidth=LINE_WIDTH,
            label=strategy_data_by_key[strategy].label,
        )
        for idx, strategy in enumerate(strategies)
        if strategy in strategy_data_by_key
    ]
    ax.legend(
        handles=strategy_handles,
        title="Merge strategy",
        loc="upper center",
        bbox_to_anchor=(0.5, 0.62),
        ncol=1,
        fontsize=LEGEND_FONTSIZE,
        title_fontsize=LEGEND_FONTSIZE,
        frameon=True,
        framealpha=1.0,
        edgecolor="black",
    )

    fig.savefig(legend_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[info] Saved legend to {legend_path}")


def plot_all_style(
    output_path: Path,
    strategies: Sequence[str],
    strategy_data_by_key: Dict[str, StrategyData],
    *,
    title: str,
    include_test_hv: bool = False,
) -> None:
    series_by_strategy = {
        strategy: gather_method_series(strategy_data_by_key[strategy])
        for strategy in strategies
        if strategy in strategy_data_by_key
    }
    test_hv_by_strategy = (
        {
            strategy: gather_test_hv_summaries(strategy_data_by_key[strategy])
            for strategy in strategies
            if strategy in strategy_data_by_key
        }
        if include_test_hv
        else {}
    )
    test_hv_methods = {
        method
        for summaries in test_hv_by_strategy.values()
        for method in summaries
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))

    method_styles = (
        ("bo", "MOBO-Merge NEHVI", "-", 0.9),
        ("random", "Random", ":", 0.6),
    )
    default_colors = sns.color_palette("tab10", n_colors=max(len(strategies), 1))
    colors = [
        to_rgb(STRATEGY_COLORS[strategy])
        if strategy in STRATEGY_COLORS
        else default_colors[idx % len(default_colors)]
        for idx, strategy in enumerate(strategies)
    ]

    for idx, strategy in enumerate(strategies):
        strategy_data = strategy_data_by_key.get(strategy)
        if strategy_data is None:
            continue
        color = colors[idx % len(colors)]
        series_bundle = series_by_strategy.get(strategy, {})
        for series_key, suffix, linestyle, alpha in method_styles:
            iterations, means, sems = series_bundle.get(series_key, ([], [], []))
            if not iterations:
                continue
            run_count = len(getattr(strategy_data, f"{series_key}_runs"))
            print(
                f"[info] {strategy_data.label} ({suffix}): "
                f"using {run_count} run CSV file(s)."
            )
            lower = [m - 1.96 * s for m, s in zip(means, sems)]
            upper = [m + 1.96 * s for m, s in zip(means, sems)]
            ax.fill_between(
                iterations,
                lower,
                upper,
                color=color,
                alpha=0.18 * alpha,
                linewidth=0.0,
            )
            ax.plot(
                iterations,
                means,
                label=f"{strategy_data.label} ({suffix})",
                color=color,
                linestyle=linestyle,
                linewidth=LINE_WIDTH,
                alpha=alpha,
            )
            test_summary = test_hv_by_strategy.get(strategy, {}).get(series_key)
            if test_summary is not None:
                ax.errorbar(
                    iterations[-1],
                    test_summary.mean,
                    yerr=1.96 * test_summary.sem,
                    color=color,
                    marker=TEST_HV_MARKERS[series_key],
                    markersize=11,
                    markerfacecolor="white",
                    markeredgewidth=2.2,
                    linestyle="none",
                    elinewidth=2.2,
                    capsize=7,
                    capthick=2.2,
                    alpha=1.0,
                    zorder=6,
                )

    ax.set_xlabel("Iteration", fontsize=LABEL_FONTSIZE)
    ax.set_ylabel("Hypervolume", fontsize=LABEL_FONTSIZE)
    # ax.set_title(title, fontsize=TITLE_FONTSIZE)
    ax.tick_params(labelsize=TICK_FONTSIZE)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"[info] Saved plot to {output_path}")
    save_all_style_legend(
        output_path,
        strategies,
        strategy_data_by_key,
        colors,
        test_hv_methods=sorted(test_hv_methods),
    )


def discover_available_strategies(results_root: Path, preferred_order: Sequence[str]) -> List[str]:
    available = {path.name for path in results_root.iterdir() if path.is_dir()} if results_root.exists() else set()
    ordered = [strategy for strategy in preferred_order if strategy in available]
    leftovers = sorted(available - set(ordered))
    ordered.extend(leftovers)
    return ordered


def parse_args(
    default_output: Path,
    default_drop_last_seed_runs: bool,
    default_full_run_length_only: bool,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=default_output,
        help="Where to save the plot as a PDF (default: %(default)s)",
    )
    parser.add_argument(
        "--strategy",
        action="append",
        help="Merge strategy to plot; repeat or use comma-separated values.",
    )
    parser.add_argument(
        "--include-last-seed-runs",
        action="store_true",
        help=(
            "Keep the highest-seed runs instead of discarding them. "
            if default_drop_last_seed_runs
            else "Keep the highest-seed runs; has no effect unless the wrapper drops them by default."
        ),
    )
    parser.add_argument(
        "--full-runs-only",
        action="store_true",
        help=(
            "Only include run CSVs whose valid objective-row count matches the "
            "largest CSV for that strategy/method."
        ),
    )
    parser.add_argument(
        "--include-incomplete-runs",
        action="store_true",
        help=(
            "Keep shorter run CSVs even though this wrapper defaults to full-run filtering."
            if default_full_run_length_only
            else "Keep shorter run CSVs; has no effect unless --full-runs-only is set."
        ),
    )
    parser.add_argument(
        "--include-test-hv",
        "--plot-test-hv",
        action="store_true",
        help=(
            "Plot held-out Pareto-test hypervolume at each method's final iteration, "
            "aggregated over available seed test CSVs with the same 95%% CI convention "
            "as the trajectory bands."
        ),
    )
    return parser.parse_args()


def parse_strategies(
    args: argparse.Namespace,
    default_strategies: Sequence[str],
    available_strategies: Sequence[str],
) -> List[str]:
    if not args.strategy:
        selected = list(default_strategies)
    else:
        selected = []
        for item in args.strategy:
            for token in item.split(","):
                token = token.strip()
                if token:
                    selected.append(token)
    if not selected:
        selected = list(default_strategies)
    unknown = [name for name in selected if name not in available_strategies]
    if unknown:
        available = ", ".join(available_strategies)
        raise SystemExit(f"[error] Unknown strategy(s): {', '.join(unknown)}. Available: {available}")
    return selected


def normalize_output_path(output_path: Path, strategies: Sequence[str]) -> Path:
    if output_path.suffix.lower() != ".pdf":
        output_path = output_path.with_suffix(".pdf")
    if len(strategies) == 1:
        output_path = output_path.with_name(f"{output_path.stem}_{strategies[0]}{output_path.suffix}")
    return output_path


def run_plot_cli(
    *,
    results_root: Path,
    default_output: Path,
    default_strategies: Sequence[str],
    preferred_strategy_order: Sequence[str],
    title: str,
    plot_mode: str,
    drop_last_seed_runs: bool,
    benchmark_group: str = "AB",
    include_qnparego: bool = False,
    min_run_length_ratio: Optional[float] = None,
    full_run_length_only: bool = False,
) -> None:
    available_strategies = discover_available_strategies(results_root, preferred_strategy_order)
    if not available_strategies:
        raise SystemExit(f"[error] No strategy folders found under {results_root}")

    args = parse_args(default_output, drop_last_seed_runs, full_run_length_only)
    keep_last_seed_runs = args.include_last_seed_runs
    selected_strategies = parse_strategies(args, default_strategies, available_strategies)
    if args.full_runs_only and args.include_incomplete_runs:
        raise SystemExit("[error] --full-runs-only and --include-incomplete-runs cannot be used together.")
    require_full_run_length = (full_run_length_only or args.full_runs_only) and not args.include_incomplete_runs
    if require_full_run_length:
        print(
            "[info] Full-run CSV filtering enabled: only CSVs matching the largest "
            "valid objective-row count per strategy/method will be plotted."
        )

    strategy_data_by_key: Dict[str, StrategyData] = {}
    for strategy in selected_strategies:
        strategy_data = build_strategy_data(
            results_root,
            strategy,
            benchmark_group=benchmark_group,
            drop_last_seed_runs=drop_last_seed_runs and not keep_last_seed_runs,
            min_run_length_ratio=min_run_length_ratio,
            require_full_run_length=require_full_run_length,
        )
        if strategy_data is None:
            print(
                f"[warn] Skipping {strategy}: "
                f"no usable BO runs found under {results_root / strategy / benchmark_group / 'bo'}"
            )
            continue
        strategy_data_by_key[strategy] = strategy_data

    plottable_strategies = [strategy for strategy in selected_strategies if strategy in strategy_data_by_key]
    if not plottable_strategies:
        raise SystemExit("[error] No plottable strategies remain after discovery and filtering.")

    output_path = normalize_output_path(args.output, plottable_strategies)
    if plot_mode == "single":
        plot_single_style(
            output_path,
            plottable_strategies,
            strategy_data_by_key,
            title=title,
            include_qnparego=include_qnparego,
            include_test_hv=args.include_test_hv,
        )
        return
    if plot_mode == "all":
        plot_all_style(
            output_path,
            plottable_strategies,
            strategy_data_by_key,
            title=title,
            include_test_hv=args.include_test_hv,
        )
        return
    raise SystemExit(f"[error] Unsupported plot mode: {plot_mode}")
