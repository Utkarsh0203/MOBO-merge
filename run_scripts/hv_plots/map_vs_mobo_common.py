#!/usr/bin/env python3
"""Shared seaborn-styled HV plotting for MOBO-Merge vs. MAP baselines.

Produces "validation hypervolume vs. iteration" curves for the three
Pareto-search strategies compared in the appendix tables:

    * MOBO (NEHVI)  -- this repo's BayOpt-Model-Merge runs
    * Plain MAP     -- MAP/run/*_plain.sh runs
    * Bayesian MAP  -- MAP/run/*_bayesian.sh runs

Definitions used here
---------------------
Hypervolume is computed on the **validation** objective values, i.e. the
``primary`` split that every searcher optimises against.  The appendix tables
instead report the held-out ``complement`` split, so the numbers here are not
expected to match those tables.

Every evaluated merge is treated as one ordinary iteration, in the order it was
evaluated, and the curve is the running hypervolume over all points seen so
far.  MAP's own bookkeeping (which scores only its final NSGA-II candidates)
is deliberately ignored: its final candidates are just more iterations here.

The x axis therefore counts **merge evaluations spent**, the quantity all three
searchers were budgeted on (~105 merges each).  One asymmetry this exposes:
MOBO and Plain MAP evaluate both objectives for every merge, whereas Bayesian
MAP's per-objective refinement phase evaluates only one objective per merge.
Those merges yield no 2-D point, so the Bayesian MAP curve holds flat across
that phase by construction.
"""

from __future__ import annotations

import csv
import json
import math
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D

try:  # Prefer the same hypervolume implementation as the rest of the repo.
    import torch
    from botorch.utils.multi_objective.hypervolume import Hypervolume
    from botorch.utils.multi_objective.pareto import is_non_dominated

    _HAVE_BOTORCH = True
except ImportError:  # pragma: no cover - exercised only on plotting-only envs
    _HAVE_BOTORCH = False

# --- Style, kept in sync with hv_ab_seaborn_common.py -----------------------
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

DEFAULT_OBJECTIVES = ("ifeval", "gsm8k")
VALIDATION_PARTITION = "primary"
HELDOUT_PARTITION = "complement"

# Method key -> (legend label, colour, linestyle, alpha)
METHOD_STYLES: Dict[str, Tuple[str, str, str, float]] = {
    "mobo": ("MOBO (NEHVI)", "#1f77b4", "-", 1.00),
    "map_plain": ("Plain MAP", "#2ca02c", "-", 0.95),
    "map_bayesian": ("Bayesian MAP", "#d62728", "-", 0.95),
}
METHOD_ORDER = ("mobo", "map_plain", "map_bayesian")


# --- Hypervolume -----------------------------------------------------------
def _hypervolume_2d(points: Sequence[Sequence[float]], ref_point: Sequence[float]) -> float:
    """Exact 2-D hypervolume, used when botorch is unavailable."""
    clipped = [p for p in points if p[0] > ref_point[0] and p[1] > ref_point[1]]
    if not clipped:
        return 0.0
    clipped.sort(key=lambda p: (-p[0], -p[1]))
    area = 0.0
    prev_y = ref_point[1]
    best_y = -math.inf
    for x, y in clipped:
        if y <= best_y:
            continue
        best_y = y
        area += (x - ref_point[0]) * (y - prev_y)
        prev_y = y
    return area


def hypervolume_from_points(points: Sequence[Sequence[float]], ref_point: Sequence[float]) -> float:
    if not points:
        return math.nan
    if len(ref_point) == 2 and not _HAVE_BOTORCH:
        return _hypervolume_2d([list(p) for p in points], ref_point)
    if not _HAVE_BOTORCH:
        raise RuntimeError("botorch is required for hypervolumes with more than 2 objectives")
    tensor = torch.tensor([list(p) for p in points], dtype=torch.double)
    pareto_front = tensor[is_non_dominated(tensor)]
    hv = Hypervolume(ref_point=torch.tensor(ref_point, dtype=torch.double))
    return float(hv.compute(pareto_front))


def hypervolume_progress(
    contributions: Sequence[Optional[Sequence[float]]],
    ref_point: Sequence[float],
) -> List[float]:
    """Running hypervolume, one value per evaluated merge.

    ``None`` marks a merge that was evaluated on only some objectives and so
    cannot contribute a point; the curve holds its previous value there.
    """
    hv_values: List[float] = []
    evaluated: List[Sequence[float]] = []
    for point in contributions:
        if point is not None:
            evaluated.append(point)
        hv_values.append(hypervolume_from_points(evaluated, ref_point) if evaluated else 0.0)
    return hv_values


# --- Run containers --------------------------------------------------------
@dataclass(frozen=True)
class SearchRun:
    """One search run: a per-merge sequence of optional objective vectors."""

    method: str
    seed: int
    label: str
    ref_point: List[float]
    contributions: List[Optional[List[float]]]
    source: Path
    notes: Dict[str, object] = field(default_factory=dict)

    @property
    def n_merges(self) -> int:
        return len(self.contributions)


def parse_seed(path: Path) -> Optional[int]:
    match = SEED_PATTERN.search(path.name)
    return int(match.group(1)) if match else None


# --- MOBO (BayOpt-Model-Merge) loading -------------------------------------
def load_mobo_points(csv_path: Path) -> List[List[float]]:
    """Validation objective values, in evaluation order, from a progress CSV."""
    points: List[List[float]] = []
    with csv_path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            return points
        objective_columns = [n for n in reader.fieldnames if n and n.startswith("obj_")]
        if not objective_columns:
            return points
        for row in reader:
            try:
                point = [float(row[column]) for column in objective_columns]
            except (TypeError, ValueError):
                continue
            if all(math.isfinite(value) for value in point):
                points.append(point)
    return points


def _read_bo_config(config_path: Path) -> Tuple[Optional[List[float]], Optional[int]]:
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, None
    bo_cfg = payload.get("bo") or {}
    ref_point = bo_cfg.get("ref_point")
    if not (isinstance(ref_point, list) and len(ref_point) >= 2):
        ref_point = None
    else:
        ref_point = [float(value) for value in ref_point]
    n_init = bo_cfg.get("n_init")
    return ref_point, n_init if isinstance(n_init, int) else None


def discover_mobo_runs(
    results_root: Path,
    strategy: str,
    *,
    pair: str = "AB",
    acquisition: str = "bo",
    ref_point: Optional[Sequence[float]] = None,
    seeds: Optional[Sequence[int]] = None,
    max_merges: Optional[int] = None,
) -> List[SearchRun]:
    run_dir = results_root / strategy / pair / acquisition
    if not run_dir.is_dir():
        raise FileNotFoundError(f"No MOBO run directory at {run_dir}")

    config_dir = run_dir / "configs"
    configs_by_seed: Dict[int, Path] = {}
    if config_dir.is_dir():
        # A seed may have several config snapshots; prefer the primary one.
        for path in sorted(config_dir.glob("*.json"), key=lambda p: ("targetrows" in p.name, p.name)):
            seed = parse_seed(path)
            if seed is not None:
                configs_by_seed.setdefault(seed, path)

    runs: List[SearchRun] = []
    for csv_path in sorted(run_dir.glob("*__progress_*.csv")):
        seed = parse_seed(csv_path)
        if seed is None or (seeds is not None and seed not in seeds):
            continue
        run_ref, _ = _read_bo_config(configs_by_seed[seed]) if seed in configs_by_seed else (None, None)
        resolved_ref = list(ref_point) if ref_point is not None else run_ref
        if resolved_ref is None:
            raise ValueError(f"No reference point for {csv_path}; pass ref_point explicitly")
        if ref_point is not None and run_ref is not None and list(ref_point) != run_ref:
            print(f"[warn] {csv_path.name}: config ref point {run_ref} != requested {list(ref_point)}")

        points = load_mobo_points(csv_path)
        if max_merges is not None:
            points = points[:max_merges]
        if not points:
            print(f"[warn] Skipping empty progress CSV: {csv_path}")
            continue
        runs.append(
            SearchRun(
                method="mobo",
                seed=seed,
                label=METHOD_STYLES["mobo"][0],
                ref_point=resolved_ref,
                contributions=[list(p) for p in points],
                source=csv_path,
            )
        )
    if not runs:
        raise FileNotFoundError(f"No MOBO progress CSVs found in {run_dir}")
    return runs


# --- MAP loading -----------------------------------------------------------
def _iter_jsonl_records(path: Path):
    """Yield JSON records, tolerating the NUL-padded lines some runs contain."""
    with path.open("rb") as handle:
        for raw in handle:
            line = raw.replace(b"\x00", b"").strip()
            if not line.startswith(b"{"):
                continue
            try:
                yield json.loads(line.decode("utf-8", errors="replace"))
            except json.JSONDecodeError:
                continue


def load_map_run(
    run_dir: Path,
    method: str,
    *,
    objectives: Sequence[str] = DEFAULT_OBJECTIVES,
    partition: str = VALIDATION_PARTITION,
    ref_point: Optional[Sequence[float]] = None,
    seed: int = 42,
    max_merges: Optional[int] = None,
) -> SearchRun:
    """Build a per-merge contribution sequence from a MAP evaluations.jsonl.

    Every candidate merge counts as one iteration, in evaluation order; the
    search phase it belonged to is recorded only for the log line.
    """
    evaluations_path = run_dir / "evaluations.jsonl"
    if not evaluations_path.is_file():
        raise FileNotFoundError(f"Missing MAP evaluations at {evaluations_path}")

    resolved_ref = list(ref_point) if ref_point is not None else None
    summary_path = run_dir / "summary.json"
    if resolved_ref is None and summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            resolved_ref = (summary.get("hypervolume") or {}).get("reference_point")
        except (OSError, json.JSONDecodeError):
            resolved_ref = None
    if not resolved_ref:
        raise ValueError(f"No reference point for {run_dir}; pass ref_point explicitly")
    resolved_ref = [float(value) for value in resolved_ref]

    # One candidate_evaluation_id == one merged checkpoint == one iteration.
    candidates: Dict[str, Dict[str, object]] = {}
    for record in _iter_jsonl_records(evaluations_path):
        candidate_id = record.get("candidate_evaluation_id")
        if not candidate_id:
            continue
        entry = candidates.setdefault(
            candidate_id,
            {"values": {}, "timestamp": record.get("timestamp_utc", ""), "phase": record.get("phase", "")},
        )
        timestamp = record.get("timestamp_utc", "")
        if timestamp and (not entry["timestamp"] or timestamp < entry["timestamp"]):
            entry["timestamp"] = timestamp
            entry["phase"] = record.get("phase", entry["phase"])
        if record.get("partition") == partition:
            entry["values"][record.get("objective")] = record.get("value")

    ordered = sorted(candidates.values(), key=lambda e: (e["timestamp"], e["phase"]))

    contributions: List[Optional[List[float]]] = []
    phase_counts: Dict[str, int] = {}
    for entry in ordered:
        phase = str(entry["phase"])
        bucket = "bayesian-update" if "-update-" in phase else phase
        phase_counts[bucket] = phase_counts.get(bucket, 0) + 1
        values = entry["values"]
        if all(name in values and isinstance(values[name], (int, float)) for name in objectives):
            contributions.append([float(values[name]) for name in objectives])
        else:
            contributions.append(None)

    if max_merges is not None:
        contributions = contributions[:max_merges]

    complete = sum(1 for c in contributions if c is not None)
    return SearchRun(
        method=method,
        seed=seed,
        label=METHOD_STYLES[method][0],
        ref_point=resolved_ref,
        contributions=contributions,
        source=evaluations_path,
        notes={"phase_counts": phase_counts, "complete_points": complete},
    )


# --- Aggregation -----------------------------------------------------------
def aggregate_runs(runs: Sequence[SearchRun]) -> Tuple[List[int], List[float], List[float]]:
    """Mean and standard error of the running HV across seeds, per iteration."""
    series = [hypervolume_progress(run.contributions, run.ref_point) for run in runs]
    series = [s for s in series if s]
    if not series:
        return [], [], []
    length = min(len(s) for s in series)
    iterations = list(range(1, length + 1))
    means: List[float] = []
    sems: List[float] = []
    for index in range(length):
        samples = [s[index] for s in series]
        means.append(statistics.fmean(samples))
        sems.append(statistics.pstdev(samples) / math.sqrt(len(samples)) if len(samples) > 1 else 0.0)
    return iterations, means, sems


# --- Plotting --------------------------------------------------------------
def _legend_handles(methods: Sequence[str]) -> List[Line2D]:
    handles = []
    for method in methods:
        label, color, linestyle, alpha = METHOD_STYLES[method]
        handles.append(
            Line2D([0], [0], color=color, linestyle=linestyle, linewidth=LINE_WIDTH, alpha=alpha, label=label)
        )
    return handles


def save_legend(output_path: Path, methods: Sequence[str]) -> None:
    legend_path = output_path.with_name(f"{output_path.stem}_legend.pdf")
    fig, ax = plt.subplots(figsize=(5.5, 3.0))
    ax.axis("off")
    ax.legend(
        handles=_legend_handles(methods),
        title="Pareto-search strategy",
        loc="center",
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


def plot_map_vs_mobo(
    output_path: Path,
    runs_by_method: Dict[str, List[SearchRun]],
    *,
    title: str = "",
    inline_legend: bool = False,
    write_png: bool = True,
    start_iteration: int = 1,
    ylim: Optional[Tuple[float, float]] = None,
) -> None:
    methods = [m for m in METHOD_ORDER if runs_by_method.get(m)]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))

    for method in methods:
        runs = runs_by_method[method]
        label, color, linestyle, alpha = METHOD_STYLES[method]
        iterations, means, sems = aggregate_runs(runs)
        if not iterations:
            print(f"[warn] No usable series for {label}")
            continue
        seeds = ", ".join(str(run.seed) for run in runs)
        print(
            f"[info] {label}: {len(runs)} run(s) (seed(s) {seeds}), "
            f"{len(iterations)} iterations, final validation HV={means[-1]:.6f}"
        )
        for run in runs:
            if run.notes.get("phase_counts"):
                print(f"       phases {run.notes['phase_counts']}, complete points {run.notes['complete_points']}")
        if start_iteration > 1:
            keep = [i for i, it in enumerate(iterations) if it >= start_iteration]
            if not keep:
                print(f"[warn] --start-iteration {start_iteration} drops the whole {label} curve")
                continue
            iterations = [iterations[i] for i in keep]
            means = [means[i] for i in keep]
            sems = [sems[i] for i in keep]
        if any(s > 0 for s in sems):
            lower = [m - 1.96 * s for m, s in zip(means, sems)]
            upper = [m + 1.96 * s for m, s in zip(means, sems)]
            ax.fill_between(iterations, lower, upper, color=color, alpha=0.18 * alpha, linewidth=0.0)
        ax.plot(
            iterations,
            means,
            label=label,
            color=color,
            linestyle=linestyle,
            linewidth=LINE_WIDTH,
            alpha=alpha,
        )

    ax.set_xlabel("Iteration", fontsize=LABEL_FONTSIZE)
    ax.set_ylabel("Hypervolume", fontsize=LABEL_FONTSIZE)
    if title:
        ax.set_title(title, fontsize=TITLE_FONTSIZE)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.tick_params(labelsize=TICK_FONTSIZE)
    if inline_legend:
        ax.legend(
            handles=_legend_handles(methods),
            loc="lower right",
            fontsize=LEGEND_FONTSIZE,
            frameon=True,
            framealpha=1.0,
            edgecolor="black",
        )
    fig.tight_layout()
    fig.savefig(output_path)
    if write_png:
        png_path = output_path.with_suffix(".png")
        fig.savefig(png_path, dpi=150)
        print(f"[info] Saved plot to {png_path}")
    plt.close(fig)
    print(f"[info] Saved plot to {output_path}")

    if not inline_legend:
        save_legend(output_path, methods)


# --- CLI -------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MAP_ROOT = REPO_ROOT / "map_comparison"


def parse_args(*, default_output: Path, description: str) -> "argparse.Namespace":
    import argparse

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output", type=Path, default=default_output, help="Output PDF path.")
    parser.add_argument(
        "--map-root",
        type=Path,
        default=DEFAULT_MAP_ROOT,
        help="Folder holding results/map_llm (default: map_comparison).",
    )
    parser.add_argument("--map-seed", type=int, default=42, help="MAP run seed (default: 42).")
    parser.add_argument(
        "--mobo-seeds",
        type=str,
        default=None,
        help="Comma-separated MOBO seeds to include (default: every seed found).",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=None,
        help="Truncate every curve to this many merge evaluations.",
    )
    parser.add_argument(
        "--start-iteration",
        type=int,
        default=1,
        help="Drop iterations before this index, to zoom past the noisy initial design.",
    )
    parser.add_argument(
        "--ylim",
        type=str,
        default=None,
        help="Y-axis limits as LOW,HIGH (e.g. 0.05,0.11).",
    )
    parser.add_argument("--title", type=str, default=None, help="Override the plot title.")
    parser.add_argument(
        "--inline-legend",
        action="store_true",
        help="Draw the legend inside the axes instead of writing a separate legend PDF.",
    )
    parser.add_argument("--no-png", action="store_true", help="Skip the companion PNG.")
    return parser.parse_args()


def run_plot_cli(
    *,
    mobo_results_root: Path,
    mobo_strategy: str,
    map_experiment: str,
    default_output: Path,
    ref_point: Sequence[float],
    title: str = "",
    mobo_pair: str = "AB",
) -> None:
    """Build the three-curve validation-HV plot for one model x merge strategy."""
    args = parse_args(default_output=default_output, description=title or __doc__)

    seeds = None
    if args.mobo_seeds:
        seeds = [int(value) for value in args.mobo_seeds.split(",") if value.strip()]

    runs_by_method: Dict[str, List[SearchRun]] = {
        "mobo": discover_mobo_runs(
            mobo_results_root,
            mobo_strategy,
            pair=mobo_pair,
            ref_point=ref_point,
            seeds=seeds,
            max_merges=args.max_iterations,
        )
    }

    map_seed_dir = args.map_root / "results" / "map_llm" / map_experiment / f"seed-{args.map_seed}"
    for method, subdir in (("map_plain", "plain"), ("map_bayesian", "bayesian")):
        run_dir = map_seed_dir / subdir
        if not run_dir.is_dir():
            print(f"[warn] Missing MAP run directory, skipping: {run_dir}")
            continue
        runs_by_method[method] = [
            load_map_run(
                run_dir,
                method,
                ref_point=ref_point,
                seed=args.map_seed,
                max_merges=args.max_iterations,
            )
        ]

    parsed_ylim = None
    if args.ylim:
        low, high = (float(value) for value in args.ylim.split(","))
        parsed_ylim = (low, high)

    plot_map_vs_mobo(
        args.output,
        runs_by_method,
        title=args.title if args.title is not None else title,
        inline_legend=args.inline_legend,
        write_png=not args.no_png,
        start_iteration=args.start_iteration,
        ylim=parsed_ylim,
    )
