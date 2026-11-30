#!/usr/bin/env python3
"""Render Figures 6/7 from audited validation-HV trajectories.

Example:
    python map_comparison/analysis/plot_figures.py

Input: hv_curves.csv beside this script, with columns experiment, model, method,
seed, merge_evaluations, validation_hv, and scope. HV values are used as supplied;
this script does not recompute HV or apply a cumulative maximum. In particular,
an HV decrease in an eligible-window trajectory must remain visible.

Bands are sample standard deviations (ddof=1), not standard errors or confidence
intervals. No seed is extended beyond its observed final evaluation: aggregate
curves use the common observed range of all three seeds for each method.

By default, figures use all fully measured validation candidates, as requested.
The final-25 MAP restriction applies to the reported tables, not these figures.
The horizontal axis counts candidate evaluation processes (including reused
initial designs and single-objective updates); a point contributes to HV only
when both objective values have been measured for that candidate.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "map-rebuttal-mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np


REPORT_DIR = Path(__file__).resolve().parent
SEEDS = (42, 43, 44)
EXPERIMENTS = {
    "task_arithmetic": "figure6_task_arithmetic",
    "linear": "figure7_linear",
}
MODELS = {"qwen3_4b": "Qwen3-4B", "llama3_8b": "Llama3.1-8B"}
METHODS = {
    "mobo": ("MOBO (NEHVI)", "#1f77b4"),
    "plain": ("Plain MAP", "#2ca02c"),
    "bayesian": ("Bayesian MAP", "#d62728"),
}
LINE_WIDTH = 1.0
REQUIRED_COLUMNS = {
    "experiment", "model", "method", "seed", "merge_evaluations",
    "validation_hv", "scope",
}


def read_curves(path: Path, map_scope: str) -> dict:
    """Read selected trajectories, rejecting ambiguous or invalid observations."""
    curves = {}
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing CSV columns: {sorted(missing)}")
        for row_number, row in enumerate(reader, start=2):
            seed = int(row["seed"])
            if seed not in SEEDS:
                continue
            experiment, model, method = (row[key] for key in ("experiment", "model", "method"))
            if experiment not in EXPERIMENTS or model not in MODELS or method not in METHODS:
                raise ValueError(f"Unknown experiment/model/method at CSV row {row_number}: {row}")
            required_scope = "all_candidates" if method == "mobo" else map_scope
            if row["scope"] != required_scope:
                continue
            raw_evaluation = float(row["merge_evaluations"])
            if not np.isfinite(raw_evaluation) or raw_evaluation < 0 or not raw_evaluation.is_integer():
                raise ValueError(f"Invalid evaluation count at CSV row {row_number}")
            evaluation = int(raw_evaluation)
            hv = float(row["validation_hv"])
            if not np.isfinite(hv) or hv < 0:
                raise ValueError(f"Invalid validation HV at CSV row {row_number}")
            key = (experiment, model, method, seed)
            observations = curves.setdefault(key, {})
            if evaluation in observations:
                raise ValueError(f"Duplicate evaluation {evaluation} for {key}")
            observations[evaluation] = hv
    for experiment in EXPERIMENTS:
        for model in MODELS:
            for method in METHODS:
                for seed in SEEDS:
                    key = (experiment, model, method, seed)
                    if key not in curves:
                        raise ValueError(f"Missing selected trajectory: {key}")
    return curves


def aggregate(curves: dict) -> tuple[dict, list[dict]]:
    """Forward-fill steps only within each seed's observed evaluation range."""
    aggregates, audit = {}, []
    for experiment in EXPERIMENTS:
        for model in MODELS:
            for method in METHODS:
                key = (experiment, model, method)
                runs = [curves[(*key, seed)] for seed in SEEDS]
                first = max(min(run) for run in runs)
                last = min(max(run) for run in runs)
                if first > last:
                    raise ValueError(f"Seeds have no common observed evaluation range: {key}")
                grid = np.array(sorted({x for run in runs for x in run if first <= x <= last}), dtype=int)
                aligned = []
                for run in runs:
                    x = np.array(sorted(run), dtype=int)
                    y = np.array([run[int(value)] for value in x], dtype=float)
                    indices = np.searchsorted(x, grid, side="right") - 1
                    if np.any(indices < 0) or np.any(grid > x[-1]):
                        raise AssertionError("Attempted extrapolation outside a seed's observed range")
                    aligned.append(y[indices])
                values = np.vstack(aligned)
                aggregates[key] = {
                    "x": grid,
                    "mean": values.mean(axis=0),
                    "sd": values.std(axis=0, ddof=1),
                }
                starts = {str(seed): min(run) for seed, run in zip(SEEDS, runs)}
                ends = {str(seed): max(run) for seed, run in zip(SEEDS, runs)}
                unequal = len(set(ends.values())) > 1
                audit.append({
                    "experiment": experiment,
                    "model": model,
                    "method": method,
                    "seed_first_evaluation": starts,
                    "seed_last_evaluation": ends,
                    "seed_observation_count": {str(seed): len(run) for seed, run in zip(SEEDS, runs)},
                    "plotted_first_evaluation": first,
                    "plotted_last_evaluation": last,
                    "unequal_final_evaluations": unequal,
                    "alignment": (
                        "Forward-filled within each seed's observed range; aggregate truncated "
                        "to the common range. No final plateau added to shorter runs."
                    ),
                })
                if unequal:
                    print(f"NOTE: {key}: final evaluations {ends}; aggregate stops at {last}.")
    return aggregates, audit


def set_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 10,
        "legend.title_fontsize": 10,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#cccccc",
        "grid.color": "#cccccc",
        "grid.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
    })


def legend_handles() -> list[Line2D]:
    return [Line2D([0], [0], color=color, lw=LINE_WIDTH, label=label)
            for label, color in METHODS.values()]


def draw_legend(container, **kwargs):
    legend = container.legend(
        handles=legend_handles(), frameon=True, title="Pareto-search strategy",
        edgecolor="#333333", facecolor="white", framealpha=1.0,
        borderpad=0.4, labelspacing=0.4, handlelength=2.0, **kwargs,
    )
    legend.get_frame().set_linewidth(0.6)
    return legend


def draw_panel(ax, aggregates: dict, experiment: str, model: str) -> None:
    for method, (label, color) in METHODS.items():
        curve = aggregates[(experiment, model, method)]
        x, mean, sd = (curve[name] for name in ("x", "mean", "sd"))
        ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.12,
                        step="post", linewidth=0, zorder=2)
        ax.step(x, mean, where="post", color=color, linewidth=LINE_WIDTH,
                label=label, zorder=3)
    ax.set_xlabel("Candidate evaluations")
    # Both figures use the minimal labels requested in the PDF review.
    ax.set_ylabel("Hypervolume")
    ax.set_title("", pad=9)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.margins(x=0.025, y=0.055)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True, min_n_ticks=3))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    formatter = ScalarFormatter(useOffset=False)
    formatter.set_scientific(False)
    ax.yaxis.set_major_formatter(formatter)
    ax.grid(True, zorder=0)
    ax.tick_params(length=0)


def save_figure(fig, stem: Path, formats: tuple[str, ...]) -> list[str]:
    paths = []
    for extension in formats:
        path = stem.with_suffix(f".{extension}")
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.04)
        paths.append(path.name)
    plt.close(fig)
    return paths


def write_captions(map_scope: str) -> None:
    """Write publication-ready figure snippets beside the generated plots."""
    scope_text = (
        "All fully measured validation candidates are eligible for the curves; "
        "the final-25 MAP restriction applies only to Tables~2--3."
        if map_scope == "all_candidates" else
        "Only candidates in MAP's final-25 proposal phase contribute to its "
        "curves; all measured MOBO candidates are eligible."
    )
    details = (
        "Lines show the mean and shaded bands show $\\pm 1$ sample standard "
        "deviation across seeds 42--44. " + scope_text + " "
        "The horizontal axis counts candidate evaluation processes, including "
        "reused initial designs and single-objective updates. Only candidates "
        "with both validation objectives measured contribute to hypervolume. "
        "Each method is displayed over the range observed for all three seeds. "
        "Reference points in (IFEval, GSM8K) score fractions are $(0.32,0.64)$ "
        "for Qwen and $(0.31,0.48)$ for Llama."
    )
    for number, experiment, title, formulation in (
        (6, "task_arithmetic", "Validation hypervolume under MAP's task-arithmetic formulation.",
         "Running dominated validation hypervolume for MOBO, plain MAP, and Bayesian MAP "
         "on instruction following and mathematical reasoning."),
        (7, "linear", "Validation hypervolume with the sum-to-one constraint.",
         "Running dominated validation hypervolume for MOBO, plain MAP, and Bayesian MAP "
         "with $c_A+c_B=1$ on instruction following and mathematical reasoning."),
    ):
        stem = EXPERIMENTS[experiment]
        snippet = (
            "\\begin{figure}[t]\n"
            "  \\centering\n"
            f"  \\includegraphics[width=0.37\\linewidth]{{map_comparison/analysis/{stem}_qwen3_4b.pdf}}\\hfill\n"
            f"  \\includegraphics[width=0.37\\linewidth]{{map_comparison/analysis/{stem}_llama3_8b.pdf}}\\hfill\n"
            "  \\includegraphics[width=0.22\\linewidth]{map_comparison/analysis/pareto_search_legend.pdf}\n"
            f"  \\caption{{\\textbf{{{title}}} {formulation} {details}}}\n"
            f"  \\label{{fig:ab-{experiment.replace('_', '-')}}}\n"
            "\\end{figure}\n"
        )
        (REPORT_DIR / f"figure{number}.tex").write_text(snippet)


def write_outputs(aggregates: dict, audit: list[dict], args) -> None:
    set_style()
    outputs = []
    for experiment, stem in EXPERIMENTS.items():
        # Assembled preview follows the paper: two plots and a boxed legend
        # at the right. The individual exports below are the LaTeX inputs.
        fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.05),
                                 gridspec_kw={"width_ratios": [1, 1, 0.62]})
        for ax, model in zip(axes[:2], MODELS):
            draw_panel(ax, aggregates, experiment, model)
        axes[2].set_axis_off()
        draw_legend(axes[2], loc="lower left", borderaxespad=0)
        fig.subplots_adjust(left=0.065, right=0.995, bottom=0.19, top=0.975, wspace=0.35)
        outputs.extend(save_figure(fig, REPORT_DIR / stem, ("pdf", "png", "svg")))
        for model in MODELS:
            panel, ax = plt.subplots(figsize=(3.7, 3.35), layout="constrained")
            draw_panel(ax, aggregates, experiment, model)
            outputs.extend(save_figure(panel, REPORT_DIR / f"{stem}_{model}", ("pdf", "png", "svg")))
    legend = plt.figure(figsize=(2.2, 1.15))
    draw_legend(legend, loc="center")
    outputs.extend(save_figure(legend, REPORT_DIR / "pareto_search_legend", ("pdf", "png", "svg")))

    with (REPORT_DIR / "plot_aggregates.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["experiment", "model", "method", "scope", "merge_evaluations",
                         "n_seeds", "validation_hv_mean", "validation_hv_sample_sd"])
        for key, curve in aggregates.items():
            scope = "all_candidates" if key[2] == "mobo" else args.map_curve_scope
            for x, mean, sd in zip(curve["x"], curve["mean"], curve["sd"]):
                writer.writerow([*key, scope, int(x), len(SEEDS), f"{mean:.12g}", f"{sd:.12g}"])

    metadata = {
        "input": str(args.input.resolve()),
        "map_curve_scope": args.map_curve_scope,
        "mobo_curve_scope": "all_candidates",
        "seeds": list(SEEDS),
        "quantity": "Validation hypervolume as supplied in hv_curves.csv",
        "mean": "Arithmetic mean of three seeds at each aligned evaluation count",
        "band": "Mean plus/minus sample standard deviation (ddof=1); not SEM or a confidence interval",
        "rendering": "Post-step trajectories and bands; no cumulative-maximum transformation",
        "horizontal_axis": (
            "Candidate evaluation processes, including reused initial designs and "
            "single-objective updates. This is not a count of unique model merges."
        ),
        "eligibility": "Only complete measured validation vectors contribute to hypervolume",
        "extrapolation": "None. Every aggregate point has all three observed seed trajectories.",
        "figure6_experiment": "task_arithmetic",
        "figure6_labels": {
            "panel_titles": False,
            "vertical_axis": "Hypervolume",
            "standard_deviation_footer": False,
        },
        "figure7_experiment": "linear (sum-to-one constraint)",
        "figure7_labels": {
            "panel_titles": False,
            "vertical_axis": "Hypervolume",
            "standard_deviation_footer": False,
        },
        "layout": "Separate Qwen and Llama plots plus a standalone boxed vertical legend; assembled previews place the legend at the right",
        "style": "Paper-style sans-serif labels, light grey grid and frame, thin tab-blue/green/red curves",
        "trajectories": audit,
        "figure_files": outputs,
    }
    (REPORT_DIR / "plot_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    write_captions(args.map_curve_scope)
    print(f"Wrote {len(outputs)} figure files plus plot_aggregates.csv and plot_metadata.json to {REPORT_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=REPORT_DIR / "hv_curves.csv")
    parser.add_argument("--map-curve-scope", choices=("final25", "all_candidates"), default="all_candidates",
                        help="MAP trajectories to display; MOBO always uses all_candidates (default: all_candidates)")
    args = parser.parse_args()
    curves = read_curves(args.input, args.map_curve_scope)
    aggregates, audit = aggregate(curves)
    write_outputs(aggregates, audit, args)


if __name__ == "__main__":
    main()
