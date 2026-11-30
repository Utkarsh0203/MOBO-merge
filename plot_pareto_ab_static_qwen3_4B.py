#!/usr/bin/env python3
"""Plot Qwen3 4B A+B Pareto fronts across merge methods on a single chart."""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox


@dataclass(frozen=True)
class AnnotationPoint:
    x: float
    y: float
    label: str


ANNOTATED_POINTS = [
    AnnotationPoint(0.3125, 0.6742424242424242, "Math (B)"),
    AnnotationPoint(0.65234375, 0.6363636363636364, "Instruct (A)"),
]

PAIR_ALIASES: dict[str, str] = {}

STYLE_ORDER = [
    ("linear", "Linear", "o", "#1f77b4"),
    ("slerp", "SLERP", "o", "#ff7f0e"),
    ("ties", "TIES", "o", "#2ca02c"),
    ("block_linear_2x", "Block Linear 2x", "o", "#8c564b"),
    ("block_linear_4x", "Block Linear 4x", "o", "#d62728"),
    ("block_linear_6x", "Block Linear 6x", "o", "#9467bd"),
]

FONT_SIZES = {
    "title": 18,
    "axis_label": 16,
    "ticks": 14,
    "legend": 9,
    "annotation": 14,
}

DEFAULT_PLOT_EXTENSION = ".pdf"
SEED_PATTERN = re.compile(r"_s(\d+)")
INITIAL_POINT_COLOR = "#000000"
REFERENCE_POINT = (0.32, 0.64)
REFERENCE_POINT_COLOR = "#444444"
BO_LABEL_SUFFIX = " (MOBO-Merge)"

# Default axis limits for this model's plots. None -> matplotlib autoscale.
DEFAULT_XLIM: Tuple[float, float] | None = (0.29, 0.77)
DEFAULT_YLIM: Tuple[float, float] | None = (0.50, 0.94)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pairs",
        nargs="+",
        default=["AB"],
        help="Pairs to plot (default: AB).",
    )
    parser.add_argument("--linear-csv", type=Path, default=None)
    parser.add_argument("--slerp-csv", type=Path, default=None)
    parser.add_argument("--ties-csv", type=Path, default=None)
    parser.add_argument("--block-linear-2x-csv", type=Path, default=None)
    parser.add_argument("--block-linear-4x-csv", type=Path, default=None)
    parser.add_argument("--block-linear-6x-csv", type=Path, default=None)
    parser.add_argument("--linear-random-csv", type=Path, default=None)
    parser.add_argument("--slerp-random-csv", type=Path, default=None)
    parser.add_argument("--ties-random-csv", type=Path, default=None)
    parser.add_argument("--block-linear-2x-random-csv", type=Path, default=None)
    parser.add_argument("--block-linear-4x-random-csv", type=Path, default=None)
    parser.add_argument("--block-linear-6x-random-csv", type=Path, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("plots/qwen3_4B_all/pareto_ab_static.pdf"),
        help="Output PDF path (single pair) or output directory (multi-pair).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("plots/qwen3_4B_all"),
        help="Output directory for multi-pair plots (default: plots/qwen3_4B_all).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed to plot from discovered qwen CSVs, e.g. --seed 49. Defaults to the first discovered seed.",
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=[name for name, _, _, _ in STYLE_ORDER],
        default=None,
        help="Merge strategies to include. Defaults to every discovered strategy.",
    )
    parser.add_argument(
        "--separate-legend",
        action="store_true",
        help="Remove the in-plot legend and save it as <output_stem>_legend.pdf.",
    )
    parser.add_argument(
        "--ref-point",
        type=float,
        nargs=2,
        default=None,
        metavar=("X", "Y"),
        help="Hypervolume reference point. Defaults to the value from the AB configs.",
    )
    parser.add_argument(
        "--use-qnparego",
        action="store_true",
        help="Plot qNParEGO CSVs from the qnparego folders instead of NEHVI/bo CSVs.",
    )
    parser.add_argument(
        "--xlim",
        type=float,
        nargs=2,
        default=None,
        metavar=("MIN", "MAX"),
        help="X-axis limits. Defaults to DEFAULT_XLIM (autoscale when unset).",
    )
    parser.add_argument(
        "--ylim",
        type=float,
        nargs=2,
        default=None,
        metavar=("MIN", "MAX"),
        help="Y-axis limits. Defaults to DEFAULT_YLIM (autoscale when unset).",
    )
    return parser.parse_args()


def normalize_pair(pair: str) -> str:
    cleaned = pair.strip().upper()
    return PAIR_ALIASES.get(cleaned, cleaned)


def parse_pairs(raw_pairs: Sequence[str]) -> List[str]:
    pairs: List[str] = []
    for entry in raw_pairs:
        for part in entry.replace(",", " ").split():
            if part:
                pairs.append(normalize_pair(part))
    return pairs


def extract_seed(path: Path) -> int | None:
    match = SEED_PATTERN.search(path.stem)
    if match is None:
        return None
    return int(match.group(1))


def pick_first_csv(patterns: Sequence[str], *, required: bool = True, seed: int | None = None) -> Path | None:
    matches: List[Path] = []
    for pattern in patterns:
        matches.extend(sorted(Path().glob(pattern)))
    matches = [path for path in matches if path.is_file()]
    if seed is not None:
        matches = [path for path in matches if extract_seed(path) == seed]
    if not matches:
        if required:
            raise FileNotFoundError(f"No CSV files found for patterns: {patterns}")
        return None
    def sort_key(path: Path) -> Tuple[int, int, str]:
        is_init = 1 if "init" in path.stem else 0
        seed = extract_seed(path)
        seed_key = seed if seed is not None else 0
        return (is_init, seed_key, path.as_posix())
    matches.sort(key=sort_key)
    return matches[0]


def select_objective_columns(fieldnames: Sequence[str]) -> Tuple[str, str]:
    obj_columns = [name for name in fieldnames if name.startswith("obj_") and not name.endswith("_test")]
    preferred_pairs = (
        ("obj_ifeval", "obj_gsm8k"),
        ("obj_ifeval", "obj_humaneval"),
        ("obj_gsm8k", "obj_humaneval"),
    )
    for first, second in preferred_pairs:
        if first in obj_columns and second in obj_columns:
            return first, second
    if len(obj_columns) >= 2:
        return obj_columns[0], obj_columns[1]
    raise ValueError(f"Need at least two obj_ columns, found: {obj_columns}")


def load_objectives(csv_path: Path) -> Tuple[Tuple[str, str], List[Tuple[float, float]]]:
    with csv_path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV is missing headers: {csv_path}")
        obj_a, obj_b = select_objective_columns(reader.fieldnames)

        points: List[Tuple[float, float]] = []
        for row in reader:
            try:
                x = float(row[obj_a])
                y = float(row[obj_b])
            except (TypeError, ValueError, KeyError):
                continue
            points.append((x, y))
    if not points:
        raise ValueError(f"No objective data found in {csv_path}")
    return (obj_a, obj_b), points


def dominates(candidate: Tuple[float, float], other: Tuple[float, float]) -> bool:
    return candidate[0] >= other[0] and candidate[1] >= other[1] and candidate != other


def pareto_front(points: Iterable[Tuple[float, float]]) -> List[Tuple[float, float]]:
    points_list = list(points)
    front: List[Tuple[float, float]] = []
    for idx, point in enumerate(points_list):
        if any(dominates(other, point) for j, other in enumerate(points_list) if j != idx):
            continue
        front.append(point)
    return sorted(front, key=lambda item: item[0])


def plot_hv_boundary(
    front: Sequence[Tuple[float, float]],
    ref_point: Tuple[float, float],
    *,
    marker: str,
    linewidth: float,
    label: str,
    color: str | Tuple[float, float, float],
    linestyle: str = "-",
    alpha: float = 1.0,
) -> None:
    del ref_point
    if not front:
        return

    xs, ys = zip(*front)
    plt.step(
        xs,
        ys,
        where="pre",
        marker=marker,
        linewidth=linewidth,
        linestyle=linestyle,
        label=label,
        color=color,
        alpha=alpha,
        zorder=4,
    )


def plot_reference_point(ref_point: Tuple[float, float]) -> None:
    plt.scatter(
        [ref_point[0]],
        [ref_point[1]],
        marker="x",
        color=REFERENCE_POINT_COLOR,
        s=80,
        linewidths=2.0,
        label="Reference point",
        zorder=6,
    )


def hex_to_rgb(color: str) -> Tuple[float, float, float]:
    value = color.lstrip("#")
    return tuple(int(value[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


def lighten_color(color: str, factor: float = 0.5) -> Tuple[float, float, float]:
    red, green, blue = hex_to_rgb(color)
    return (
        red + (1.0 - red) * factor,
        green + (1.0 - green) * factor,
        blue + (1.0 - blue) * factor,
    )


def axis_label(column_name: str) -> str:
    labels = {
        "obj_ifeval": "IFEval (inst_level_strict_acc)",
        "obj_gsm8k": "GSM8K (exact_match)",
    }
    return labels.get(column_name, column_name)


def save_separate_legend(
    output_path: Path,
    plotted_styles: Sequence[Tuple[str, str, str, str]],
    *,
    has_random: bool,
) -> None:
    legend_path = output_path.with_name(f"{output_path.stem}_legend.pdf")
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.axis("off")

    method_handles = [
        Line2D(
            [0],
            [0],
            color="black",
            linestyle="-",
            linewidth=1.8,
            label=BO_LABEL_SUFFIX.strip(" ()"),
        )
    ]
    if has_random:
        method_handles.append(
            Line2D(
                [0],
                [0],
                color="black",
                linestyle="--",
                linewidth=1.2,
                label="Random",
            )
        )
    method_legend = ax.legend(
        handles=method_handles,
        title="Search method",
        loc="upper center",
        ncol=1,
        fontsize=FONT_SIZES["legend"],
        title_fontsize=FONT_SIZES["legend"],
        frameon=True,
        framealpha=1.0,
        edgecolor="black",
    )
    ax.add_artist(method_legend)

    strategy_handles = [
        Line2D(
            [0],
            [0],
            color=color,
            linestyle="-",
            linewidth=1.8,
            label=display_name,
        )
        for _, display_name, _, color in plotted_styles
    ]
    strategy_legend = ax.legend(
        handles=strategy_handles,
        title="Merge strategy",
        loc="upper center",
        bbox_to_anchor=(0.5, 0.70),
        ncol=1,
        fontsize=FONT_SIZES["legend"],
        title_fontsize=FONT_SIZES["legend"],
        frameon=True,
        framealpha=1.0,
        edgecolor="black",
    )
    ax.add_artist(strategy_legend)

    point_handles = [
        Line2D(
            [0],
            [0],
            color=REFERENCE_POINT_COLOR,
            marker="x",
            markersize=9,
            markeredgewidth=2.0,
            linestyle="none",
            label="Reference point",
        ),
        Line2D(
            [0],
            [0],
            color=INITIAL_POINT_COLOR,
            marker="s",
            markersize=6,
            linestyle="none",
            label="Initial points",
        ),
    ]
    point_legend = ax.legend(
        handles=point_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.34),
        ncol=1,
        fontsize=FONT_SIZES["legend"],
        title_fontsize=FONT_SIZES["legend"],
        frameon=True,
        framealpha=1.0,
        edgecolor="black",
    )

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legend_bbox = Bbox.union(
        [
            method_legend.get_window_extent(renderer),
            strategy_legend.get_window_extent(renderer),
            point_legend.get_window_extent(renderer),
        ]
    )
    legend_bbox = legend_bbox.transformed(fig.dpi_scale_trans.inverted()).padded(0.08)
    fig.savefig(legend_path, dpi=200, bbox_inches=legend_bbox)
    plt.close(fig)
    print(f"[info] Saved legend -> {legend_path}")


def build_patterns(pair: str) -> Tuple[dict[str, List[str]], dict[str, List[str]]]:
    pair = normalize_pair(pair)
    results_root = Path("results/qwen3_4B_all")
    bo_patterns: dict[str, List[str]] = {}
    random_patterns: dict[str, List[str]] = {}

    for strategy in ("linear", "slerp", "ties"):
        strategy_dir = results_root / strategy / pair
        bo_patterns[strategy] = [
            str(strategy_dir / "bo" / f"moo_pareto_{strategy}-{pair}-bo*__progress_*.csv")
        ]
        random_patterns[strategy] = [
            str(strategy_dir / "random" / f"random_{strategy}-{pair}_*.csv")
        ]

    for block_size in ("2x", "4x", "6x"):
        strategy = f"block_linear_{block_size}"
        strategy_dir = results_root / strategy / pair
        pretty = f"block-linear-{block_size}"
        bo_patterns[strategy] = [
            str(strategy_dir / "bo" / f"moo_pareto_{pretty}-{pair}-bo*__progress_*.csv")
        ]
        random_patterns[strategy] = [
            str(strategy_dir / "random" / f"random_{pretty}-{pair}_*.csv")
        ]

    return bo_patterns, random_patterns


def resolve_csvs(args: argparse.Namespace, pair: str) -> Tuple[dict[str, Path], dict[str, Path]]:
    overrides = {
        "linear": args.linear_csv,
        "slerp": args.slerp_csv,
        "ties": args.ties_csv,
        "block_linear_2x": args.block_linear_2x_csv,
        "block_linear_4x": args.block_linear_4x_csv,
        "block_linear_6x": args.block_linear_6x_csv,
    }
    random_overrides = {
        "linear": args.linear_random_csv,
        "slerp": args.slerp_random_csv,
        "ties": args.ties_random_csv,
        "block_linear_2x": args.block_linear_2x_random_csv,
        "block_linear_4x": args.block_linear_4x_random_csv,
        "block_linear_6x": args.block_linear_6x_random_csv,
    }
    bo_patterns, random_patterns = build_patterns(pair)
    if args.use_qnparego:
        bo_patterns = {
            name: [pattern.replace(f"/{pair}/bo/", f"/{pair}/qnparego/") for pattern in patterns]
            for name, patterns in bo_patterns.items()
        }
    resolved: dict[str, Path] = {}
    resolved_random: dict[str, Path] = {}
    for name, override in overrides.items():
        if override:
            resolved[name] = override
        else:
            picked = pick_first_csv(bo_patterns[name], required=False, seed=args.seed)
            if picked is None:
                print(f"[warn] Missing BO CSV for {pair} {name}; skipping.")
                continue
            resolved[name] = picked
    for name, override in random_overrides.items():
        if override:
            resolved_random[name] = override
        else:
            picked = pick_first_csv(random_patterns[name], required=False, seed=args.seed)
            if picked is None:
                continue
            resolved_random[name] = picked
    return resolved, resolved_random


def plot(
    csv_paths: dict[str, Path],
    random_paths: dict[str, Path],
    output_path: Path,
    pair: str,
    ref_point: Tuple[float, float] = REFERENCE_POINT,
    separate_legend: bool = False,
    xlim: Tuple[float, float] | None = None,
    ylim: Tuple[float, float] | None = None,
) -> None:
    objective_pair: Tuple[str, str] | None = None
    plotted_styles: List[Tuple[str, str, str, str]] = []
    has_random = False

    plt.figure(figsize=(9, 6))
    plt.rcParams.update(
        {
            "axes.labelsize": FONT_SIZES["axis_label"],
            "xtick.labelsize": FONT_SIZES["ticks"],
            "ytick.labelsize": FONT_SIZES["ticks"],
            "legend.fontsize": FONT_SIZES["legend"],
            "axes.titlesize": FONT_SIZES["title"],
        }
    )

    for name, display_name, marker, color in STYLE_ORDER:
        csv_path = csv_paths.get(name)
        if not csv_path:
            continue
        plotted_styles.append((name, display_name, marker, color))
        (obj_a, obj_b), points = load_objectives(csv_path)
        if objective_pair is None:
            objective_pair = (obj_a, obj_b)
        elif objective_pair != (obj_a, obj_b):
            raise ValueError(
                f"Objective mismatch: {csv_path} has {(obj_a, obj_b)}, expected {objective_pair}"
            )

        front = pareto_front(points)
        plot_hv_boundary(
            front,
            ref_point,
            marker=marker,
            linewidth=1.8,
            label=f"{display_name}{BO_LABEL_SUFFIX}",
            color=color,
        )

        random_path = random_paths.get(name)
        if random_path:
            has_random = True
            (rand_a, rand_b), rand_points = load_objectives(random_path)
            if objective_pair != (rand_a, rand_b):
                raise ValueError(
                    f"Objective mismatch: {random_path} has {(rand_a, rand_b)}, expected {objective_pair}"
                )
            rand_front = pareto_front(rand_points)
            plot_hv_boundary(
                rand_front,
                ref_point,
                marker=marker,
                linewidth=1.2,
                linestyle="--",
                label=f"{display_name} (random)",
                color=color,
                alpha=1.0,
            )
        else:
            print(f"[warn] Missing random CSV for {pair} {display_name}; skipping random baseline.")

    if objective_pair is None:
        raise ValueError("No valid CSV data to plot.")

    plot_reference_point(ref_point)

    if ANNOTATED_POINTS:
        extra_x = [point.x for point in ANNOTATED_POINTS]
        extra_y = [point.y for point in ANNOTATED_POINTS]
        labels = [point.label for point in ANNOTATED_POINTS]
        plt.scatter(
            extra_x,
            extra_y,
            marker="s",
            color=INITIAL_POINT_COLOR,
            label="Initial points",
            zorder=5,
        )
        for x_val, y_val, label in zip(extra_x, extra_y, labels):
            plt.annotate(
                label,
                (x_val, y_val),
                textcoords="offset points",
                xytext=(6, 6),
                fontsize=FONT_SIZES["annotation"],
            )

    plt.xlabel(axis_label(objective_pair[0]))
    plt.ylabel(axis_label(objective_pair[1]))
    if xlim is not None:
        plt.xlim(*xlim)
    if ylim is not None:
        plt.ylim(*ylim)
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    legend = plt.legend(ncol=2)
    plt.tight_layout()
    if separate_legend:
        legend.set_visible(False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"[info] Saved plot -> {output_path}")
    if separate_legend:
        save_separate_legend(output_path, plotted_styles, has_random=has_random)


def main() -> None:
    global BO_LABEL_SUFFIX
    args = parse_args()
    if args.use_qnparego:
        BO_LABEL_SUFFIX = " (qNParEGO)"
    pairs = parse_pairs(args.pairs)

    has_overrides = any(
        getattr(args, attr) is not None
        for attr in (
            "linear_csv",
            "slerp_csv",
            "ties_csv",
            "block_linear_2x_csv",
            "block_linear_4x_csv",
            "block_linear_6x_csv",
            "linear_random_csv",
            "slerp_random_csv",
            "ties_random_csv",
            "block_linear_2x_random_csv",
            "block_linear_4x_random_csv",
            "block_linear_6x_random_csv",
        )
    )

    if has_overrides and len(pairs) != 1:
        raise SystemExit("CSV override flags require a single pair. Use --pairs AB (etc).")

    if len(pairs) > 1:
        if args.output and args.output.suffix:
            raise SystemExit("--output must be a directory when plotting multiple pairs.")
        output_root = args.output or args.output_root
    else:
        output_root = None

    ref_point = tuple(args.ref_point) if args.ref_point is not None else REFERENCE_POINT

    for pair in pairs:
        csv_paths, random_paths = resolve_csvs(args, pair)
        if args.strategies is not None:
            selected_strategies = set(args.strategies)
            csv_paths = {
                name: path for name, path in csv_paths.items() if name in selected_strategies
            }
            random_paths = {
                name: path for name, path in random_paths.items() if name in selected_strategies
            }
        if not csv_paths:
            print(f"[warn] No BO CSVs found for {pair}; skipping.")
            continue
        for name, path in csv_paths.items():
            print(f"[info] {pair} {name} -> {path}")
        for name, path in random_paths.items():
            print(f"[info] {pair} {name} (random) -> {path}")

        if output_root is not None:
            output_path = output_root / pair.lower() / f"pareto_compare{DEFAULT_PLOT_EXTENSION}"
        else:
            output_path = args.output or (
                Path("plots") / pair.lower() / f"pareto_compare{DEFAULT_PLOT_EXTENSION}"
            )
        if output_path.suffix.lower() != DEFAULT_PLOT_EXTENSION:
            output_path = output_path.with_suffix(DEFAULT_PLOT_EXTENSION)

        plot(
            csv_paths,
            random_paths,
            output_path,
            pair,
            ref_point,
            separate_legend=args.separate_legend,
            xlim=tuple(args.xlim) if args.xlim else DEFAULT_XLIM,
            ylim=tuple(args.ylim) if args.ylim else DEFAULT_YLIM,
        )


if __name__ == "__main__":
    main()
