#!/usr/bin/env python3
"""All-strategy seaborn HV plot for Qwen3 4B A+B+C runs."""

from __future__ import annotations

from pathlib import Path

from hv_ab_seaborn_common import run_plot_cli

REPO_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    run_plot_cli(
        results_root=REPO_ROOT / "results" / "qwen3_4B_all",
        default_output=REPO_ROOT / "plots" / "qwen3_4B_all" / "hv_abc_all_seaborn_fig1.pdf",
        default_strategies=[
            "linear_3way",
            "ties_3way",
            # "block_linear_2x_3way",
            "block_linear_4x_3way",
            # "block_linear_6x_3way",
        ],
        preferred_strategy_order=[
            "linear_3way",
            "ties_3way",
            # "block_linear_2x_3way",
            "block_linear_4x_3way",
            # "block_linear_6x_3way",
        ],
        title="Qwen3 4B A+B+C",
        plot_mode="all",
        drop_last_seed_runs=False,
        benchmark_group="ABC",
        full_run_length_only=True,
    )


if __name__ == "__main__":
    main()
