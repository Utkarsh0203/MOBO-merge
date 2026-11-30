#!/usr/bin/env python3
"""All-strategy seaborn HV plot for Llama3 8B A+B runs."""

from __future__ import annotations

from pathlib import Path

from hv_ab_seaborn_common import run_plot_cli

REPO_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    run_plot_cli(
        results_root=REPO_ROOT / "results" / "llama3_8B_all",
        default_output=REPO_ROOT / "plots" / "llama3_8B_all" / "hv_ab_all_seaborn_fig1.pdf",
        default_strategies=[
            "linear",
            # "slerp",
            "ties",
            # "block_linear_2x",
            "block_linear_4x",
            # "block_linear_8x",
        ],
        preferred_strategy_order=[
            "linear",
            # "slerp",
            "ties",
            # "block_linear_2x",
            "block_linear_4x",
            # "block_linear_8x",
        ],
        title="Llama3 8B A+B (MOBO-Merge vs Random)",
        plot_mode="all",
        drop_last_seed_runs=True,
    )


if __name__ == "__main__":
    main()
