#!/usr/bin/env python3
"""Validation-HV vs. iteration for Llama3 8B A+B, task-arithmetic merging (Table A1)."""

from __future__ import annotations

from pathlib import Path

from map_vs_mobo_common import run_plot_cli

REPO_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    run_plot_cli(
        mobo_results_root=REPO_ROOT / "results" / "llama3_8B_all",
        mobo_strategy="tv_linear",
        map_experiment="llama3_8b_ab",
        default_output=REPO_ROOT / "plots" / "map_vs_mobo" / "hv_map_vs_mobo_llama3_8B_tv_linear.pdf",
        ref_point=[0.31, 0.48],
        title="",  # set to "Llama3 8B A+B (task arithmetic)" to draw a title
    )


if __name__ == "__main__":
    main()
