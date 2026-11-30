# MOBO-merge

Code and results release for our TMLR paper: "Multi-Objective Bayesian Optimization for
Model Merging" (MOBO-Merge).

To re-run the paper's experiments, see [docs/REPRODUCING.md](docs/REPRODUCING.md).

## Layout

- `configs/` — experiment configs for Qwen3-4B and Llama-3.1-8B (AB and ABC).
- `run_scripts/` — launchers for BO, random search, qNParEGO, held-out
  re-evaluation and the paper plots.
- `results/` — per-run progress CSVs, held-out (`test/`) CSVs and run configs.
- `map_comparison/` — MAP comparison and CLIP experiments; see its
  [README](map_comparison/README.md).

## Models

| Role | Qwen3-4B | Llama-3.1-8B |
|------|----------|--------------|
| Base (TIES reference) | `Qwen/Qwen3-4B-Base` | `meta-llama/Llama-3.1-8B` |
| A: instruction following | `Qwen/Qwen3-4B-Instruct-2507` | `meta-llama/Llama-3.1-8B-Instruct` |
| B: math reasoning | `prithivMLmods/Draconis-Qwen3_Math-4B-Preview` | `nvidia/OpenMath2-Llama3.1-8B` |
| C: code generation | `OpenHands/CodeScout-4B` | `tokyotech-llm/Llama-3.1-Swallow-8B-v0.5` |

## Citation

```bibtex
@misc{agarwal2026multiobjectivebayesianoptimizationmodel,
      title={Multi-Objective Bayesian Optimization for Model Merging},
      author={Utkarsh Agarwal and Vamshi Bonagiri and Raul Astudillo and Monojit Choudhury},
      year={2026},
      eprint={2608.14264},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2608.14264},
}
```
