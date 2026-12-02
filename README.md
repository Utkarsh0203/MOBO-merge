# MOBO-merge

Code and results release for our TMLR paper: "Multi-Objective Bayesian Optimization for
Model Merging" (MOBO-Merge).

- To merge your own models, follow [the guide below](#use-mobo-merge-on-your-own-models).
- To re-run the paper's experiments, see [docs/REPRODUCING.md](docs/REPRODUCING.md).

## Use MOBO-Merge on your own models

Give MOBO-Merge two or three fine-tuned models of the same architecture and
one benchmark per capability you care about. It searches the merge parameters
and returns the merges with the best trade-offs between the benchmarks (the
Pareto set), from which you pick one.

`mobo_merge.py` is the entry point. It runs the search code used in the paper
(`bo_multi_objective.py` for two models, `bo_multi_objective_3way.py` for
three) and chooses between them from your config.

### 1. Install

You need a GPU; models are scored with vLLM through the LM Evaluation Harness.

```bash
conda create -n mobo python=3.10 -y && conda activate mobo
pip install uv
bash setup.sh
```

### 2. Get the models

Each source model is a local folder in Hugging Face format. For example:

```bash
huggingface-cli download Qwen/Qwen3-4B-Instruct-2507 --local-dir models/model_a
huggingface-cli download prithivMLmods/Draconis-Qwen3_Math-4B-Preview --local-dir models/model_b
```

### 3. Write a config

Copy the example closest to your case and edit it:

| Example | Source models | Merge strategy |
|---------|---------------|----------------|
| `configs/example/linear_AB.json` | 2 | Linear |
| `configs/example/ties_AB.json` | 2, plus their common base | TIES |
| `configs/example/linear_ABC.json` | 3 | Linear |

```bash
cp configs/example/linear_AB.json configs/my_merge.json
```

A config has four parts.

**`base_models`** — paths to `model_a`, `model_b` and, for three models,
`model_c`. Add `base_model` when the strategy needs it. The tokenizer is taken
from `model_a` unless you set `tokenizer_source`.

**`merge`** — the `strategy` and the `params` to search, each with a `lower`
and `upper` bound:

| `strategy` | Models | `params` | Notes |
|------------|--------|----------|-------|
| `linear` | 2 | `alpha` | `alpha` is the weight of A; B gets `1 - alpha` |
| `slerp` | 2 | `t` | |
| `ties` | 2 + base | `weight_a`, `density_a`, `density_b`, `lambda` | B gets `1 - weight_a` |
| `tv_linear` | 2 + base | `weight_a`, `weight_b` | Task arithmetic; bounds must be `[0, 1]` |
| `block_linear` | 2 | `alpha_0` … `alpha_{k-1}` | One weight per block of layers; set `"extra": {"total_layers": <number of layers>}` |
| `linear_3way` | 3 | `weight_a`, `weight_b` | C gets `1 - weight_a - weight_b` |
| `ties_3way` | 3 + base | `weight_a`, `weight_b`, `density_a`, `density_b`, `density_c`, `lambda` | |
| `block_linear_{2,4,6}x_3way` | 3 | `weight_a_i`, `weight_b_i` for each block `i` | Set `extra.total_layers` |

**`objectives`** — one entry per benchmark. Higher scores must be better.

| Field | Meaning |
|-------|---------|
| `name` | Your label for the objective; used as the column name in the results |
| `task` | Any LM Evaluation Harness task name |
| `metric` | The metric as the harness reports it, `<metric>,<filter>` (for example `exact_match,flexible-extract`) |
| `split_ratio` | Search on this fraction of the benchmark and keep the rest unseen, e.g. `0.3` |
| `limit` | Score only the first N examples, for quick trials. Cannot be combined with `split_ratio` |
| `split` | Dataset split to use, when the task needs one stated |
| `batch_size`, `max_gen_toks`, `num_fewshot` | Evaluation settings |
| `model_kwargs` | Passed to vLLM. Set `max_model_len`; models with a very long context fail to load without it |

Tasks that run generated code, such as HumanEval, execute it on your machine.
Use a container or sandbox for those.

**`bo`** — the search budget and the reference point.

| Field | Meaning |
|-------|---------|
| `n_init` | Merges scored before the search starts. The source models are included among them. We used `2 × (number of params + 1)` |
| `n_iter` | Search steps after that; each step is one merge and one evaluation |
| `seed` | Seed for the initial merges |
| `ref_point` | One value per objective; see the next step |

### 4. Choose the reference point

The search only rewards merges that beat the reference point on every
objective, so it should sit a little below the scores you would accept. A good
choice is slightly below the lowest source-model score on each objective.

Score each source model on each objective with `eval_models.py`, using the same
task settings as in your config:

```bash
python eval_models.py --model_path models/model_a \
    --task ifeval --metric inst_level_strict_acc,none \
    --split_ratio 0.3 --batch_size 64 \
    --model_kwargs_json '{"max_model_len": 2048}' \
    --out_json results/runs/source_scores/model_a_ifeval.json
```

It prints the score, for example `{'inst_level_strict_acc,none': 0.6875}`. Put
the chosen values in `bo.ref_point`, in the order of `objectives`.

### 5. Run the search

```bash
python mobo_merge.py --config configs/my_merge.json --dry-run   # check the config, no GPU work
python mobo_merge.py --config configs/my_merge.json
```

| Option | Use |
|--------|-----|
| `--gpu 1` | GPU to use (default: `CUDA_VISIBLE_DEVICES`, else GPU 0). One GPU per run |
| `--name my_run` | Run name; the default is the config file name |
| `--n-iter 60`, `--n-init 6`, `--seed 43` | Override the `bo` settings |

Each step writes one merged checkpoint under `models/merges/<name>/`, scores it
and deletes it, so you need disk space for one merged model. Results go to
`results/runs/<name>/`:

| File | Content |
|------|---------|
| `mobo__progress_<id>.csv` | One row per merge: its parameters and scores |
| `pareto.csv` | The merges not beaten on every objective by another merge |
| `mobo.json` | The full search record |
| `config.json` | The config the run used |

Starting the same command again continues from the progress file. To search
longer, start it again with a larger `--n-iter`. A run cannot be continued with
different models, strategy or objectives; use a new `--name` for those.

### 6. Build the merge you choose

`pareto.csv` is also printed at the end of the run. Pick a row and build it:

```bash
python mobo_merge.py --config configs/my_merge.json --build 1 --out models/my_merge
```

Row 1 is the first row after the header. If you searched with `split_ratio`,
you can score the result on the unseen part of a benchmark by adding
`--split_partition complement` to the `eval_models.py` command above.

## Layout

- `mobo_merge.py` — entry point for merging your own models.
- `configs/example/` — starting configs for your own models.
- `configs/` — experiment configs for Qwen3-4B and Llama-3.1-8B (AB and ABC).
- `run_scripts/` — launchers for BO, random search, qNParEGO, held-out
  re-evaluation and the paper plots.
- `results/` — per-run progress CSVs, held-out (`test/`) CSVs and run configs.
- `map_comparison/` — MAP comparison and CLIP experiments; see its
  [README](map_comparison/README.md).

## Models used in the paper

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
