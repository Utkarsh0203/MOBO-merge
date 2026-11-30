# Reproducing the paper

This guide covers two things:

1. **Full search** — run MOBO-Merge and the baselines from scratch.
2. **Held-out evaluation** — re-evaluate each run's validation Pareto set on
   the held-out partition and compute the hypervolume tables.

Run every command from the repository root. The runs behind the paper are
already in `results/`, so step 2 can also be run on its own.

## What you must set yourself

The launchers were written for the machines the experiments ran on. Set the
following before running anything.

| What | Where it is set | Notes |
|------|-----------------|-------|
| Python environment | `setup.sh`, `PYTHON_BIN` | `setup.sh` lists the pinned packages. Launchers use `PYTHON_BIN`, then `$CONDA_PREFIX/bin/python`, then `python`. |
| Model download list | `DEFAULT_MODELS` in `cache_models.py` | The Llama list is active and the Qwen list is commented out. Swap them to download Qwen. |
| Hugging Face cache | `HF_HOME` | `cache_models.py` defaults to `/workspace/.cache/huggingface` and empties `$HF_HOME/hub` after saving each model. Point it at a scratch location. |
| Model paths | `base_models` and `merge.output_root` in every file under `configs/` | Hard-coded to `/root/qwen3_4B/...` and `/root/llama3_8B/...`. See the `sed` command below. |
| Dataset and metric caches | `HF_DATASETS_CACHE`, `HF_METRICS_CACHE` | Default to `/workspace/.cache/...` and `/root/.cache/...`. |
| Seeds | `SEED`, `SEED_COUNT` | The paper uses seeds 42–51, so pass `SEED=42 SEED_COUNT=10`. Several launchers default to other values. |
| Random-search budget | `NUM_SAMPLES` | The paper uses 100. Some launchers default to 50. |
| Results folder | fixed per launcher, under `results/` | Launchers write where the paper's runs already are. Move those aside before a fresh search (below). |
| GPU | — | The LLM scripts always use GPU 0 (`bo_multi_objective.py` sets `CUDA_VISIBLE_DEVICES=0`). Experiments ran on a single RTX 6000 Ada (48 GB). |
| MAP comparison and CLIP | `map_comparison/` | Tables 2–4 and Figures 6–7 have their own folder and guide: [map_comparison/README.md](../map_comparison/README.md). |

The code-generation objective (HumanEval) executes model-written code. The
evaluation code sets `HF_ALLOW_CODE_EVAL=1` for you, so run the ABC
experiments in a container or sandbox.

## 1. Full search

### 1.1 Environment and models

```bash
conda create -n bayopt python=3.10 -y && conda activate bayopt
bash setup.sh
```

Download the checkpoints as FP16 folders. The folder names written by
`cache_models.py` are the ones the configs expect.

```bash
export HF_HOME=/path/to/scratch/hf
MODELS=/path/to/models

python cache_models.py --out_root $MODELS/llama3_8B   # base, instruct, nvmath, codej
# switch DEFAULT_MODELS to the Qwen block, then:
python cache_models.py --out_root $MODELS/qwen3_4B    # base, instruct2507, math, ohcode
```

| Role | Qwen3-4B | Llama-3.1-8B |
|------|----------|--------------|
| Base (TIES reference) | `Qwen/Qwen3-4B-Base` | `meta-llama/Llama-3.1-8B` |
| A: instruction following | `Qwen/Qwen3-4B-Instruct-2507` | `meta-llama/Llama-3.1-8B-Instruct` |
| B: math reasoning | `prithivMLmods/Draconis-Qwen3_Math-4B-Preview` | `nvidia/OpenMath2-Llama3.1-8B` |
| C: code generation | `OpenHands/CodeScout-4B` | `tokyotech-llm/Llama-3.1-Swallow-8B-v0.5` |

Point the configs at your model folder. `merge.output_root` moves with it; it
holds one merged checkpoint at a time, which is deleted after evaluation.

```bash
sed -i "s#/root/qwen3_4B#$MODELS/qwen3_4B#g; s#/root/llama3_8B#$MODELS/llama3_8B#g" \
    configs/*/*.json configs/*/ABC/*.json
```

Move the paper's runs aside so new runs start clean:

```bash
mv results results_paper
```

### 1.2 Main comparison (Table 1, Figures 2–4, 8, 9)

Linear, TIES and Block-Linear 4x, for two models (AB) and three models (ABC),
MOBO-Merge against random search, seeds 42–51.

| Setting | MOBO-Merge | Random search |
|---------|------------|---------------|
| Qwen AB | `run_scripts/qwen3_4B/run_{linear,ties,block_linear_4x}_AB.sh` | `run_scripts/qwen3_4B/random_baselines/run_{linear,ties,block_linear_4x}_AB_random.sh` |
| Qwen ABC | `run_scripts/qwen3_4B/ABC/run_{linear,ties,block_linear_4x}_ABC.sh` | `run_scripts/qwen3_4B/ABC/random/run_{linear,ties,block_linear_4x}_ABC_random.sh` |
| Llama AB | `run_scripts/llama3_8B/run_{linear,ties,block_linear_4x}_AB.sh` | `run_scripts/llama3_8B/random_baselines/run_{linear,ties,block_linear_4x}_AB_random.sh` |
| Llama ABC | `run_scripts/llama3_8B/ABC/run_{linear,ties,block_linear_4x}_ABC.sh` | `run_scripts/llama3_8B/ABC/random/run_{linear,ties}_ABC_random.sh` and `run_block_linear_4x_ABC_random{1,2}.sh` |

Pass the seeds and the random budget explicitly:

```bash
SEED=42 SEED_COUNT=10 bash run_scripts/qwen3_4B/run_ties_AB.sh
SEED=42 SEED_COUNT=10 NUM_SAMPLES=100 bash run_scripts/qwen3_4B/random_baselines/run_ties_AB_random.sh
```

The two Llama `run_block_linear_4x_ABC_random{1,2}.sh` launchers have fixed
seeds (42–46 and 47–51); run both.

Each MOBO-Merge run evaluates an initial design (Sobol points plus the source
models) and then 100 acquisition steps. Random search evaluates 100 merges.

| Operator | Search dimensions (AB / ABC) | Initial design (AB / ABC) |
|----------|------------------------------|---------------------------|
| Linear | 1 / 2 | 4 / 6 |
| TIES | 4 / 6 | 10 / 14 |
| Block-Linear 4x | 4 / 8 | 10 / 18 |

Reference points are in the configs: (0.32, 0.64) and (0.32, 0.64, 0.66) for
Qwen AB and ABC, (0.31, 0.48) and (0.23, 0.46, 0.31) for Llama AB and ABC.
The evaluation batch size defaults to 128 for Qwen and 64 for Llama, as in the
paper.

One candidate (merge plus evaluation) took about 4 minutes for Qwen AB, 6.5
for Qwen ABC, 6 for Llama AB and 9 for Llama ABC with Linear merging.

**Outputs.** Each launcher writes to
`results/<family>_all/<operator>/<AB|ABC>/<bo|random|qnparego>/`:

- one progress CSV per seed, with one row per evaluated merge (parameters and
  validation scores);
- `configs/`, the exact per-seed config used for the run;
- `logs/`, the console log.

A launcher that is started again with the same settings continues from its
progress CSV.

### 1.3 Acquisition ablation (Figure 5)

Qwen AB, six operators (Linear, SLERP, TIES, Block-Linear 2x/4x/6x), NEHVI
against qNParEGO and random search.

```bash
for op in linear slerp ties block_linear_2x block_linear_4x block_linear_6x; do
    SEED=42 SEED_COUNT=10 bash run_scripts/qwen3_4B/run_${op}_AB.sh
    SEED=42 SEED_COUNT=10 bash run_scripts/qwen3_4B/qnparego_runs/run_${op}_AB_qnparego.sh
    SEED=42 SEED_COUNT=10 NUM_SAMPLES=100 bash run_scripts/qwen3_4B/random_baselines/run_${op}_AB_random.sh
done
```

### 1.4 MAP comparison and CLIP (Tables 2–4, Figures 6–7)

These have their own folder with code, results and a complete guide:
[map_comparison/README.md](../map_comparison/README.md).

## 2. Held-out evaluation

### 2.1 Language models

For every seed, the launcher takes the validation Pareto set from the progress
CSV, rebuilds each merge, evaluates it on the held-out 70% of each benchmark
and writes `<results folder>/test/<run>__pareto_test.csv`.

```bash
# Qwen
bash run_scripts/qwen3_4B/eval_pareto_test/run_AB_bo.sh
bash run_scripts/qwen3_4B/eval_pareto_test/run_AB_random.sh
bash run_scripts/qwen3_4B/eval_pareto_test/run_ABC_bo.sh
bash run_scripts/qwen3_4B/eval_pareto_test/run_ABC_random.sh

# Llama
bash run_scripts/llama3_8B/eval_pareto_test/run_all.sh              # the four AB/ABC launchers
```

Things to know:

- Seeds default to 42–51 (`SEED`, `SEED_COUNT`).
- Model paths are read from the per-seed config in `<results folder>/configs/`.
  For runs you produced in step 1 these already hold your paths. To evaluate
  the committed runs instead, rewrite their paths too:

  ```bash
  sed -i "s#/root/qwen3_4B#$MODELS/qwen3_4B#g; s#/root/llama3_8B#$MODELS/llama3_8B#g" \
      results/*_all/*/*/*/configs/*.json
  ```

- Pareto points that already have a held-out result in `test/` are not
  evaluated again. To redo them, add
  `PARETO_TEST_SKIP_COMPLETED=false OVERWRITE=true`.
- Most launchers skip a run whose search has not finished
  (`PARETO_TEST_REQUIRE_FULL_SOURCE=true`).

Then compute validation and held-out hypervolume per run and per setting:

```bash
python compute_validation_test_hv.py              # Qwen
python compute_validation_test_hv_llama3_8B.py    # Llama
```

Each writes `validation_test_hypervolumes_by_run.csv` and a
`validation_test_hypervolumes_summary_*.csv` into its results root. Table 1 is
the `test_hv_mean` column of the summary, for `linear`, `ties` and
`block_linear_4x` (AB) and their `_3way` counterparts (ABC), with
`search_method` `bo` and `random`.

## 3. Figures

The plot scripts read `results/` and write PDFs under `plots/` (use `--output`
to write elsewhere). They need seaborn.

| Figure | Command |
|--------|---------|
| 2 (AB hypervolume) | `python run_scripts/hv_plots/plot_hv_{qwen3_4B,llama3_8B}_ab_all_seaborn.py` |
| 3 (ABC hypervolume) | `python run_scripts/hv_plots/plot_hv_{qwen3_4B,llama3_8B}_abc_all_seaborn.py` |
| 4 (representative fronts) | `python plot_pareto_ab_static_qwen3_4B.py --seed 44 --strategies linear ties block_linear_4x` and `python plot_pareto_ab_static_llama3_8B.py --seed 42 --strategies linear ties block_linear_4x` |
| 5 (acquisition ablation) | `python run_scripts/hv_plots/plot_hv_qwen3_4B_ab_single_seaborn.py --strategy <operator>`, once per operator: `linear`, `slerp`, `ties`, `block_linear_2x`, `block_linear_4x`, `block_linear_6x` |
| 8, 9 (fronts for every seed) | the Figure 4 commands with `--seed 42` … `--seed 51` |
| 6, 7 | see [map_comparison/README.md](../map_comparison/README.md) |

Figure 1 is a diagram and has no script.
