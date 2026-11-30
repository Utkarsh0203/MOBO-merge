# MAP comparison and CLIP experiments

Everything behind Tables 2–4 and Figures 6–7 of the paper: the comparison of
MOBO-Merge against MAP (Li et al., 2024,
[arXiv:2406.07529](https://arxiv.org/abs/2406.07529)) on language models, and
the CLIP ViT-B/32 experiments. Code, launchers and results are all in this
folder. Nothing here is needed to use MOBO-Merge on your own models.

| Paper item | Experiment | Results |
|------------|------------|---------|
| Tables 2–3, Figures 6–7 | Plain MAP and Bayesian MAP on Qwen3-4B and Llama-3.1-8B, two models (AB), seeds 42–44 | `results/map_llm/`, tables and figures in `analysis/` |
| Table 4 | MOBO-Merge, plain MAP and Bayesian MAP on CLIP ViT-B/32, 2/4/6 tasks, seeds 42–44 | `results/clip-task-vector-v2/` |

Run the commands below from this folder unless a block says otherwise.

## Setup

### Code

MAP's surrogate fitting and sampling code is the original implementation,
which is not included here. Fetch it once; it is cloned to `external/MAP` at
the commit used for the paper, and `MAP.py`, `utils.py` and `Sampling.py` are
linked into this folder:

```bash
bash ../setup.sh                    # main environment, if not done already
bash setup_upstream.sh
pip install -r requirements.txt
```

The CLIP experiments also need the `task_vectors` code:

```bash
git clone https://github.com/mlfoundations/task_vectors external/task_vectors
pip install --no-deps open_clip_torch==2.0.2 ftfy
```

### Language-model checkpoints

The MAP runs read the same checkpoint folders as MOBO-Merge. Download them
with `cache_models.py` as described in section 1.1 of
[docs/REPRODUCING.md](../docs/REPRODUCING.md), then point the MAP configs at
them:

```bash
MODELS=/path/to/models     # holds qwen3_4B/{base,instruct2507,math} and llama3_8B/{base,instruct,nvmath}
sed -i "s#/root/qwen3_4B#$MODELS/qwen3_4B#g; s#/root/llama3_8B#$MODELS/llama3_8B#g" configs/map_llm/*.json
```

### CLIP checkpoints and data

Download the ViT-B/32 checkpoints released with the task-arithmetic paper
(Ilharco et al., 2023) from
[this Google Drive folder](https://drive.google.com/drive/folders/1u_Tva6x0p6oxu5Eo0ZZsf-520Cc_3MKw).
The runner expects:

```text
$CLIP_CHECKPOINTS_ROOT/ViT-B-32/
    zeroshot.pt
    head_<Task>.pt            # one per task
    <Task>/finetuned.pt       # one per task
```

The tasks are MNIST and SVHN (2 tasks), plus GTSRB and Cars (4 tasks), plus
DTD and EuroSAT (6 tasks). MNIST, SVHN and GTSRB are downloaded by torchvision
into `$CLIP_DATA_LOCATION`; the others are prepared with:

```bash
python prepare_clip_data.py --data-location $CLIP_DATA_LOCATION
```

Check the whole CLIP setup before a search. This loads every checkpoint and
dataset and scores one batch, without writing results:

```bash
export MAP_ROOT=$PWD
python run_clip_task_vector.py --method bo --task-setup 6 --seed 42 --preflight
```

## What is here

| Path | Purpose |
|------|---------|
| `map_llm/`, `run_map_llm.py` | Plain and Bayesian MAP for language models (mergekit + lm-eval) |
| `configs/map_llm/` | `*_ab` (task arithmetic) and `*_ab_linear` (normalized linear), for both model families |
| `run/` | Language-model launchers; `run/clip/` has the CLIP launchers |
| `analyze_map_llm_results.py` | Summary of a single language-model run |
| `run_clip_task_vector.py`, `clip_task_vector_search.py`, `clip_merge/` | CLIP search for all three methods |
| `clip_map_backend.py`, `clip_map_surrogate.py`, `clip_task_vector_backend.py` | CLIP evaluator and MAP surrogate |
| `evaluate_clip_bo_points.py`, `summarize_clip_*.py`, `prepare_clip_data.py` | CLIP held-out scoring, Table 4 summaries, dataset preparation |
| `analysis/` | `recompute.py` and `plot_figures.py` for Tables 2–3 and Figures 6–7, with their CSVs |
| `results/` | All runs used in the paper |

## Language models (Tables 2–3, Figures 6–7)

The task-arithmetic comparison uses the `tv_linear` merge strategy of the
main code, added for this comparison. It applies independently weighted task
vectors relative to a common base:

`merged = base + sum(weight_i * (expert_i - base))`

In a config, give the experts as `model_a`, `model_b` and optionally
`model_c`, with matching `weight_a`, `weight_b` and `weight_c` parameters,
each searched over `[0, 1]`. The weights are not normalized and need not sum
to one. `base_model` is required.

MOBO-Merge side, from the repository root (AB, seeds 42–44):

```bash
# task arithmetic (Table 2)
SEED=42 SEED_COUNT=3 bash run_scripts/qwen3_4B/run_tv_linear_AB.sh
SEED=42 SEED_COUNT=3 bash run_scripts/llama3_8B/run_tv_linear_AB.sh
# normalized linear (Table 3)
SEED=42 SEED_COUNT=3 bash run_scripts/qwen3_4B/run_linear_AB.sh
SEED=42 SEED_COUNT=3 bash run_scripts/llama3_8B/run_linear_AB.sh

# held-out scores for those runs
bash run_scripts/qwen3_4B/eval_pareto_test/run_AB_tv_linear_bo.sh
bash run_scripts/llama3_8B/eval_pareto_test/run_AB_tv_linear_bo.sh
bash run_scripts/qwen3_4B/eval_pareto_test/run_AB_bo.sh
bash run_scripts/llama3_8B/eval_pareto_test/run_AB_bo.sh
```

These write to `../results/<family>_all/{tv_linear,linear}/AB/bo`, where the
paper's runs already are. MAP side, from this folder:

```bash
# task arithmetic (Table 2, Figure 6)
SEED=42 SEED_COUNT=3 run/qwen3_4b_ab_plain.sh
SEED=42 SEED_COUNT=3 run/qwen3_4b_ab_bayesian.sh
SEED=42 SEED_COUNT=3 run/llama3_8b_ab_plain.sh
SEED=42 SEED_COUNT=3 run/llama3_8b_ab_bayesian.sh

# normalized linear (Table 3, Figure 7)
SEED=42 SEED_COUNT=3 run/qwen3_4b_ab_linear_plain.sh
SEED=42 SEED_COUNT=3 run/qwen3_4b_ab_linear_bayesian.sh
SEED=42 SEED_COUNT=3 run/llama3_8b_ab_linear_plain.sh
SEED=42 SEED_COUNT=3 run/llama3_8b_ab_linear_bayesian.sh
```

Run plain before Bayesian for a seed: Bayesian MAP then reuses the initial
points plain MAP already evaluated. Add `--dry-run` to print the resolved
budget without loading a model. A launcher started again continues from its
saved evaluations.

Each run writes to `results/map_llm/<experiment>/seed-<n>/<plain|bayesian>/`:
`evaluations.jsonl` (every measured score), `pareto_evaluations.csv` (the 25
final candidates on both partitions), `summary.json`, `run_config.json` and
`status.json`. Merged checkpoints go to `models/map_llm/` and are deleted
after evaluation.

For a given seed, both MAP methods start from the same initial points as the
matching MOBO-Merge run. The budgets are:

| Merge type | MOBO-Merge | Plain MAP | Bayesian MAP |
|------------|------------|-----------|--------------|
| Task arithmetic | 6 initial + 100 | 81 training + 25 final | 6 initial + 76 updates + 25 final |
| Normalized linear | 4 initial + 100 | 79 training + 25 final | 5 initial + 74 updates + 25 final |

### Tables and figures

```bash
python analysis/recompute.py        # table2.csv, table3.csv, hv_by_seed.csv, hv_summary.csv, hv_curves.csv
python analysis/plot_figures.py     # figures 6-7 as PDF
```

`recompute.py` reads the MAP runs here and the MOBO-Merge runs in
`../results/`, and fails if any of the 36 runs is incomplete. Table values are
held-out hypervolume: for each run, the candidates that are non-dominated on
validation are scored on the held-out partition. MAP selects among its 25
final candidates; MOBO-Merge selects among all its candidates. The figures
show running validation hypervolume over all fully measured candidates, as the
mean over three seeds.

Single-seed versions of these curves are drawn by
`../run_scripts/hv_plots/plot_hv_map_*.py` (they need seaborn).

## CLIP ViT-B/32 (Table 4)

Two, four and six tasks, seeds 42–44.

```bash
export PYTHON_BIN=$(command -v python)
export CLIP_CHECKPOINTS_ROOT=/path/to/task_vectors_checkpoints   # contains ViT-B-32/
export CLIP_DATA_LOCATION=/path/to/clip_data

bash run/clip/run_bo_2tasks.sh
bash run/clip/run_bo_4tasks.sh
bash run/clip/run_bo_6tasks.sh
```

The launchers run MOBO-Merge. Plain MAP and Bayesian MAP use the same runner.
When calling the runner directly, set `MAP_ROOT` to this folder:

```bash
export MAP_ROOT=$PWD
python run_clip_task_vector.py --method map --task-setup 2 --seed 42 --resume
python run_clip_task_vector.py --method map_bayesian --task-setup 2 --seed 42 --resume
```

Results go to `results/clip-task-vector-v2/ViT-B-32/<N>tasks/seed_<s>/<method>/`
(set `RESULTS_ROOT` to write elsewhere). Each run records the SHA-256 of the
search and evaluator files and refuses to resume if any of them changed.

Each search tests its validation Pareto set when it finishes. The six-task
MOBO-Merge numbers instead come from scoring every saved point after the
search, with the same data, checkpoints and resource settings:

```bash
for seed in 42 43 44; do
    python evaluate_clip_bo_points.py --task-setup 6 --seed $seed
done
```

Then build the two summaries behind Table 4:

```bash
python summarize_clip_hypervolumes.py --tasks 2 4 6
python summarize_clip_preference_accuracy.py
```

They write `hypervolume_seed_means.csv` and
`preference_weighted_accuracy_seed_means.csv` under
`results/clip-task-vector-v2/ViT-B-32/`.
