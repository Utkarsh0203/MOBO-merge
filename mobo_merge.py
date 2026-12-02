#!/usr/bin/env python3
"""Run MOBO-Merge on your own models.

    python mobo_merge.py --config configs/example/linear_AB.json

One entry point for two and three source models: a config with `model_c`
uses the three-model search, otherwise the two-model one. The search itself is
the code used for the paper (bo_multi_objective.py and
bo_multi_objective_3way.py); this script only prepares the run.

Everything for a run is written to results/runs/<name>/:
    config.json                 the config the run used
    mobo__progress_<id>.csv     one row per evaluated merge
    mobo.json                   full search record
    pareto.csv                  the non-dominated merges, to pick from

Starting the same run again continues from the progress CSV.

To build one of the merges listed in pareto.csv (row 1 is the first data row):

    python mobo_merge.py --config configs/example/linear_AB.json --build 1 --out models/my_merge
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True, help="Experiment config (JSON)")
    p.add_argument("--name", help="Run name; results go to results/runs/<name> (default: config file name)")
    p.add_argument("--gpu", help="GPU index to use (default: CUDA_VISIBLE_DEVICES, else 0)")
    p.add_argument("--n-init", type=int, help="Override bo.n_init (initial merges)")
    p.add_argument("--n-iter", type=int, help="Override bo.n_iter (search steps after the initial merges)")
    p.add_argument("--seed", type=int, help="Override bo.seed")
    p.add_argument("--build", type=int, metavar="ROW", help="Build the merge in this row of pareto.csv instead of searching")
    p.add_argument("--out", type=Path, help="With --build: folder for the merged model")
    p.add_argument("--dry-run", action="store_true", help="Check the config and print the plan; no merging or evaluation")
    return p.parse_args()


def prepare_config(raw: dict, args: argparse.Namespace, run_dir: Path) -> dict:
    """Fill in defaults and command-line overrides."""
    config = json.loads(json.dumps(raw))
    for section in ("base_models", "merge", "objectives", "bo"):
        if section not in config:
            raise SystemExit(f"Config is missing the '{section}' section")

    models = config["base_models"]
    models.setdefault("tokenizer_source", models["model_a"])
    config["merge"].setdefault("output_root", f"models/merges/{run_dir.name}")

    bo = config["bo"]
    if len(bo.get("ref_point", [])) != len(config["objectives"]):
        raise SystemExit(
            "bo.ref_point needs one value per objective. Score each source model with "
            "eval_models.py and use values slightly below the lowest score (see README)."
        )
    bo.setdefault("include_model_points", True)
    for key, value in (("n_init", args.n_init), ("n_iter", args.n_iter), ("seed", args.seed)):
        if value is not None:
            bo[key] = value

    out_path = Path(bo.get("out_path", run_dir / "mobo.json"))
    if out_path.is_absolute() or out_path.parts[0] != "results":
        raise SystemExit(f"bo.out_path must be a relative path under results/, got {out_path}")
    bo["out_path"] = str(out_path)
    return config


def check_same_experiment(config: dict, saved_path: Path) -> None:
    """A run may be continued with a new budget, but not with new models or objectives."""
    if not saved_path.exists():
        return
    saved = json.loads(saved_path.read_text())
    for section in ("base_models", "merge", "objectives"):
        if saved.get(section) != config[section]:
            raise SystemExit(
                f"'{section}' differs from the run already saved in {saved_path.parent}. "
                "Use a new --name, or delete that folder to start again."
            )


def select_gpu(requested: str | None) -> str:
    return requested or os.environ.get("CUDA_VISIBLE_DEVICES") or "0"


def print_plan(config: dict, three_way: bool, run_dir: Path, gpu: str) -> None:
    bo, merge = config["bo"], config["merge"]
    print(f"[mobo] source models : {'3' if three_way else '2'}")
    for key in ("model_a", "model_b", "model_c", "base_model"):
        if config["base_models"].get(key):
            print(f"[mobo]   {key:<10}: {config['base_models'][key]}")
    print(f"[mobo] strategy      : {merge['strategy']}")
    for param in merge["params"]:
        print(f"[mobo]   {param['name']:<10}: [{param['lower']}, {param['upper']}]")
    for objective, reference in zip(config["objectives"], bo["ref_point"]):
        print(f"[mobo] objective     : {objective['name']} = {objective['task']} / {objective['metric']} (reference {reference})")
    print(f"[mobo] budget        : {bo.get('n_init', 16)} initial + {bo.get('n_iter', 30)} search merges")
    print(f"[mobo] merged models : {merge['output_root']} (deleted after scoring: {merge.get('cleanup_after_eval', True)})")
    print(f"[mobo] results       : {run_dir}")
    print(f"[mobo] GPU           : {gpu}")


def run_search(config_path: Path, three_way: bool, gpu: str) -> dict:
    # bo_multi_objective pins GPU 0 when imported; put the requested GPU back.
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    import bo_multi_objective as base
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu

    if three_way:
        import bo_multi_objective_3way as search
        experiment = search.load_experiment_config(str(config_path))
        runner = search.ThreeWayExperimentRunner(experiment)
    else:
        search = base
        experiment = base.load_experiment_config(str(config_path))
        runner = base.ExperimentRunner(experiment)

    bo = experiment.bo
    bo_config = base.BOConfig(
        dim=runner.space.dim,
        n_init=bo.n_init,
        n_iter=bo.n_iter,
        q=bo.q,
        seed=bo.seed,
        device=bo.device,
        dtype=base.resolve_torch_dtype(bo.dtype),
        ref_point=tuple(bo.ref_point),
        out_path=bo.out_path,
        include_model_points=bo.include_model_points,
        resume_matching_progress=True,   # continue after a change of budget
        target_progress_rows=bo.target_progress_rows,
    )
    return search.run_bo_loop(bo_config, runner)


def write_pareto(results: dict, config: dict, path: Path) -> None:
    params = [p["name"] for p in config["merge"]["params"]]
    objectives = [o["name"] for o in config["objectives"]]
    rows = sorted(results["pareto"], key=lambda item: item["objectives"], reverse=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(params + objectives)
        for item in rows:
            writer.writerow([f"{v:.8f}" for v in item["x"]] + [f"{v:.6f}" for v in item["objectives"]])

    print(f"\n[mobo] hypervolume {results['final_hypervolume']:.5f}; {len(rows)} non-dominated merges:")
    print("  " + "  ".join(f"{name:>12}" for name in params + objectives))
    for item in rows:
        print("  " + "  ".join(f"{v:>12.4f}" for v in item["x"] + item["objectives"]))
    print(f"[mobo] saved to {path}")


def build_merge(config: dict, pareto_path: Path, row: int, out_dir: Path) -> None:
    """Materialise one row of pareto.csv with the run's models and merge settings."""
    from merging import MergeSpec, run_merge

    if not pareto_path.exists():
        raise SystemExit(f"No {pareto_path}; run the search first")
    with pareto_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not 1 <= row <= len(rows):
        raise SystemExit(f"--build must be between 1 and {len(rows)}")
    params = {p["name"]: float(rows[row - 1][p["name"]]) for p in config["merge"]["params"]}

    models = {key: path for key, path in config["base_models"].items()
              if key != "tokenizer_source" and path}
    spec = MergeSpec(
        strategy=config["merge"]["strategy"],
        models=models,
        params=params,
        output_dir=str(out_dir),
        dtype=config["merge"].get("dtype", "float16"),
        tokenizer_source=config["base_models"]["tokenizer_source"],
        reuse_if_exists=False,
        extra=config["merge"].get("extra", {}),
    )
    print(f"[mobo] building row {row}: {params}")
    print(f"[mobo] merged model: {run_merge(spec, verbose=False)}")


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    build_dir = args.out.resolve() if args.out else None
    raw = json.loads(config_path.read_text())
    os.chdir(REPO)   # the search code writes paths relative to the repository

    run_dir = Path("results") / "runs" / (args.name or config_path.stem)
    config = prepare_config(raw, args, run_dir)
    three_way = bool(config["base_models"].get("model_c"))
    gpu = select_gpu(args.gpu)
    check_same_experiment(config, run_dir / "config.json")

    import merging                              # registers the two-model strategies
    import merging.linear_3way, merging.block_linear_3way  # noqa: E401,F401 - three-model ones
    from merging.core import get_strategy
    try:
        get_strategy(config["merge"]["strategy"])
    except KeyError as error:
        raise SystemExit(error.args[0])

    if args.build is not None:
        if args.out is None:
            raise SystemExit("--build needs --out <folder for the merged model>")
        build_merge(config, run_dir / "pareto.csv", args.build, build_dir)
        return

    print_plan(config, three_way, run_dir, gpu)
    if args.dry_run:
        return

    os.environ.setdefault("VLLM_USE_V1", "0")    # as in the paper's launchers
    os.environ.setdefault("TQDM_DISABLE", "1")
    run_dir.mkdir(parents=True, exist_ok=True)
    saved_config = run_dir / "config.json"
    saved_config.write_text(json.dumps(config, indent=2) + "\n")

    results = run_search(saved_config, three_way, gpu)
    write_pareto(results, config, run_dir / "pareto.csv")


if __name__ == "__main__":
    main()
