from __future__ import annotations

import argparse
from typing import Dict

import merging.linear_3way  # noqa: F401 - register optional 3-way linear strategy
from merging import MergeSpec, run_merge

THREE_WAY_STRATEGIES = {"linear_3way", "ties_3way"}
BASE_MODEL_STRATEGIES = {"ties", "ties_3way", "tv_linear"}


def parse_params(args: argparse.Namespace) -> Dict[str, float | str]:
    params: Dict[str, float | str] = {}
    if args.param:
        for item in args.param:
            if "=" not in item:
                raise ValueError(f"--param expects name=value, got {item!r}")
            name, value = item.split("=", maxsplit=1)
            name = name.strip()
            value = value.strip()
            if not name:
                raise ValueError(f"Invalid parameter name in {item!r}")
            try:
                params[name] = float(value)
            except ValueError:
                params[name] = value

    if args.alpha is not None:
        params.setdefault("alpha", float(args.alpha))

    if args.strategy == "ties":
        params.setdefault("weight_a", 0.5)
        params.setdefault("density_a", 0.5)
        params.setdefault("density_b", 0.5)
        params.setdefault("lambda", 0.9)

    if args.strategy == "ties_3way":
        params.setdefault("weight_a", 1.0 / 3.0)
        params.setdefault("weight_b", 1.0 / 3.0)
        params.setdefault("density_a", 0.5)
        params.setdefault("density_b", 0.5)
        params.setdefault("density_c", 0.5)
        params.setdefault("lambda", 0.9)

    return params


def validate_three_way_params(strategy: str, params: Dict[str, float | str]) -> None:
    if strategy not in THREE_WAY_STRATEGIES:
        return

    missing = sorted({"weight_a", "weight_b"} - set(params))
    if missing:
        raise ValueError(
            f"{strategy} requires --param weight_a=... and --param weight_b=...; "
            f"missing {missing}"
        )

    try:
        weight_a = float(params["weight_a"])
        weight_b = float(params["weight_b"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{strategy} requires numeric weight_a and weight_b") from exc

    if weight_a < 0.0 or weight_b < 0.0 or weight_a + weight_b > 1.0:
        raise ValueError(
            f"{strategy} requires weight_a >= 0, weight_b >= 0, and "
            f"weight_a + weight_b <= 1; got {weight_a} + {weight_b}"
        )


def build_models(args: argparse.Namespace) -> Dict[str, str]:
    models: Dict[str, str] = {
        "model_a": args.model_a,
        "model_b": args.model_b,
    }

    if args.strategy in THREE_WAY_STRATEGIES:
        if not args.model_c:
            raise ValueError(f"{args.strategy} requires --model_c")
        models["model_c"] = args.model_c
    elif args.strategy == "tv_linear" and args.model_c:
        models["model_c"] = args.model_c

    if args.base_model and args.strategy in BASE_MODEL_STRATEGIES:
        models["base_model"] = args.base_model

    return models


def main() -> None:
    ap = argparse.ArgumentParser(description="Run a model merge via mergekit")
    ap.add_argument(
        "--model_a",
        default="models/qwen3_4B/instruct2507",
        help="Local path for expert A",
    )
    ap.add_argument(
        "--model_b",
        default="models/qwen3_4B/math",
        help="Local path for expert B",
    )
    ap.add_argument(
        "--model_c",
        default=None,
        help="Local path for expert C. Required for *_3way; optional for tv_linear.",
    )
    ap.add_argument(
        "--base_model",
        default=None,
        help=(
            "Base model path. Required for ties and tv_linear; "
            "for slerp, use model_a/model_b or omit it to default to model_a."
        ),
    )
    ap.add_argument(
        "--out_dir",
        default="./models/qwen3_4B/merges/test_ties",
        help="Directory for merged model",
    )
    ap.add_argument(
        "--strategy",
        default="ties",
        help="Merge strategy to use (default: ties)",
    )
    ap.add_argument(
        "--alpha",
        type=float,
        help="Weight for model A (convenience shortcut for --param alpha=...)",
    )
    ap.add_argument(
        "--param",
        action="append",
        help="Additional strategy parameter as name=value (can be repeated)",
    )
    ap.add_argument("--dtype", default="float16", help="dtype passed to mergekit config")
    ap.add_argument(
        "--tokenizer_source",
        default="models/qwen3_4B/instruct2507",
        help="Tokenizer source override for mergekit",
    )
    ap.add_argument(
        "--mergekit_bin",
        default="mergekit-yaml",
        help="mergekit executable name (default: mergekit-yaml)",
    )
    ap.add_argument(
        "--no_reuse",
        action="store_true",
        help="Always rerun merge even if output directory contains files",
    )

    args = ap.parse_args()
    params = parse_params(args)
    validate_three_way_params(args.strategy, params)
    models = build_models(args)

    extra = {"mergekit_bin": args.mergekit_bin}
    if args.base_model:
        extra["base_model"] = args.base_model

    spec = MergeSpec(
        strategy=args.strategy,
        models=models,
        params=params,
        output_dir=args.out_dir,
        dtype=args.dtype,
        tokenizer_source=args.tokenizer_source,
        reuse_if_exists=not args.no_reuse,
        extra=extra,
    )
    merged_path = run_merge(spec)
    print(f"[merge] merged model available at: {merged_path}")


if __name__ == "__main__":
    main()
