import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional, Type


def build_request(args: argparse.Namespace, eval_request_cls: Type[Any]):
    gen_kwargs: Dict[str, Any] = {"temperature": args.temperature}
    if args.max_gen_toks is not None:
        gen_kwargs["max_new_tokens"] = args.max_gen_toks

    lm_eval_kwargs: Dict[str, Any] = {}
    if args.limit is not None:
        lm_eval_kwargs["limit"] = args.limit

    return eval_request_cls(
        task=args.task,
        metric=args.metric,
        batch_size=args.batch_size,
        gen_kwargs=gen_kwargs,
        lm_eval_kwargs=lm_eval_kwargs,
        num_fewshot=args.num_fewshot,
        limit=args.limit,
        random_seed=args.seed,
        output_path=args.out_json,
        split=args.split,
        shuffle_samples=args.shuffle_samples,
        sample_seed=args.sample_seed,
        split_ratio=args.split_ratio,
        split_partition=args.split_partition,
        split_seed=args.split_seed,
    )


def parse_json_dict_arg(raw_value: Optional[str], *, arg_name: str) -> Dict[str, Any]:
    if raw_value is None:
        return {}

    payload = raw_value
    if raw_value.startswith("@"):
        payload = Path(raw_value[1:]).read_text(encoding="utf-8")

    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{arg_name} must be valid JSON or @path-to-json") from exc

    if not isinstance(parsed, dict):
        raise ValueError(f"{arg_name} must decode to a JSON object")
    return parsed


def main() -> None:
    ap = argparse.ArgumentParser(description="Run lm_eval on generative benchmarks")
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--task", default="ifeval")
    ap.add_argument("--metric", default="inst_level_strict_acc,none")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--backend", default="vllm", choices=["vllm", "hf", "huggingface"])
    ap.add_argument("--cuda_visible_devices")
    ap.add_argument("--tokenizer_kwargs_json", help="JSON object or @path to JSON file passed to AutoTokenizer")
    ap.add_argument("--model_kwargs_json", help="JSON object or @path to JSON file passed to the model backend")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_gen_toks", type=int)
    ap.add_argument("--out_json", default="results_ifeval.json")
    ap.add_argument("--num_fewshot", type=int, default=0)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--split", help="Dataset split to evaluate (e.g. train, validation, test)")
    ap.add_argument(
        "--shuffle_samples",
        action="store_true",
        help="Shuffle limited evaluation samples using the provided seed",
    )
    ap.add_argument("--sample_seed", type=int, help="Seed to drive sample shuffling (defaults to --seed)")
    ap.add_argument(
        "--split_ratio",
        type=float,
        help="Fraction of documents to select when creating a deterministic subset (0-1)",
    )
    ap.add_argument(
        "--split_partition",
        default="primary",
        choices=["primary", "complement"],
        help="Whether to evaluate the primary subset (first fraction) or its complement",
    )
    ap.add_argument(
        "--split_seed",
        type=int,
        help="Seed used when hashing doc_ids for deterministic splits (defaults to --seed)",
    )
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tokenizer_kwargs = parse_json_dict_arg(args.tokenizer_kwargs_json, arg_name="--tokenizer_kwargs_json")
    model_kwargs = parse_json_dict_arg(args.model_kwargs_json, arg_name="--model_kwargs_json")

    from evaluation import EvalRequest, EvaluationSession

    session = EvaluationSession(
        model_path=args.model_path,
        device=args.device,
        dtype=args.dtype,
        batch_size=args.batch_size,
        backend=args.backend,
        cuda_visible_devices=args.cuda_visible_devices,
        tokenizer_kwargs=tokenizer_kwargs,
        model_kwargs=model_kwargs,
    )
    try:
        request = build_request(args, EvalRequest)
        result = session.evaluate(request)
        print({result.metric_name: result.metric_value})
    finally:
        session.close()


if __name__ == "__main__":
    main()
