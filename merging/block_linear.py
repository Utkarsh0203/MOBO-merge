from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, List

from .core import MergeSpec, register_strategy, run_subprocess


def _make_linear_yaml(spec: MergeSpec) -> str:
    try:
        model_a = spec.models["model_a"]
        model_b = spec.models["model_b"]
    except KeyError as exc:
        raise KeyError("linear merge requires 'model_a' and 'model_b' entries in spec.models") from exc

    try:
        alpha = float(spec.params["alpha"])
    except KeyError as exc:
        raise KeyError("linear merge expects 'alpha' in params") from exc

    tokenizer_source = spec.tokenizer_source or model_b
    dtype = spec.dtype

    yaml = (
        f"merge_method: linear\n"
        f"dtype: {dtype}\n"
        f"tokenizer:\n"
        f"    source: {tokenizer_source}\n"
        f"models:\n"
        f"    - model: {model_a}\n"
        f"      parameters:\n"
        f"        weight: {alpha:.8f}\n"
        f"    - model: {model_b}\n"
        f"      parameters:\n"
        f"        weight: {1.0 - alpha:.8f}\n"
    )
    return yaml


def _collect_block_alphas(params: dict) -> List[float]:
    # Option A: explicit alphas list
    if "alphas" in params:
        alphas = params["alphas"]
        if not isinstance(alphas, (list, tuple)) or not alphas:
            raise ValueError("'alphas' must be a non-empty list")
        return [float(a) for a in alphas]

    # Option B: alpha_0, alpha_1, ...
    # collect keys alpha_0..alpha_N in index order
    idx = 0
    alphas = []
    while True:
        key = f"alpha_{idx}"
        if key not in params:
            break
        alphas.append(float(params[key]))
        idx += 1

    if not alphas:
        raise KeyError("block_linear expects either 'alphas' list or 'alpha_0, alpha_1, ...' in params")

    return alphas


def _make_block_linear_yaml(spec: MergeSpec) -> str:
    try:
        model_a = spec.models["model_a"]
        model_b = spec.models["model_b"]
    except KeyError as exc:
        raise KeyError("block_linear merge requires 'model_a' and 'model_b' entries in spec.models") from exc

    alphas = _collect_block_alphas(spec.params)
    total_layers = int(
        spec.params.get(
            "total_layers",
            spec.extra.get("total_layers", 40),
        )
    )

    if total_layers <= 0:
        raise ValueError("'total_layers' must be a positive integer")

    num_blocks = len(alphas)
    if num_blocks <= 0:
        raise ValueError("At least one block alpha is required")

    # equal-size blocks; last block takes the remainder
    block_size = total_layers // num_blocks

    dtype = spec.dtype
    tokenizer_source = spec.tokenizer_source or model_b

    lines = []
    lines.append("merge_method: linear")
    lines.append(f"dtype: {dtype}")
    lines.append("tokenizer:")
    lines.append(f"    source: {tokenizer_source}")
    lines.append("slices:")

    for i, a in enumerate(alphas):
        start = i * block_size
        end = (i + 1) * block_size if i < num_blocks - 1 else total_layers
        # safety: avoid empty ranges on odd divisions
        if end <= start:
            end = start + 1
        lines += [
            "  - sources:",
            f"      - model: {model_a}",
            f"        layer_range: [{start}, {end}]",
            "        parameters:",
            f"          weight: {float(a):.8f}",
            f"      - model: {model_b}",
            f"        layer_range: [{start}, {end}]",
            "        parameters:",
            f"          weight: {float(1.0 - a):.8f}",
        ]

    return "\n".join(lines) + "\n"


def _execute_mergekit(spec: MergeSpec, yaml_text: str) -> str:
    out_dir = spec.resolved_output_dir()
    mergekit_bin = spec.extra.get("mergekit_bin", "mergekit-yaml")

    # Write config to temp file for mergekit consumption
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as fh:
        fh.write(yaml_text)
        yaml_path = Path(fh.name)

    cmd = [mergekit_bin, str(yaml_path), str(out_dir), "--random-seed", "42", "--quiet", "--num-threads", "8"]
    # Optional CUDA toggle via spec.extra
    if spec.extra.get("cuda"):
        cmd.append("--cuda")

    print(f"[mergekit] {' '.join(cmd)}")
    try:
        run_subprocess(cmd)
    finally:
        yaml_path.unlink(missing_ok=True)

    print(f"[mergekit] wrote merged model -> {out_dir}")
    return str(out_dir)


def linear_merge(spec: MergeSpec) -> str:
    yaml_text = _make_linear_yaml(spec)
    return _execute_mergekit(spec, yaml_text)


def block_linear_merge(spec: MergeSpec) -> str:
    """
    Usage patterns (params):
      - 'alphas': [0.2, 0.4, 0.6, 0.8], 'total_layers': 40
        (creates 4 blocks of ~10 layers each)
      - or alpha_0=..., alpha_1=..., alpha_2=..., alpha_3=..., total_layers=40
    """
    yaml_text = _make_block_linear_yaml(spec)
    return _execute_mergekit(spec, yaml_text)


# register_strategy("linear", linear_merge)
register_strategy("block_linear", block_linear_merge)
