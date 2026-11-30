from __future__ import annotations

import tempfile
from pathlib import Path
from typing import List

from .core import MergeSpec, register_strategy, run_subprocess
from .slerp import _resolve_base_model


def _collect_block_ts(params: dict) -> List[float]:
    # Option A: explicit list
    if "ts" in params:
        ts = params["ts"]
        if not isinstance(ts, (list, tuple)) or not ts:
            raise ValueError("'ts' must be a non-empty list")
        return [float(t) for t in ts]
    if "alphas" in params:
        alphas = params["alphas"]
        if not isinstance(alphas, (list, tuple)) or not alphas:
            raise ValueError("'alphas' must be a non-empty list")
        return [float(a) for a in alphas]

    # Option B: t_0 / alpha_0 ... style keys
    idx = 0
    ts = []
    while True:
        t_key = f"t_{idx}"
        alpha_key = f"alpha_{idx}"
        if t_key in params:
            ts.append(float(params[t_key]))
        elif alpha_key in params:
            ts.append(float(params[alpha_key]))
        else:
            break
        idx += 1

    if not ts:
        raise KeyError("block_slerp expects either 'ts'/'alphas' list or 't_0/alpha_0, t_1/alpha_1, ...' in params")

    return ts


def _make_block_slerp_yaml(spec: MergeSpec) -> str:
    try:
        model_a = spec.models["model_a"]
        model_b = spec.models["model_b"]
    except KeyError as exc:
        raise KeyError("block_slerp merge requires 'model_a' and 'model_b' entries in spec.models") from exc

    ts = _collect_block_ts(spec.params)
    total_layers = int(spec.params.get("total_layers", 40))  # default 40 if not provided

    if total_layers <= 0:
        raise ValueError("'total_layers' must be a positive integer")

    num_blocks = len(ts)
    if num_blocks <= 0:
        raise ValueError("At least one block t/alpha is required")

    # equal-size blocks; last block takes the remainder
    block_size = total_layers // num_blocks

    dtype = spec.dtype
    base_model = _resolve_base_model(spec, model_a=model_a, model_b=model_b)
    tokenizer_source = spec.tokenizer_source or base_model

    lines = []
    lines.append("merge_method: slerp")
    lines.append(f"dtype: {dtype}")
    lines.append(f"base_model: {base_model}")
    lines.append("tokenizer:")
    lines.append(f"    source: {tokenizer_source}")
    lines.append("slices:")

    for i, t in enumerate(ts):
        start = i * block_size
        end = (i + 1) * block_size if i < num_blocks - 1 else total_layers
        # safety: avoid empty ranges on odd divisions
        if end <= start:
            end = start + 1
        lines += [
            "  - sources:",
            f"      - model: {model_a}",
            f"        layer_range: [{start}, {end}]",
            f"      - model: {model_b}",
            f"        layer_range: [{start}, {end}]",
            "    parameters:",
            f"      t: {float(t):.8f}",
        ]

    return "\n".join(lines) + "\n"


def _execute_mergekit(spec: MergeSpec, yaml_text: str) -> str:
    out_dir = spec.resolved_output_dir()
    mergekit_bin = spec.extra.get("mergekit_bin", "mergekit-yaml")

    # Write config to temp file for mergekit consumption
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as fh:
        fh.write(yaml_text)
        yaml_path = Path(fh.name)

    cmd = [mergekit_bin, str(yaml_path), str(out_dir), "--random-seed", "42", "--quiet"]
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


def block_slerp_merge(spec: MergeSpec) -> str:
    """
    Usage patterns (params):
      - 'ts'/'alphas': [0.2, 0.4, 0.6, 0.8], 'total_layers': 40
        (creates 4 blocks of ~10 layers each)
      - or t_0/alpha_0=..., t_1/alpha_1=..., total_layers=40
    """
    yaml_text = _make_block_slerp_yaml(spec)
    return _execute_mergekit(spec, yaml_text)


register_strategy("block_slerp", block_slerp_merge)
