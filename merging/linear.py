from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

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


def _execute_mergekit(spec: MergeSpec, yaml_text: str) -> str:
    out_dir = spec.resolved_output_dir()
    mergekit_bin = spec.extra.get("mergekit_bin", "mergekit-yaml")

    # Write config to temp file for mergekit consumption
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as fh:
        fh.write(yaml_text)
        yaml_path = Path(fh.name)

    cmd = [mergekit_bin, str(yaml_path), str(out_dir), "--random-seed", "42", "--quiet", "--num-threads", "8","--async-write", "--write-threads", "4", "--out-shard-size", "10B"]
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


register_strategy("linear", linear_merge)
