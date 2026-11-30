from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import List, Tuple

from .core import MergeSpec, register_strategy, run_subprocess


def _resolve_base_model(spec: MergeSpec) -> str:
    candidates = (
        spec.models.get("base_model"),
        spec.extra.get("base_model"),
    )
    for value in candidates:
        if isinstance(value, str) and value.strip():
            return value
    raise KeyError(
        "tv_linear requires the common fine-tuning base checkpoint via "
        "models['base_model'] or extra['base_model']"
    )


def _expert_entries(spec: MergeSpec) -> List[Tuple[str, str, float]]:
    entries: List[Tuple[str, str, float]] = []
    if not {"model_a", "model_b"}.issubset(spec.models):
        raise KeyError("tv_linear requires 'model_a' and 'model_b' entries in spec.models")

    expert_keys = sorted(
        key
        for key in spec.models
        if key.startswith("model_") and len(key) > len("model_")
    )
    for model_key in expert_keys:
        suffix = model_key.removeprefix("model_")

        model = spec.models[model_key]
        param_name = f"weight_{suffix}"
        try:
            weight = float(spec.params[param_name])
        except KeyError as exc:
            raise KeyError(f"tv_linear expects {param_name!r} in params") from exc
        except (TypeError, ValueError) as exc:
            raise ValueError(f"tv_linear expects numeric {param_name!r}") from exc

        if not math.isfinite(weight) or not 0.0 <= weight <= 1.0:
            raise ValueError(
                f"tv_linear expects {param_name!r} to be in [0, 1], got {weight}"
            )
        entries.append((model_key, model, weight))

    return entries


def _make_tv_linear_yaml(spec: MergeSpec) -> str:
    base_model = _resolve_base_model(spec)
    experts = _expert_entries(spec)
    tokenizer_source = spec.tokenizer_source or experts[0][1]

    lines = [
        "merge_method: task_arithmetic",
        f"dtype: {spec.dtype}",
        f"base_model: {base_model}",
        "tokenizer:",
        f"    source: {tokenizer_source}",
        "models:",
    ]
    for _, model, weight in experts:
        lines.extend(
            [
                f"    - model: {model}",
                "      parameters:",
                f"        weight: {weight:.8f}",
            ]
        )
    lines.extend(
        [
            "parameters:",
            "    normalize: false",
            "    rescale: false",
            "    lambda: 1.00000000",
        ]
    )
    return "\n".join(lines) + "\n"


def _execute_mergekit(spec: MergeSpec, yaml_text: str) -> str:
    out_dir = spec.resolved_output_dir()
    mergekit_bin = spec.extra.get("mergekit_bin", "mergekit-yaml")

    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as fh:
        fh.write(yaml_text)
        yaml_path = Path(fh.name)

    cmd = [
        mergekit_bin,
        str(yaml_path),
        str(out_dir),
        "--random-seed",
        "42",
        "--cuda",
        "--read-to-gpu",
        "--quiet",
        "--low-cpu-memory",
        "--async-write",
        "--write-threads",
        "4",
        "--out-shard-size",
        "15B",
    ]
    print(f"[mergekit] {' '.join(cmd)}")
    try:
        run_subprocess(cmd)
    finally:
        yaml_path.unlink(missing_ok=True)

    print(f"[mergekit] wrote merged model -> {out_dir}")
    return str(out_dir)


def tv_linear_merge(spec: MergeSpec) -> str:
    yaml_text = _make_tv_linear_yaml(spec)
    return _execute_mergekit(spec, yaml_text)


register_strategy("tv_linear", tv_linear_merge)
