from __future__ import annotations

import tempfile
from pathlib import Path

from .core import MergeSpec, register_strategy, run_subprocess


def _get_required_model(spec: MergeSpec, key: str) -> str:
    try:
        return spec.models[key]
    except KeyError as exc:
        raise KeyError(f"linear_3way merge requires {key!r} entry in spec.models") from exc


def _get_unit_weight(spec: MergeSpec, name: str) -> float:
    try:
        value = float(spec.params[name])
    except KeyError as exc:
        raise KeyError(f"linear_3way merge expects {name!r} in params") from exc

    tolerance = 1e-12
    if value < -tolerance or value > 1.0 + tolerance:
        raise ValueError(f"linear_3way expects {name!r} to be in [0, 1], got {value}")
    return min(max(value, 0.0), 1.0)


def _simplex_weights(spec: MergeSpec) -> tuple[float, float, float]:
    weight_a = _get_unit_weight(spec, "weight_a")
    weight_b = _get_unit_weight(spec, "weight_b")
    tolerance = 1e-12
    if weight_a + weight_b > 1.0 + tolerance:
        raise ValueError(
            "linear_3way expects weight_a + weight_b <= 1; "
            f"got weight_a={weight_a}, weight_b={weight_b}"
        )
    weight_c = 1.0 - weight_a - weight_b
    return weight_a, weight_b, max(weight_c, 0.0)


def _make_linear_3way_yaml(spec: MergeSpec) -> str:
    model_a = _get_required_model(spec, "model_a")
    model_b = _get_required_model(spec, "model_b")
    model_c = _get_required_model(spec, "model_c")

    weight_a, weight_b, weight_c = _simplex_weights(spec)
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
        f"        weight: {weight_a:.8f}\n"
        f"    - model: {model_b}\n"
        f"      parameters:\n"
        f"        weight: {weight_b:.8f}\n"
        f"    - model: {model_c}\n"
        f"      parameters:\n"
        f"        weight: {weight_c:.8f}\n"
    )
    print(yaml)
    return yaml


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
        "--quiet",
        "--num-threads",
        "8",
        "--async-write",
        "--write-threads",
        "4",
        "--out-shard-size",
        "10B",
    ]
    print(f"[mergekit] {chr(32).join(cmd)}")
    try:
        run_subprocess(cmd)
    finally:
        yaml_path.unlink(missing_ok=True)

    print(f"[mergekit] wrote merged model -> {out_dir}")
    return str(out_dir)


def linear_3way_merge(spec: MergeSpec) -> str:
    yaml_text = _make_linear_3way_yaml(spec)
    return _execute_mergekit(spec, yaml_text)


register_strategy("linear_3way", linear_3way_merge)
