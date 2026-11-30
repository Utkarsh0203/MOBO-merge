from __future__ import annotations

import tempfile
from pathlib import Path

from .core import MergeSpec, register_strategy, run_subprocess


def _get_required_model(spec: MergeSpec, key: str) -> str:
    try:
        return spec.models[key]
    except KeyError as exc:
        raise KeyError(f"ties merge requires '{key}' entry in spec.models") from exc


def _resolve_base_model(spec: MergeSpec) -> str:
    candidates = (
        spec.models.get("base_model"),
        spec.extra.get("ties_base_model"),
        spec.extra.get("base_model"),
    )
    for value in candidates:
        if isinstance(value, str) and value.strip():
            return value
    raise KeyError(
        "ties merge requires a 'base_model' entry via models['base_model'] "
        "or extra['base_model']"
    )


def _get_required_param(spec: MergeSpec, name: str) -> float:
    try:
        return float(spec.params[name])
    except KeyError as exc:
        raise KeyError(f"ties merge expects '{name}' in params") from exc


def _make_ties_yaml(spec: MergeSpec) -> str:
    model_a = _get_required_model(spec, "model_a")
    model_b = _get_required_model(spec, "model_b")

    base_model = _resolve_base_model(spec)

    tokenizer_source = spec.tokenizer_source or model_b
    dtype = spec.dtype

    weight_a = _get_required_param(spec, "weight_a")
    density_a = _get_required_param(spec, "density_a")
    density_b = _get_required_param(spec, "density_b")
    lambda_value = _get_required_param(spec, "lambda")

    normalize = _normalize_bool(spec.extra.get("ties_normalize"), default=True)
    int8_mask = _normalize_bool(spec.extra.get("ties_int8_mask"), default=True)

    yaml = (
        f"merge_method: ties\n"
        f"dtype: {dtype}\n"
        f"base_model: {base_model}\n"
        f"tokenizer:\n"
        f"    source: {tokenizer_source}\n"
        f"models:\n"
        f"    - model: {model_a}\n"
        f"      parameters:\n"
        f"        weight: {weight_a:.8f}\n"
        f"        density: {density_a:.8f}\n"
        f"    - model: {model_b}\n"
        f"      parameters:\n"
        f"        weight: {1 - weight_a:.8f}\n"
        f"        density: {density_b:.8f}\n"
        f"parameters:\n"
        f"    lambda: {lambda_value:.8f}\n"
        f"    normalize: {'true' if normalize else 'false'}\n"
        f"    int8_mask: {'true' if int8_mask else 'false'}\n"
    )
    print(yaml)
    return yaml


def _normalize_bool(value: object, *, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "y"}:
            return True
        if lowered in {"false", "0", "no", "n"}:
            return False
    return bool(value)


def _execute_mergekit(spec: MergeSpec, yaml_text: str) -> str:
    out_dir = spec.resolved_output_dir()
    mergekit_bin = spec.extra.get("mergekit_bin", "mergekit-yaml")

    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as fh:
        fh.write(yaml_text)
        yaml_path = Path(fh.name)

    cmd = [mergekit_bin, str(yaml_path), str(out_dir), "--random-seed", "42", "--cuda", "--read-to-gpu", "--quiet", "--low-cpu-memory", "--async-write", "--write-threads", "4", "--out-shard-size", "15B"]
    print(f"[mergekit] {' '.join(cmd)}")
    try:
        run_subprocess(cmd)
    finally:
        yaml_path.unlink(missing_ok=True)

    print(f"[mergekit] wrote merged model -> {out_dir}")
    return str(out_dir)


def ties_merge(spec: MergeSpec) -> str:
    yaml_text = _make_ties_yaml(spec)
    return _execute_mergekit(spec, yaml_text)


register_strategy("ties", ties_merge)
