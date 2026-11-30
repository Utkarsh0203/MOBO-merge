from __future__ import annotations

from .core import MergeSpec, register_strategy
from .ties import (
    _execute_mergekit,
    _get_required_model,
    _get_required_param,
    _normalize_bool,
    _resolve_base_model,
)


def _get_unit_param(spec: MergeSpec, name: str) -> float:
    value = _get_required_param(spec, name)
    tolerance = 1e-12
    if value < -tolerance or value > 1.0 + tolerance:
        raise ValueError(f"ties_3way expects '{name}' to be in [0, 1], got {value}")
    return min(max(value, 0.0), 1.0)


def _simplex_weights(spec: MergeSpec) -> tuple[float, float, float]:
    weight_a = _get_unit_param(spec, "weight_a")
    weight_b = _get_unit_param(spec, "weight_b")
    tolerance = 1e-12
    if weight_a + weight_b > 1.0 + tolerance:
        raise ValueError(
            "ties_3way expects weight_a + weight_b <= 1; "
            f"got weight_a={weight_a}, weight_b={weight_b}"
        )
    weight_c = 1.0 - weight_a - weight_b
    return weight_a, weight_b, max(weight_c, 0.0)


def _make_ties_3way_yaml(spec: MergeSpec) -> str:
    model_a = _get_required_model(spec, "model_a")
    model_b = _get_required_model(spec, "model_b")
    model_c = _get_required_model(spec, "model_c")

    base_model = _resolve_base_model(spec)
    tokenizer_source = spec.tokenizer_source or model_b
    dtype = spec.dtype

    weight_a, weight_b, weight_c = _simplex_weights(spec)
    density_a = _get_required_param(spec, "density_a")
    density_b = _get_required_param(spec, "density_b")
    density_c = _get_required_param(spec, "density_c")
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
        f"        weight: {weight_b:.8f}\n"
        f"        density: {density_b:.8f}\n"
        f"    - model: {model_c}\n"
        f"      parameters:\n"
        f"        weight: {weight_c:.8f}\n"
        f"        density: {density_c:.8f}\n"
        f"parameters:\n"
        f"    lambda: {lambda_value:.8f}\n"
        f"    normalize: {'true' if normalize else 'false'}\n"
        f"    int8_mask: {'true' if int8_mask else 'false'}\n"
    )
    print(yaml)
    return yaml


def ties_3way_merge(spec: MergeSpec) -> str:
    yaml_text = _make_ties_3way_yaml(spec)
    return _execute_mergekit(spec, yaml_text)


register_strategy("ties_3way", ties_3way_merge)
