from __future__ import annotations

from typing import List, Tuple

from .core import MergeSpec, register_strategy
from .linear_3way import _execute_mergekit


BLOCK_LINEAR_3WAY_COUNTS = {
    "block_linear_2x_3way": 2,
    "block_linear_4x_3way": 4,
    "block_linear_6x_3way": 6,
    "block_linear_8x_3way": 8,
}


def _get_required_model(spec: MergeSpec, key: str) -> str:
    try:
        return spec.models[key]
    except KeyError as exc:
        raise KeyError(f"{spec.strategy} merge requires {key!r} entry in spec.models") from exc


def _get_unit_weight(spec: MergeSpec, name: str) -> float:
    try:
        value = float(spec.params[name])
    except KeyError as exc:
        raise KeyError(f"{spec.strategy} merge expects {name!r} in params") from exc

    tolerance = 1e-12
    if value < -tolerance or value > 1.0 + tolerance:
        raise ValueError(f"{spec.strategy} expects {name!r} to be in [0, 1], got {value}")
    return min(max(value, 0.0), 1.0)


def _block_weights(spec: MergeSpec, idx: int) -> Tuple[float, float, float]:
    weight_a = _get_unit_weight(spec, f"weight_a_{idx}")
    weight_b = _get_unit_weight(spec, f"weight_b_{idx}")
    tolerance = 1e-12
    if weight_a + weight_b > 1.0 + tolerance:
        raise ValueError(
            f"{spec.strategy} expects weight_a_{idx} + weight_b_{idx} <= 1; "
            f"got weight_a_{idx}={weight_a}, weight_b_{idx}={weight_b}"
        )
    weight_c = 1.0 - weight_a - weight_b
    return weight_a, weight_b, max(weight_c, 0.0)


def _collect_block_weights(spec: MergeSpec) -> List[Tuple[float, float, float]]:
    try:
        num_blocks = BLOCK_LINEAR_3WAY_COUNTS[spec.strategy]
    except KeyError as exc:
        known = ", ".join(sorted(BLOCK_LINEAR_3WAY_COUNTS))
        raise ValueError(f"Unknown block linear 3-way strategy {spec.strategy!r}; known: {known}") from exc
    return [_block_weights(spec, idx) for idx in range(num_blocks)]


def _make_block_linear_3way_yaml(spec: MergeSpec) -> str:
    model_a = _get_required_model(spec, "model_a")
    model_b = _get_required_model(spec, "model_b")
    model_c = _get_required_model(spec, "model_c")
    weights = _collect_block_weights(spec)

    total_layers = int(
        spec.params.get(
            "total_layers",
            spec.extra.get("total_layers", 40),
        )
    )
    if total_layers <= 0:
        raise ValueError("'total_layers' must be a positive integer")

    num_blocks = len(weights)
    block_size = total_layers // num_blocks
    tokenizer_source = spec.tokenizer_source or model_b

    lines = [
        "merge_method: linear",
        f"dtype: {spec.dtype}",
        "tokenizer:",
        f"    source: {tokenizer_source}",
        "slices:",
    ]

    for idx, (weight_a, weight_b, weight_c) in enumerate(weights):
        start = idx * block_size
        end = (idx + 1) * block_size if idx < num_blocks - 1 else total_layers
        if end <= start:
            end = start + 1
        lines += [
            "  - sources:",
            f"      - model: {model_a}",
            f"        layer_range: [{start}, {end}]",
            "        parameters:",
            f"          weight: {weight_a:.8f}",
            f"      - model: {model_b}",
            f"        layer_range: [{start}, {end}]",
            "        parameters:",
            f"          weight: {weight_b:.8f}",
            f"      - model: {model_c}",
            f"        layer_range: [{start}, {end}]",
            "        parameters:",
            f"          weight: {weight_c:.8f}",
        ]

    yaml = "\n".join(lines) + "\n"
    print(yaml)
    return yaml


def block_linear_3way_merge(spec: MergeSpec) -> str:
    yaml_text = _make_block_linear_3way_yaml(spec)
    return _execute_mergekit(spec, yaml_text)


for _strategy_name in BLOCK_LINEAR_3WAY_COUNTS:
    register_strategy(_strategy_name, block_linear_3way_merge)
