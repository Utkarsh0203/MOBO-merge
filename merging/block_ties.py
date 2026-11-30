from __future__ import annotations

import tempfile
from pathlib import Path
from typing import List, Sequence

from .core import MergeSpec, register_strategy, run_subprocess
from .ties import _get_required_model, _normalize_bool, _resolve_base_model


def _collect_block_values(
    params: dict,
    *,
    list_keys: Sequence[str],
    prefix: str,
) -> List[float] | None:
    for key in list_keys:
        if key in params:
            values = params[key]
            if not isinstance(values, (list, tuple)) or not values:
                raise ValueError(f"'{key}' must be a non-empty list")
            return [float(v) for v in values]

    idx = 0
    values: List[float] = []
    while True:
        key = f"{prefix}_{idx}"
        if key not in params:
            break
        values.append(float(params[key]))
        idx += 1

    if not values:
        return None
    return values


def _broadcast_or_validate(values: List[float], num_blocks: int, label: str) -> List[float]:
    if len(values) == num_blocks:
        return values
    if len(values) == 1 and num_blocks > 1:
        return [values[0]] * num_blocks
    raise ValueError(f"block_ties expects '{label}' length to be 1 or match number of blocks ({num_blocks})")


def _collect_required_block_values(
    params: dict,
    *,
    list_keys: Sequence[str],
    prefix: str,
    label: str,
) -> List[float]:
    values = _collect_block_values(params, list_keys=list_keys, prefix=prefix)
    if not values:
        list_hint = "/".join(list_keys)
        raise KeyError(
            f"block_ties expects either '{list_hint}' list or '{prefix}_0, {prefix}_1, ...' in params for {label}"
        )
    return values


def _make_block_ties_yaml(spec: MergeSpec) -> str:
    model_a = _get_required_model(spec, "model_a")
    model_b = _get_required_model(spec, "model_b")

    base_model = _resolve_base_model(spec)

    weights = _collect_required_block_values(
        spec.params,
        list_keys=("weights_a", "weight_as"),
        prefix="weight_a",
        label="weight_a",
    )
    total_layers = int(spec.params.get("total_layers", 40))

    if total_layers <= 0:
        raise ValueError("'total_layers' must be a positive integer")

    num_blocks = len(weights)
    if num_blocks <= 0:
        raise ValueError("At least one block weight is required")

    density_a = _collect_required_block_values(
        spec.params,
        list_keys=("densities_a", "density_as"),
        prefix="density_a",
        label="density_a",
    )
    density_a = _broadcast_or_validate(density_a, num_blocks, "density_a")

    density_b = _collect_required_block_values(
        spec.params,
        list_keys=("densities_b", "density_bs"),
        prefix="density_b",
        label="density_b",
    )
    density_b = _broadcast_or_validate(density_b, num_blocks, "density_b")

    lambda_values = _collect_required_block_values(
        spec.params,
        list_keys=("lambdas",),
        prefix="lambda",
        label="lambda",
    )
    lambda_values = _broadcast_or_validate(lambda_values, num_blocks, "lambda")

    normalize = _normalize_bool(spec.extra.get("ties_normalize"), default=True)
    int8_mask = _normalize_bool(spec.extra.get("ties_int8_mask"), default=True)

    tokenizer_source = spec.tokenizer_source or model_b
    dtype = spec.dtype

    block_size = total_layers // num_blocks

    lines: List[str] = []
    lines.append("merge_method: ties")
    lines.append(f"dtype: {dtype}")
    lines.append(f"base_model: {base_model}")
    lines.append("tokenizer:")
    lines.append(f"    source: {tokenizer_source}")
    lines.append("slices:")

    include_base_in_sources = base_model not in {model_a, model_b}

    for i, weight in enumerate(weights):
        start = i * block_size
        end = (i + 1) * block_size if i < num_blocks - 1 else total_layers
        if end <= start:
            end = start + 1
        lines += [
            "  - sources:",
            f"      - model: {model_a}",
            f"        layer_range: [{start}, {end}]",
            "        parameters:",
            f"          weight: {float(weight):.8f}",
            f"          density: {float(density_a[i]):.8f}",
            f"      - model: {model_b}",
            f"        layer_range: [{start}, {end}]",
            "        parameters:",
            f"          weight: {float(1.0 - weight):.8f}",
            f"          density: {float(density_b[i]):.8f}",
        ]
        if include_base_in_sources:
            lines += [
                f"      - model: {base_model}",
                f"        layer_range: [{start}, {end}]",
            ]
        lines += [
            "    parameters:",
            f"      lambda: {float(lambda_values[i]):.8f}",
        ]

    lines.append("parameters:")
    lines.append(f"    normalize: {'true' if normalize else 'false'}")
    lines.append(f"    int8_mask: {'true' if int8_mask else 'false'}")

    return "\n".join(lines) + "\n"


def _execute_mergekit(spec: MergeSpec, yaml_text: str) -> str:
    out_dir = spec.resolved_output_dir()
    mergekit_bin = spec.extra.get("mergekit_bin", "mergekit-yaml")

    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as fh:
        fh.write(yaml_text)
        yaml_path = Path(fh.name)

    cmd = [mergekit_bin, str(yaml_path), str(out_dir), "--random-seed", "42", "--cuda", "--read-to-gpu", "--quiet"]
    print(f"[mergekit] {' '.join(cmd)}")
    try:
        run_subprocess(cmd)
    finally:
        yaml_path.unlink(missing_ok=True)

    print(f"[mergekit] wrote merged model -> {out_dir}")
    return str(out_dir)


def block_ties_merge(spec: MergeSpec) -> str:
    """
    Usage patterns (params):
      - weights_a/densities_a/densities_b/lambdas lists, 'total_layers': 40
      - or weight_a_0..., density_a_0..., density_b_0..., lambda_0...
    """
    yaml_text = _make_block_ties_yaml(spec)
    return _execute_mergekit(spec, yaml_text)


register_strategy("block_ties", block_ties_merge)
