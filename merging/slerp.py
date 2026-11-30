from __future__ import annotations

import tempfile
from pathlib import Path

from .core import MergeSpec, register_strategy, run_subprocess


def _same_model_ref(lhs: str, rhs: str) -> bool:
    return (
        Path(lhs).expanduser().resolve(strict=False)
        == Path(rhs).expanduser().resolve(strict=False)
    )


def _resolve_base_model(spec: MergeSpec, *, model_a: str, model_b: str) -> str:
    """Pick the base model for SLERP, honoring optional overrides."""

    candidates = (
        spec.extra.get("slerp_base_model"),
        spec.extra.get("base_model"),
        spec.models.get("base_model"),
    )
    for value in candidates:
        if not isinstance(value, str):
            continue
        override = value.strip()
        if not override:
            continue

        normalized = override.lower()
        if normalized in {"model_a", "a"}:
            return model_a
        if normalized in {"model_b", "b"}:
            return model_b
        if _same_model_ref(override, model_a):
            return model_a
        if _same_model_ref(override, model_b):
            return model_b
        raise ValueError(
            "slerp base_model must resolve to model_a or model_b; "
            f"got third model path: {override}"
        )

    # Default to the first expert to match mergekit's expectation that t=0
    # returns the base model.
    return model_a


def _make_slerp_yaml(spec: MergeSpec) -> str:
    try:
        model_a = spec.models["model_a"]
        model_b = spec.models["model_b"]
    except KeyError as exc:
        raise KeyError(
            "slerp merge requires 'model_a' and 'model_b' entries in spec.models"
        ) from exc

    try:
        t = float(spec.params["t"])
    except KeyError as exc:
        raise KeyError("slerp merge expects 't' in params") from exc

    base_model = _resolve_base_model(spec, model_a=model_a, model_b=model_b)
    tokenizer_source = spec.tokenizer_source or base_model
    dtype = spec.dtype

    yaml = (
        f"merge_method: slerp\n"
        f"dtype: {dtype}\n"
        f"base_model: {base_model}\n"
        f"tokenizer:\n"
        f"    source: {tokenizer_source}\n"
        f"models:\n"
        f"    - model: {model_a}\n"
        f"    - model: {model_b}\n"
        f"parameters:\n"
        f"    t: {t:.8f}\n"
    )
    return yaml


def _execute_mergekit(spec: MergeSpec, yaml_text: str) -> str:
    out_dir = spec.resolved_output_dir()
    mergekit_bin = spec.extra.get("mergekit_bin", "mergekit-yaml")

    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as fh:
        fh.write(yaml_text)
        yaml_path = Path(fh.name)

    cmd = [mergekit_bin, str(yaml_path), str(out_dir), "--random-seed", "42", "--quiet", "--num-threads", "4","--async-write", "--write-threads", "8", "--out-shard-size", "10B"]
    print(f"[mergekit] {' '.join(cmd)}")
    try:
        run_subprocess(cmd)
    finally:
        yaml_path.unlink(missing_ok=True)

    print(f"[mergekit] wrote merged model -> {out_dir}")
    return str(out_dir)


def slerp_merge(spec: MergeSpec) -> str:
    yaml_text = _make_slerp_yaml(spec)
    return _execute_mergekit(spec, yaml_text)


register_strategy("slerp", slerp_merge)
