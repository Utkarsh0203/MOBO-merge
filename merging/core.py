from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict


class MergeStrategyError(RuntimeError):
    """Raised when merge strategy execution fails."""


@dataclass(frozen=True)
class MergeSpec:
    """Parameters required to run a merge strategy."""

    strategy: str
    models: Dict[str, str]
    params: Dict[str, Any]
    output_dir: str
    dtype: str = "float16"
    tokenizer_source: str | None = None
    reuse_if_exists: bool = True
    extra: Dict[str, Any] = field(default_factory=dict)

    def resolved_output_dir(self) -> Path:
        return Path(self.output_dir).expanduser().resolve()


StrategyFn = Callable[[MergeSpec], str]


_STRATEGIES: Dict[str, StrategyFn] = {}


def register_strategy(name: str, fn: StrategyFn) -> None:
    if name in _STRATEGIES:
        raise ValueError(f"Merge strategy '{name}' already registered")
    _STRATEGIES[name] = fn


def get_strategy(name: str) -> StrategyFn:
    try:
        return _STRATEGIES[name]
    except KeyError as exc:
        known = ", ".join(sorted(_STRATEGIES)) or "<none>"
        raise KeyError(f"Unknown merge strategy '{name}'. Known strategies: {known}") from exc


def run_merge(spec: MergeSpec, *, verbose: bool = True) -> str:
    out_dir = spec.resolved_output_dir()
    if spec.reuse_if_exists and out_dir.exists() and any(out_dir.iterdir()):
        if verbose:
            print(f"[merge] Reusing existing directory: {out_dir}")
        return str(out_dir)

    out_dir.mkdir(parents=True, exist_ok=True)

    strategy = get_strategy(spec.strategy)
    merged_path = strategy(spec)

    if not Path(merged_path).exists():
        raise MergeStrategyError(f"Merge strategy '{spec.strategy}' did not create output at {merged_path}")
    return merged_path


def run_subprocess(cmd: list[str], *, cwd: str | None = None, check: bool = True) -> None:
    """Wrapper so strategies share the same subprocess semantics."""
    try:
        subprocess.run(cmd, check=check, cwd=cwd)
    except subprocess.CalledProcessError as exc:
        raise MergeStrategyError(f"Command failed (exit {exc.returncode}): {' '.join(cmd)}") from exc
