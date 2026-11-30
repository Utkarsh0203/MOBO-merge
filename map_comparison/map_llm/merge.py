from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np

from .config import ExperimentConfig


class ModelMerger:
    """Materialize task-arithmetic or AB linear candidates with MergeKit."""

    def __init__(self, config: ExperimentConfig):
        config.validate()
        self.config = config
        self.output_root = Path(config.merge.output_root).expanduser().resolve()
        self.output_root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _slug(coefficients: Sequence[float]) -> str:
        values = [float(value) for value in coefficients]
        readable = "_".join(f"c{i}-{value:.6f}" for i, value in enumerate(values))
        readable = readable.replace("-", "m").replace(".", "p")
        digest = hashlib.sha1(json.dumps(values).encode("utf-8")).hexdigest()[:10]
        return f"{readable}__{digest}"

    def materialize(self, coefficients: Sequence[float]) -> tuple[Path, str, bool]:
        coefficients_array = np.asarray(coefficients, dtype=float)
        if coefficients_array.shape != (self.config.dimension,):
            raise ValueError(
                f"Expected {self.config.dimension} coefficients, "
                f"got shape {coefficients_array.shape}"
            )
        yaml_text = self._make_yaml(coefficients_array)
        slug = self._slug(coefficients_array)
        if self.config.merge.strategy == "linear":
            slug = "linear_alpha_" + slug
        output_dir = self.output_root / slug
        completion_marker = output_dir / ".map-merge-complete"
        if completion_marker.exists():
            return output_dir, slug, False
        if output_dir.exists() and any(output_dir.iterdir()):
            raise RuntimeError(
                f"Incomplete merge directory found at {output_dir}. Remove only this "
                "generated directory, then rerun the command."
            )
        output_dir.mkdir(parents=True, exist_ok=True)

        with tempfile.NamedTemporaryFile(
            "w", suffix=".yaml", encoding="utf-8", delete=False
        ) as handle:
            handle.write(yaml_text)
            yaml_path = Path(handle.name)

        command = [
            self.config.merge.mergekit_bin,
            str(yaml_path),
            str(output_dir),
            "--random-seed",
            str(self.config.map.seed),
            *self.config.merge.mergekit_args,
        ]
        try:
            subprocess.run(command, check=True)
            completion_marker.touch()
        except Exception:
            if output_dir.exists():
                shutil.rmtree(output_dir)
            raise
        finally:
            yaml_path.unlink(missing_ok=True)

        return output_dir, slug, True

    def _make_yaml(self, parameters: Sequence[float]) -> str:
        weights = self.config.expert_weights(parameters)
        linear = self.config.merge.strategy == "linear"
        tokenizer_source = (
            self.config.models.tokenizer_source or self.config.models.experts[0]
        )
        lines = [f"merge_method: {self.config.merge.strategy}"]
        if not linear:
            lines.append(f"base_model: {self.config.models.base_model}")
        lines.extend([
            f"dtype: {self.config.merge.dtype}",
            "tokenizer:",
            f"  source: {tokenizer_source}",
            "models:",
        ])
        for expert, weight in zip(self.config.models.experts, weights):
            # Match BayOpt's linear YAML precision and MergeKit defaults.
            formatted = f"{weight:.8f}" if linear else f"{weight:.10f}"
            lines.extend([
                f"  - model: {expert}",
                "    parameters:",
                f"      weight: {formatted}",
            ])
        if not linear:
            lines.extend(["parameters:", "  normalize: false"])
        return "\n".join(lines) + "\n"

    def cleanup(self, model_path: str | Path) -> None:
        if not self.config.merge.cleanup_after_eval:
            return
        path = Path(model_path).resolve()
        try:
            path.relative_to(self.output_root)
        except ValueError:
            return
        if path.exists():
            shutil.rmtree(path)


# Preserve imports used by existing task-arithmetic clients.
TaskArithmeticMerger = ModelMerger
