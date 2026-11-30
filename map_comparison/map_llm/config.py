from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence


@dataclass(frozen=True)
class ModelConfig:
    experts: list[str]
    expert_names: list[str]
    base_model: str | None = None
    tokenizer_source: str | None = None

    def validate(self) -> None:
        if len(self.experts) not in {2, 3}:
            raise ValueError("MAP LLM currently supports two or three experts")
        if len(self.expert_names) != len(self.experts):
            raise ValueError("expert_names and experts must have the same length")
        if len(set(self.expert_names)) != len(self.expert_names):
            raise ValueError("expert_names must be unique")


@dataclass(frozen=True)
class ObjectiveConfig:
    name: str
    task: str
    metric: str
    batch_size: int
    max_gen_toks: int | None = None
    split: str | None = None
    split_ratio: float = 0.3
    split_seed: int = 4203
    num_fewshot: int = 0
    gen_kwargs: dict[str, Any] = field(default_factory=dict)
    lm_eval_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvaluationConfig:
    backend: str = "vllm"
    device: str = "cuda"
    dtype: str = "float16"
    seed: int = 42
    model_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MergeConfig:
    output_root: str
    strategy: str = "task_arithmetic"
    dtype: str = "float16"
    cleanup_after_eval: bool = True
    mergekit_bin: str = "mergekit-yaml"
    mergekit_args: list[str] = field(
        default_factory=lambda: ["--cuda", "--read-to-gpu", "--quiet"]
    )


@dataclass(frozen=True)
class MAPConfig:
    seed: int = 42
    plain_points: int | None = None
    bayesian_initial_points: int | None = None
    bayesian_update_points: int = 3
    bayesian_iterations: int = 2
    pareto_eval_points: int = 25
    population_size: int = 100
    generations: int = 25
    ref_point: list[float] = field(default_factory=list)
    results_root: str = "results/map_llm"


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    models: ModelConfig
    objectives: list[ObjectiveConfig]
    evaluation: EvaluationConfig
    merge: MergeConfig
    map: MAPConfig

    def validate(self) -> None:
        self.models.validate()
        if self.merge.strategy not in {"task_arithmetic", "linear"}:
            raise ValueError("merge.strategy must be 'task_arithmetic' or 'linear'")
        if self.merge.strategy == "linear" and len(self.models.experts) != 2:
            raise ValueError("linear currently supports AB (two experts) only")
        if self.merge.strategy == "task_arithmetic" and not self.models.base_model:
            raise ValueError("task_arithmetic requires models.base_model")
        if len(self.objectives) != len(self.models.experts):
            raise ValueError(
                "MAP expects one objective for each expert"
            )
        objective_names = [objective.name for objective in self.objectives]
        if len(set(objective_names)) != len(objective_names):
            raise ValueError("objective names must be unique")
        if self.evaluation.backend.lower() not in {"vllm", "hf", "huggingface"}:
            raise ValueError("evaluation.backend must be 'vllm' or 'hf'")
        if self.map.population_size <= 0:
            raise ValueError("population_size must be positive")
        if self.map.generations < 0:
            raise ValueError("generations cannot be negative")
        if self.map.bayesian_update_points <= 0:
            raise ValueError("bayesian_update_points must be positive")
        if self.map.bayesian_iterations < 0:
            raise ValueError("bayesian_iterations cannot be negative")
        if self.map.pareto_eval_points <= 0:
            raise ValueError("pareto_eval_points must be positive")
        if self.resolved_plain_points < self.quadratic_parameter_count:
            raise ValueError(
                "plain_points must be at least the number of quadratic parameters"
            )
        if self.resolved_bayesian_initial_points < self.quadratic_parameter_count:
            raise ValueError(
                "bayesian_initial_points must be at least the number of quadratic parameters"
            )
        if len(self.map.ref_point) != len(self.objectives):
            raise ValueError("map.ref_point must contain one value per objective")
        if any(not 0.0 <= value <= 1.0 for value in self.map.ref_point):
            raise ValueError("map.ref_point values must lie in [0, 1]")
        for objective in self.objectives:
            if objective.batch_size <= 0:
                raise ValueError(f"{objective.name}: batch_size must be positive")
            if objective.max_gen_toks is not None and objective.max_gen_toks <= 0:
                raise ValueError(
                    f"{objective.name}: max_gen_toks must be positive when set"
                )
            if not 0.0 < objective.split_ratio < 1.0:
                raise ValueError(
                    f"{objective.name}: split_ratio must lie strictly between zero and one"
                )

    @property
    def dimension(self) -> int:
        return 1 if self.merge.strategy == "linear" else len(self.models.experts)

    @property
    def parameter_names(self) -> list[str]:
        return ["alpha"] if self.merge.strategy == "linear" else self.models.expert_names

    @property
    def merge_equation(self) -> str:
        if self.merge.strategy == "linear":
            return "alpha * expert_a + (1 - alpha) * expert_b"
        return "base + sum(c_i * (expert_i - base))"

    def expert_weights(self, parameters: Sequence[float]) -> list[float]:
        if len(parameters) != self.dimension:
            raise ValueError(f"Expected {self.dimension} merge parameters")
        values = [float(value) for value in parameters]
        if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in values):
            raise ValueError("Merge parameters must be finite and lie in [0, 1]")
        if self.merge.strategy == "linear":
            return [values[0], 1.0 - values[0]]
        return values

    @property
    def quadratic_parameter_count(self) -> int:
        d = self.dimension
        return (d + 1) * (d + 2) // 2

    def bayesian_rounds(self, design_size: int) -> int:
        """Update rounds left after paying for any added initial points.

        Every initial point is scored on all objectives, and every round scores
        one update per objective, so an added initial point costs exactly one
        round. Trading them keeps the objective-evaluation budget identical to a
        run whose design is just BayOpt's opening points.
        """
        rounds = self.map.bayesian_iterations - (
            design_size - self.resolved_bayesian_initial_points
        )
        if rounds < 0:
            raise ValueError(
                f"Initial design of {design_size} points exceeds the update "
                f"budget of {self.map.bayesian_iterations} rounds"
            )
        return rounds

    @property
    def resolved_plain_points(self) -> int:
        if self.map.plain_points is not None:
            return self.map.plain_points
        # The paper reports that about 30 samples suffice in the low-dimensional
        # setting (N < 4), which covers the AB and ABC experiments here.
        return 30

    @property
    def resolved_bayesian_initial_points(self) -> int:
        if self.map.bayesian_initial_points is not None:
            return self.map.bayesian_initial_points
        if self.merge.strategy == "linear":
            # Match BayOpt's AB linear initialization count; a 1D quadratic has
            # three coefficients, so four observations leave residual information.
            return 4
        # Published Bayesian MAP uses six initial points for two variables. A
        # three-variable full quadratic needs ten coefficients, so ABC starts
        # with ten to remain identifiable.
        return self.quadratic_parameter_count


def load_config(path: str | Path) -> ExperimentConfig:
    config_path = Path(path).expanduser()
    with config_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    config = ExperimentConfig(
        name=raw["name"],
        models=ModelConfig(**raw["models"]),
        objectives=[ObjectiveConfig(**item) for item in raw["objectives"]],
        evaluation=EvaluationConfig(**raw.get("evaluation", {})),
        merge=MergeConfig(**raw["merge"]),
        map=MAPConfig(**raw.get("map", {})),
    )
    config.validate()
    return config
