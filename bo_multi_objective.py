"""
Multi-objective Bayesian Optimization (MOO) setup for merging two models.

This script now wires real merge/evaluation logic:
- Merge strategies come from `merging` (default: mergekit linear blend).
- Evaluations are standardised via `evaluation.EvaluationSession`.
- Experiment behaviour is driven by a JSON config so models/tasks are easy to swap.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import warnings
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from queue import SimpleQueue
from typing import Any, Dict, List, Optional, Tuple

import torch
from botorch.acquisition.multi_objective.logei import (
    qLogNoisyExpectedHypervolumeImprovement,
)
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms.input import Normalize as InputNormalize
from botorch.models.transforms.outcome import Standardize
from botorch.optim import optimize_acqf
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.multi_objective.hypervolume import Hypervolume
from botorch.utils.multi_objective.pareto import is_non_dominated
from botorch.utils.sampling import draw_sobol_samples
from evaluation import EvalRequest, EvalResult, EvaluationSession
from botorch.optim.fit import fit_gpytorch_mll_torch
from gpytorch.mlls.exact_marginal_log_likelihood import ExactMarginalLogLikelihood
from merging import MergeSpec, run_merge

ROUND_DIGITS = 8
BACKEND = "vllm"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

def make_param_key_from_sequence(values: List[float]) -> Tuple[float, ...]:
    return tuple(round(float(v), ROUND_DIGITS) for v in values)


def make_param_key(vector: torch.Tensor) -> Tuple[float, ...]:
    return make_param_key_from_sequence(vector.detach().cpu().tolist())


def key_to_str(key: Tuple[float, ...]) -> str:
    return json.dumps(list(key))


def key_from_str(serialized: str) -> Tuple[float, ...]:
    return tuple(json.loads(serialized))


def compute_config_signature(exp_cfg: "ExperimentConfig", bo_cfg: "BOConfig") -> str:
    base = {
        "base_models": asdict(exp_cfg.base_models),
        "merge": asdict(exp_cfg.merge),
        "objectives": [asdict(obj) for obj in exp_cfg.objectives],
        "bo": {
            "dim": bo_cfg.dim,
            "n_init": bo_cfg.n_init,
            "n_iter": bo_cfg.n_iter,
            "q": bo_cfg.q,
            "seed": bo_cfg.seed,
            "device": bo_cfg.device,
            "dtype": str(bo_cfg.dtype),
            "ref_point": list(bo_cfg.ref_point),
            "out_path": bo_cfg.out_path,
            "include_model_points": bo_cfg.include_model_points,
        },
    }
    payload = json.dumps(base, sort_keys=True, default=str)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def derive_config_suffix(config_path: Optional[str]) -> Optional[str]:
    if not config_path:
        return None
    stem = Path(config_path).stem
    if stem.endswith("AB"):
        return "AB"
    if stem.endswith("AC"):
        return "AC"
    if stem.endswith("ACprime"):
        return "ACprime"
    if stem.endswith("BC"):
        return "BC"
    if stem.endswith("BCprime"):
        return "BCprime"
    return None


def get_progress_csv_path(
    bo_cfg: "BOConfig",
    config_signature: str,
    *,
    strategy: str,
    suffix: Optional[str],
) -> Path:
    out_path = Path(bo_cfg.out_path)
    stem = out_path.stem or "bo_progress"
    csv_name = f"{stem}__progress_{config_signature}.csv"
    # Default under results/{strategy}/bo, similar to baseline scripts
    base_dir = Path("results") / strategy

    if suffix:
        base_dir = base_dir / suffix
    base_dir = base_dir / "bo"
    # If user-specified out_path already lives under results/... then align CSV next to it
    results_dir = Path("results")
    if results_dir in out_path.parents:
        base_dir = out_path.parent
    return base_dir / csv_name


def resolve_progress_csv_path(
    progress_csv: Path,
    *,
    resume_matching_progress: bool,
) -> Path:
    if progress_csv.exists() or not resume_matching_progress:
        return progress_csv

    stem, separator, _ = progress_csv.name.partition("__progress_")
    if not separator:
        return progress_csv

    matches = sorted(progress_csv.parent.glob(f"{stem}__progress_*.csv"))
    if not matches:
        return progress_csv
    if len(matches) > 1:
        formatted = "\n".join(f"  {path}" for path in matches)
        raise ValueError(
            "Multiple matching progress CSVs found; refusing to choose one.\n"
            f"Expected path: {progress_csv}\n"
            f"Matches:\n{formatted}"
        )

    resumed_csv = matches[0]
    print(f"[progress] Expected progress CSV not found: {progress_csv}")
    print(f"[progress] Resuming from matching progress CSV: {resumed_csv}")
    return resumed_csv


def append_progress_rows(
    csv_path: Path,
    *,
    config_signature: str,
    param_names: List[str],
    objective_names: List[str],
    records: List[Dict[str, Any]],
    objectives: torch.Tensor,
) -> None:
    if objectives.numel() == 0:
        return

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = (
        ["config_signature", "key"]
        + [f"param_{name}" for name in param_names]
        + [f"obj_{name}" for name in objective_names]
        + ["record_json"]
    )
    file_exists = csv_path.exists()

    with open(csv_path, "a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()

        for record, objective_row in zip(records, objectives.detach().cpu()):
            row = {
                "config_signature": config_signature,
                "key": key_to_str(tuple(record["key"])),
                "record_json": json.dumps(record),
            }
            for name, value in zip(param_names, record["params_vector"]):
                row[f"param_{name}"] = value
            for name, value in zip(objective_names, objective_row.tolist()):
                row[f"obj_{name}"] = float(value)
            writer.writerow(row)


def load_cached_progress(
    csv_path: Path,
    *,
    param_names: List[str],
    objective_names: List[str],
    dtype: torch.dtype,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, List[Dict[str, Any]], Dict[Tuple[float, ...], Dict[str, Any]]]:
    if not csv_path.exists():
        dim = len(param_names)
        num_obj = len(objective_names)
        empty_X = torch.empty(0, dim, dtype=dtype, device=device)
        empty_Y = torch.empty(0, num_obj, dtype=dtype, device=device)
        return empty_X, empty_Y, [], {}

    records: List[Dict[str, Any]] = []
    vectors: List[torch.Tensor] = []
    objectives: List[torch.Tensor] = []
    by_key: Dict[Tuple[float, ...], Dict[str, Any]] = {}

    with open(csv_path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            key = key_from_str(row["key"])
            if key in by_key:
                continue

            params = [float(row[f"param_{name}"]) for name in param_names]
            objs = [float(row[f"obj_{name}"]) for name in objective_names]

            record_data = json.loads(row["record_json"])
            if isinstance(record_data.get("key"), list):
                record_data["key"] = tuple(record_data["key"])

            vector = torch.tensor(params, dtype=dtype, device=device)
            objective_tensor = torch.tensor(objs, dtype=dtype, device=device)

            records.append(record_data)
            vectors.append(vector)
            objectives.append(objective_tensor)
            by_key[key] = {
                "vector": vector,
                "objectives": objective_tensor,
                "record": record_data,
            }

    if vectors:
        train_X = torch.stack(vectors, dim=0)
        train_Y = torch.stack(objectives, dim=0)
    else:
        dim = len(param_names)
        num_obj = len(objective_names)
        train_X = torch.empty(0, dim, dtype=dtype, device=device)
        train_Y = torch.empty(0, num_obj, dtype=dtype, device=device)

    return train_X, train_Y, records, by_key


# -----------------------------------------------------------------------------
# Configuration dataclasses
# -----------------------------------------------------------------------------


def resolve_torch_dtype(name: str) -> torch.dtype:
    mapping = {
        "double": torch.double,
        "float64": torch.double,
        "float": torch.float,
        "float32": torch.float,
        "half": torch.half,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    key = name.lower()
    if key not in mapping:
        raise ValueError(f"Unsupported torch dtype '{name}'. Supported: {sorted(mapping)}")
    return mapping[key]


@dataclass
class MergeParamConfig:
    name: str
    lower: float
    upper: float
    slug_precision: int = 4


@dataclass
class BaseModelsConfig:
    model_a: str
    model_b: str
    base_model: Optional[str] = None
    tokenizer_source: Optional[str] = None


@dataclass
class MergeSettings:
    strategy: str = "linear"
    params: List[MergeParamConfig] = field(default_factory=list)
    dtype: str = "float16"
    output_root: str = "models/merges"
    reuse: bool = False
    cleanup_after_eval: bool = True
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ObjectiveConfig:
    name: str
    task: str
    metric: str
    batch_size: int = 16
    dtype: str = "float16"
    device: str = "cuda"
    cuda_visible_devices: Optional[str] = None
    temperature: float = 0.0
    max_gen_toks: Optional[int] = None
    num_fewshot: int = 0
    limit: Optional[int] = None
    split: Optional[str] = None
    shuffle_samples: bool = False
    split_ratio: Optional[float] = None
    split_partition: str = "primary"
    split_seed: Optional[int] = 42
    sample_seed: Optional[int] = None
    seed: int = 42
    output_path_template: Optional[str] = None
    gen_kwargs: Dict[str, Any] = field(default_factory=dict)
    lm_eval_kwargs: Dict[str, Any] = field(default_factory=dict)
    tokenizer_kwargs: Dict[str, Any] = field(default_factory=dict)
    model_kwargs: Dict[str, Any] = field(default_factory=dict)

    def session_key(self) -> Tuple[Any, ...]:
        return (
            self.device,
            self.dtype,
            self.cuda_visible_devices,
            self.batch_size,
            tuple(sorted(self.tokenizer_kwargs.items())),
            tuple(sorted(self.model_kwargs.items())),
        )

    def session_kwargs(self) -> Dict[str, Any]:
        return {
            "device": self.device,
            "dtype": self.dtype,
            "batch_size": self.batch_size,
            "cuda_visible_devices": self.cuda_visible_devices,
            "tokenizer_kwargs": self.tokenizer_kwargs,
            "model_kwargs": self.model_kwargs,
        }

    def render_output_path(self, slug: Optional[str]) -> Optional[str]:
        if self.output_path_template is None:
            return None
        if slug is None:
            slug = ""
        return self.output_path_template.format(slug=slug, objective=self.name)

    def make_request(self, slug: Optional[str]) -> EvalRequest:
        gen_kwargs = {"temperature": self.temperature}
        gen_kwargs.update(self.gen_kwargs)
        if self.max_gen_toks is not None:
            gen_kwargs.setdefault("max_new_tokens", self.max_gen_toks)

        lm_eval_kwargs = dict(self.lm_eval_kwargs)
        if self.limit is not None:
            lm_eval_kwargs.setdefault("limit", self.limit)

        return EvalRequest(
            task=self.task,
            metric=self.metric,
            batch_size=self.batch_size,
            gen_kwargs=gen_kwargs,
            lm_eval_kwargs=lm_eval_kwargs,
            num_fewshot=self.num_fewshot,
            limit=self.limit,
            random_seed=self.seed,
            output_path=self.render_output_path(slug),
            split=self.split,
            shuffle_samples=self.shuffle_samples,
            sample_seed=self.sample_seed if self.sample_seed is not None else self.seed,
            split_ratio=self.split_ratio,
            split_partition=self.split_partition,
            split_seed=self.split_seed if self.split_seed is not None else self.seed,
        )


@dataclass
class BOSettings:
    n_init: int = 16
    n_iter: int = 30
    q: int = 1
    seed: int = 123
    device: str = "cpu"
    dtype: str = "double"
    ref_point: List[float] = field(default_factory=list)
    out_path: str = "moo_pareto.json"
    include_model_points: bool = False
    target_progress_rows: Optional[int] = None


@dataclass
class ExperimentConfig:
    base_models: BaseModelsConfig
    merge: MergeSettings
    objectives: List[ObjectiveConfig]
    bo: BOSettings

    @property
    def param_names(self) -> List[str]:
        return [p.name for p in self.merge.params]


@dataclass
class BOConfig:
    dim: int
    n_init: int
    n_iter: int
    q: int
    seed: int
    device: str
    dtype: torch.dtype
    ref_point: Tuple[float, ...]
    out_path: str
    results_suffix: Optional[str] = None
    include_model_points: bool = False
    random_run_path: Optional[str] = None
    resume_matching_progress: bool = False
    target_progress_rows: Optional[int] = None


# -----------------------------------------------------------------------------
# Experiment runner
# -----------------------------------------------------------------------------


class ParameterSpace:
    def __init__(self, params: List[MergeParamConfig]):
        if not params:
            raise ValueError("At least one merge parameter must be defined")
        self.params = params

    @property
    def dim(self) -> int:
        return len(self.params)

    @property
    def names(self) -> List[str]:
        return [p.name for p in self.params]

    def bounds_tensor(self, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        lower = torch.tensor([p.lower for p in self.params], dtype=dtype, device=device)
        upper = torch.tensor([p.upper for p in self.params], dtype=dtype, device=device)
        return torch.stack([lower, upper])

    def tensor_to_dict(self, vector: torch.Tensor) -> Dict[str, float]:
        if vector.numel() != self.dim:
            raise ValueError(f"Expected vector of dim {self.dim}, got {vector.numel()}")
        return {param.name: float(vector[i].item()) for i, param in enumerate(self.params)}

    def slug(self, params: Dict[str, float]) -> str:
        parts = []
        for cfg in self.params:
            value = params[cfg.name]
            fmt = f"{value:.{cfg.slug_precision}f}"
            sanitized = fmt.replace("-", "m").replace(".", "p")
            parts.append(f"{cfg.name}-{sanitized}")
        digest = hashlib.sha1(json.dumps(params, sort_keys=True).encode("utf-8")).hexdigest()[:8]
        return "_".join(parts) + f"__{digest}"


class ExperimentRunner:
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.space = ParameterSpace(config.merge.params)
        self._validate_tv_linear_config()
        self.merge_root = Path(config.merge.output_root).expanduser().resolve()
        self.merge_root.mkdir(parents=True, exist_ok=True)
        if self.config.merge.cleanup_after_eval and self.config.merge.reuse:
            raise ValueError(
                "merge.cleanup_after_eval=True conflicts with merge.reuse=True; disable one of them."
            )
        self.cleanup_after_eval = self.config.merge.cleanup_after_eval

    def _validate_tv_linear_config(self) -> None:
        if (self.config.merge.strategy or "").strip() != "tv_linear":
            return

        if not self.config.base_models.base_model:
            raise ValueError(
                "tv_linear requires base_models.base_model to identify the common "
                "fine-tuning base checkpoint"
            )

        expert_suffixes = ["a", "b"]
        if getattr(self.config.base_models, "model_c", None):
            expert_suffixes.append("c")
        required_names = {f"weight_{suffix}" for suffix in expert_suffixes}
        params_by_name = {param.name: param for param in self.config.merge.params}
        missing = sorted(required_names - set(params_by_name))
        if missing:
            raise ValueError(f"tv_linear requires merge params {missing}")
        unexpected = sorted(set(params_by_name) - required_names)
        if unexpected:
            raise ValueError(f"tv_linear got unexpected merge params {unexpected}")

        for name in sorted(required_names):
            param = params_by_name[name]
            if param.lower != 0.0 or param.upper != 1.0:
                raise ValueError(
                    f"tv_linear requires {name} bounds to be [0, 1], "
                    f"got [{param.lower}, {param.upper}]"
                )

    def bounds_tensor(self, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        return self.space.bounds_tensor(dtype=dtype, device=device)

    def evaluate_batch(
        self,
        X: torch.Tensor,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
        X_cpu = X.detach().cpu()

        values: List[List[float]] = []
        records: List[Dict[str, Any]] = []

        for idx, vector in enumerate(X_cpu):
            params_dict = self.space.tensor_to_dict(vector)
            merged_path, slug = self._run_merge(params_dict)
            objective_values: List[float] = []
            objective_records: List[Dict[str, Any]] = []
            artifact_cleaned = False

            # HERE
            objective_results = self._evaluate_objectives_for_merge(merged_path, slug)
            for objective, result in objective_results:
                objective_values.append(result.metric_value)
                objective_records.append(
                    {
                        "objective": objective.name,
                        "task": objective.task,
                        "metric": result.metric_name,
                        "value": result.metric_value,
                        "output_path": result.output_path,
                    }
                )
            if self.cleanup_after_eval:
                self._cleanup_merge_artifact(merged_path)
                artifact_cleaned = True

            values.append(objective_values)
            vector_list = [float(v) for v in vector.tolist()]
            record_key = make_param_key_from_sequence(vector_list)
            records.append(
                {
                    "index": idx,
                    "params_vector": vector_list,
                    "params": params_dict,
                    "slug": slug,
                    "merge_path": merged_path,
                    "objectives": objective_records,
                    "key": record_key,
                    "artifact_cleaned": artifact_cleaned,
                }
            )

        values_tensor = torch.tensor(values, dtype=dtype, device=device)
        return values_tensor, records

    def _run_single_objective_evaluation(
        self,
        merged_path: str,
        slug: str,
        objective: ObjectiveConfig,
        *,
        device_override: Optional[str] = None,
    ) -> EvalResult:
        session_kwargs = dict(objective.session_kwargs())
        if device_override is not None:
            session_kwargs["device"] = device_override

        session = EvaluationSession(
            model_path=merged_path,
            **session_kwargs,
        )
        try:
            request = objective.make_request(slug)
            return session.evaluate(request)
        finally:
            session.close()

    def _run_grouped_objective_evaluations(
        self,
        merged_path: str,
        slug: str,
        objectives: List[ObjectiveConfig],
    ) -> List[Tuple[ObjectiveConfig, EvalResult]]:
        if not objectives:
            return []

        session = EvaluationSession(
            model_path=merged_path,
            **objectives[0].session_kwargs(),
        )
        try:
            results: List[Tuple[ObjectiveConfig, EvalResult]] = []
            for objective in objectives:
                request = objective.make_request(slug)
                result = session.evaluate(request)
                results.append((objective, result))
            return results
        finally:
            session.close()

    def _evaluate_objectives_for_merge(
        self,
        merged_path: str,
        slug: str,
    ) -> List[Tuple[ObjectiveConfig, EvalResult]]:
        objectives = list(self.config.objectives)
        if not objectives:
            return []

        def should_auto_assign(obj: ObjectiveConfig) -> bool:
            if obj.cuda_visible_devices is not None:
                return False
            device = (obj.device or "").lower()
            return device.startswith("cuda") and ":" not in device

        auto_indices = [idx for idx, obj in enumerate(objectives) if should_auto_assign(obj)]
        gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if BACKEND == "vllm":
            gpu_count = 1
        use_parallel = gpu_count > 1 and len(auto_indices) > 0

        if not use_parallel:
            grouped_objectives: List[Tuple[Tuple[Any, ...], List[Tuple[int, ObjectiveConfig]]]] = []
            for index, objective in enumerate(objectives):
                key = objective.session_key()
                for existing_key, entries in grouped_objectives:
                    if existing_key == key:
                        entries.append((index, objective))
                        break
                else:
                    grouped_objectives.append((key, [(index, objective)]))

            results_buffer: List[Optional[Tuple[ObjectiveConfig, EvalResult]]] = [None] * len(objectives)
            for _, entries in grouped_objectives:
                grouped_results = self._run_grouped_objective_evaluations(
                    merged_path,
                    slug,
                    [objective for _, objective in entries],
                )
                for (index, _), result in zip(entries, grouped_results):
                    results_buffer[index] = result

            return [result for result in results_buffer if result is not None]

        gpu_queue = SimpleQueue()
        for gpu_id in range(gpu_count):
            gpu_queue.put(gpu_id)

        max_workers = min(gpu_count, len(auto_indices)) or 1
        results_buffer: List[Optional[Tuple[ObjectiveConfig, EvalResult]]] = [None] * len(objectives)

        def worker(index: int) -> Tuple[int, ObjectiveConfig, EvalResult]:
            objective = objectives[index]
            assigned_gpu: Optional[int] = None
            device_override: Optional[str] = None
            if should_auto_assign(objective):
                assigned_gpu = gpu_queue.get()
                device_override = f"cuda:{assigned_gpu}"
            max_attempts = 3
            try:
                for attempt in range(1, max_attempts + 1):
                    try:
                        result = self._run_single_objective_evaluation(
                            merged_path,
                            slug,
                            objective,
                            device_override=device_override,
                        )
                    except Exception as exc:  # noqa: BLE001
                        if attempt >= max_attempts:
                            raise RuntimeError(
                                f"Evaluation failed after {max_attempts} attempts for objective '{objective.name}'"
                            ) from exc
                        print(
                            f"[eval] retrying objective '{objective.name}' on {device_override or objective.device} "
                            f"(attempt {attempt + 1}/{max_attempts}) after error: {exc}"
                        )
                        continue
                    else:
                        return index, objective, result
            finally:
                if assigned_gpu is not None:
                    gpu_queue.put(assigned_gpu)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(worker, idx): idx for idx in auto_indices}
            for future in futures:
                index, objective, result = future.result()
                results_buffer[index] = (objective, result)

        for index, objective in enumerate(objectives):
            if results_buffer[index] is None:
                result = self._run_single_objective_evaluation(merged_path, slug, objective)
                results_buffer[index] = (objective, result)

        return [res for res in results_buffer if res is not None]

    def _run_merge(self, params: Dict[str, float]) -> Tuple[str, str]:
        slug = self.space.slug(params)
        out_dir = self.merge_root / slug
        models = {
            "model_a": self.config.base_models.model_a,
            "model_b": self.config.base_models.model_b,
        }
        if self.config.base_models.base_model:
            models["base_model"] = self.config.base_models.base_model
        spec = MergeSpec(
            strategy=self.config.merge.strategy,
            models=models,
            params=params,
            output_dir=str(out_dir),
            dtype=self.config.merge.dtype,
            tokenizer_source=self.config.base_models.tokenizer_source,
            reuse_if_exists=self.config.merge.reuse,
            extra=self.config.merge.extra,
        )
        merged_path = run_merge(spec, verbose=False)
        return merged_path, slug

    def _cleanup_merge_artifact(self, merged_path: str) -> None:
        path = Path(merged_path).resolve()
        try:
            path.relative_to(self.merge_root)
        except ValueError:
            # Safety check: only clean paths inside the managed merge root
            return
        if not path.exists():
            return
        try:
            shutil.rmtree(path)
            print(f"[cleanup] removed {path}")
        except OSError as exc:
            print(f"[cleanup] Failed to remove {path}: {exc}")


# -----------------------------------------------------------------------------
# Default config template & loader
# -----------------------------------------------------------------------------

# This is an old config template for multi-objective BO experiments. It is used as a fallback if no config file is provided. Provide a config file to override these defaults.
DEFAULT_EXPERIMENT_CONFIG: Dict[str, Any] = {
    "base_models": {
        "model_a": "models/llama2/wizardlm",
        "model_b": "models/llama2/wizardmath",
        "base_model": "models/llama2/base",
        "tokenizer_source": "models/llama2/wizardmath",
    },
    "merge": {
        "strategy": "linear",
        "dtype": "float16",
        "output_root": "models/llama2/merges/bo_linear",
        "reuse": False,
        "cleanup_after_eval": True,
        "params": [
            {"name": "alpha", "lower": 0.0, "upper": 1.0, "slug_precision": 3}
        ],
    },
    "objectives": [
        {
            "name": "ifeval",
            "task": "ifeval",
            "metric": "inst_level_strict_acc,none",
            "batch_size": 16,
            "dtype": "float16",
            "device": "cuda",
            # "cuda_visible_devices": "0",
            "temperature": 0.0,
            "num_fewshot": 0,
            # "limit": 20,
            "split_ratio": 0.3,
            "split_partition": "primary",
            "split_seed": 4203,
            "seed": 42,
            "output_path_template": "results/bo/{slug}_ifeval.json",
            "gen_kwargs": {},
            "lm_eval_kwargs": {},
        },
        {
            "name": "gsm8k",
            "task": "gsm8k_cot_zeroshot",
            "metric": "exact_match,flexible-extract",
            "batch_size": 16,
            "dtype": "float16",
            "device": "cuda",
            # "cuda_visible_devices": "0",
            "temperature": 0.0,
            "max_gen_toks": 1024,
            "num_fewshot": 0,
            # "limit": 40,
            "split": "test",
            "split_ratio": 0.3,
            "split_partition": "primary",
            "split_seed": 4203,
            "seed": 42,
            "output_path_template": "results/bo/{slug}_gsm8k.json",
            "gen_kwargs": {},
            "lm_eval_kwargs": {},
        },
    ],
    "bo": {
        "n_init": 2,
        "n_iter": 50,
        "q": 1,
        "seed": 1234,
        "device": "cpu",
        "dtype": "double",
        "ref_point": [0.25, 0.50],  # For IFeval and GSM8k
        "out_path": "moo_pareto_linear-bo.json",
        "include_model_points": False,
    },
}


def load_experiment_config(path: Optional[str]) -> ExperimentConfig:
    if path:
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    else:
        raw = deepcopy(DEFAULT_EXPERIMENT_CONFIG)

    base_cfg = BaseModelsConfig(**raw["base_models"])

    merge_raw = dict(raw["merge"])
    params_raw = merge_raw.pop("params")
    params_cfg = [MergeParamConfig(**item) for item in params_raw]
    merge_cfg = MergeSettings(params=params_cfg, **merge_raw)

    objectives_cfg = [ObjectiveConfig(**obj) for obj in raw["objectives"]]

    bo_cfg = BOSettings(**raw["bo"])

    if len(bo_cfg.ref_point) != len(objectives_cfg):
        raise ValueError(
            "Length of bo.ref_point must match number of objectives"
        )

    return ExperimentConfig(
        base_models=base_cfg,
        merge=merge_cfg,
        objectives=objectives_cfg,
        bo=bo_cfg,
    )


# -----------------------------------------------------------------------------
# BO utilities (unchanged core logic)
# -----------------------------------------------------------------------------


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def generate_initial_data(
    n: int,
    bounds: torch.Tensor,
    *,
    seed: Optional[int] = None,
) -> torch.Tensor:
    dim = bounds.shape[-1]
    unit_bounds = torch.stack([torch.zeros(dim), torch.ones(dim)])
    X = draw_sobol_samples(bounds=unit_bounds, n=n, q=1, seed=seed).squeeze(1)
    X = bounds[0] + (bounds[1] - bounds[0]) * X
    return X


def strategy_extreme_points(
    space: ParameterSpace, strategy: str, *, dtype: torch.dtype, device: torch.device
) -> List[torch.Tensor]:
    names = {p.name for p in space.params}
    points: List[torch.Tensor] = []

    if strategy == "tv_linear":
        weight_names = [p.name for p in space.params if p.name.startswith("weight_")]
        if len(weight_names) < 2:
            return []
        for active_name in weight_names:
            values: List[float] = []
            for cfg in space.params:
                if cfg.name in weight_names:
                    value = 1.0 if cfg.name == active_name else 0.0
                else:
                    value = 0.5 * (cfg.lower + cfg.upper)
                value = min(max(value, cfg.lower), cfg.upper)
                values.append(value)
            points.append(torch.tensor(values, dtype=dtype, device=device))
        return points

    if strategy in {"ties", "dare_ties", "dare"}:
        if "weight_a" not in names:
            return []
        for weight in (1.0, 0.0):
            values: List[float] = []
            for cfg in space.params:
                if cfg.name == "weight_a":
                    value = weight
                elif cfg.name in {"density_a", "density_b", "lambda"}:
                    value = 1.0
                else:
                    value = 0.5 * (cfg.lower + cfg.upper)
                value = min(max(value, cfg.lower), cfg.upper)
                values.append(value)
            points.append(torch.tensor(values, dtype=dtype, device=device))
        return points

    if strategy == "linear":
        if "alpha" not in names:
            return []
        for alpha in (1.0, 0.0):
            values: List[float] = []
            for cfg in space.params:
                if cfg.name == "alpha":
                    value = alpha
                else:
                    value = 0.5 * (cfg.lower + cfg.upper)
                value = min(max(value, cfg.lower), cfg.upper)
                values.append(value)
            points.append(torch.tensor(values, dtype=dtype, device=device))
        return points

    if strategy == "slerp":
        if "t" not in names:
            return []
        for t in (1.0, 0.0):
            values: List[float] = []
            for cfg in space.params:
                if cfg.name == "t":
                    value = t
                else:
                    value = 0.5 * (cfg.lower + cfg.upper)
                value = min(max(value, cfg.lower), cfg.upper)
                values.append(value)
            points.append(torch.tensor(values, dtype=dtype, device=device))
        return points

    if strategy == "block_linear":
        block_param_names = [p.name for p in space.params if p.name.startswith("alpha_")]
        if not block_param_names:
            return []
        for alpha in (1.0, 0.0):
            values: List[float] = []
            for cfg in space.params:
                if cfg.name in block_param_names:
                    value = alpha
                else:
                    value = 0.5 * (cfg.lower + cfg.upper)
                value = min(max(value, cfg.lower), cfg.upper)
                values.append(value)
            points.append(torch.tensor(values, dtype=dtype, device=device))
    
    if strategy == "block_slerp":
        block_param_names = [p.name for p in space.params if p.name.startswith("t_")]
        if not block_param_names:
            return []
        for t in (1.0, 0.0):
            values: List[float] = []
            for cfg in space.params:
                if cfg.name in block_param_names:
                    value = t
                else:
                    value = 0.5 * (cfg.lower + cfg.upper)
                value = min(max(value, cfg.lower), cfg.upper)
                values.append(value)
            points.append(torch.tensor(values, dtype=dtype, device=device))

    if strategy == "block_ties":
        weight_names = {p.name for p in space.params if p.name.startswith("weight_a_")}
        if not weight_names:
            return []
        density_a_names = {p.name for p in space.params if p.name.startswith("density_a_")}
        density_b_names = {p.name for p in space.params if p.name.startswith("density_b_")}
        lambda_names = {p.name for p in space.params if p.name.startswith("lambda_")}
        for weight in (1.0, 0.0):
            values: List[float] = []
            for cfg in space.params:
                if cfg.name in weight_names:
                    value = weight
                elif cfg.name in density_a_names or cfg.name in density_b_names or cfg.name in lambda_names:
                    value = 1.0
                else:
                    value = 0.5 * (cfg.lower + cfg.upper)
                value = min(max(value, cfg.lower), cfg.upper)
                values.append(value)
            points.append(torch.tensor(values, dtype=dtype, device=device))

    return points


def get_model(
    train_X: torch.Tensor,
    train_Y: torch.Tensor,
    bounds: torch.Tensor,
) -> SingleTaskGP:
    d = train_X.shape[-1]
    n_train = train_X.shape[-2]
    should_standardize = n_train >= 2
    bounds = bounds.to(device=train_X.device, dtype=train_X.dtype)
    outcome_transform = (
        Standardize(m=train_Y.shape[-1]) if should_standardize else None
    )

    model = SingleTaskGP(
        train_X,
        train_Y,
        outcome_transform=outcome_transform,
        input_transform=InputNormalize(d=d, bounds=bounds),
    )

    if n_train >= 2:
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        try:
            fit_gpytorch_mll(mll)
        except RuntimeError as error:
            if "does not require grad" not in str(error):
                raise
            mll.train()
            try:
                fit_gpytorch_mll_torch(mll)
            except RuntimeError as torch_error:
                if "does not require grad" not in str(torch_error):
                    raise
                warnings.warn(
                    "GP hyperparameter training skipped; insufficient gradients with "
                    "current observations.",
                    RuntimeWarning,
                )
    else:
        model.eval()

    model.eval()

    return model


def get_nehi_acqf(
    model: SingleTaskGP,
    train_X: torch.Tensor,
    train_Y: torch.Tensor,
    ref_point: List[float],
) -> qLogNoisyExpectedHypervolumeImprovement:
    return qLogNoisyExpectedHypervolumeImprovement(
        model=model,
        ref_point=torch.tensor(ref_point, dtype=train_Y.dtype, device=train_Y.device),
        X_baseline=train_X,
        prune_baseline=True,
        sampler=SobolQMCNormalSampler(sample_shape=torch.Size([128])),
    )


def optimize_acqf_and_get_candidates(
    acqf: qLogNoisyExpectedHypervolumeImprovement,
    bounds: torch.Tensor,
    q: int = 1,
    num_restarts: Optional[int] = None,
    raw_samples: Optional[int] = None,
) -> torch.Tensor:
    d = bounds.shape[-1]
    num_restarts = 5 * d if num_restarts is None else num_restarts
    raw_samples = 50 * d if raw_samples is None else raw_samples

    candidates, _ = optimize_acqf(
        acq_function=acqf,
        bounds=bounds,
        q=q,
        num_restarts=num_restarts,
        raw_samples=raw_samples,
        options={"batch_limit": 5, "maxiter": 200},
        sequential=True,
    )
    return candidates.detach()


def compute_pareto(train_X: torch.Tensor, train_Y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    mask = is_non_dominated(train_Y)
    return train_X[mask], train_Y[mask]


def compute_hv(train_Y: torch.Tensor, ref_point: List[float]) -> float:
    hv = Hypervolume(ref_point=torch.tensor(ref_point, dtype=train_Y.dtype, device=train_Y.device))
    return float(hv.compute(train_Y))


def run_bo_loop(cfg: BOConfig, runner: ExperimentRunner) -> Dict[str, Any]:
    device = torch.device(cfg.device)
    dtype = cfg.dtype
    seed_everything(cfg.seed)

    bounds = runner.bounds_tensor(dtype=dtype, device=device)

    param_names = runner.space.names
    objective_names = [obj.name for obj in runner.config.objectives]
    config_signature = compute_config_signature(runner.config, cfg)
    strategy = (runner.config.merge.strategy or "baseline").strip()
    if strategy == "block_linear":
        num_blocks = len(runner.config.merge.params)
        strategy_folder = f"block_linear_{num_blocks}x"
    elif strategy == "block_slerp":
        num_blocks = len(runner.config.merge.params)
        strategy_folder = f"block_slerp_{num_blocks}x"
    elif strategy == "block_ties":
        num_blocks = len(runner.config.merge.params)
        strategy_folder = f"block_ties_{num_blocks}x"
    else:
        strategy_folder = strategy
    progress_csv = get_progress_csv_path(
        cfg,
        config_signature,
        strategy=strategy_folder,
        suffix=cfg.results_suffix,
    )
    progress_csv = resolve_progress_csv_path(
        progress_csv,
        resume_matching_progress=cfg.resume_matching_progress,
    )

    train_X, train_Y, cached_records, cache_by_key = load_cached_progress(
        progress_csv,
        param_names=param_names,
        objective_names=objective_names,
        dtype=dtype,
        device=device,
    )

    evaluation_log = list(cached_records)
    record_lookup: Dict[Tuple[float, ...], Dict[str, Any]] = {
        tuple(rec["key"]): rec for rec in cached_records
    }

    if cfg.target_progress_rows is not None:
        if cfg.target_progress_rows <= 0:
            raise ValueError("target_progress_rows must be a positive integer")
        if cfg.target_progress_rows < cfg.n_init:
            raise ValueError("target_progress_rows must be greater than or equal to n_init")

    def progress_row_count() -> int:
        return len(cache_by_key)

    if train_X.shape[0] > 0:
        print(
            f"[progress] Resumed with {progress_row_count()} CSV rows from {progress_csv}"
        )
    if cfg.target_progress_rows is not None:
        print(f"[progress] Target CSV rows: {cfg.target_progress_rows}")

    history: List[Dict[str, Any]] = []

    def add_to_dataset(
        batch_X: torch.Tensor,
        batch_Y: torch.Tensor,
        batch_records: List[Dict[str, Any]],
        *,
        write_csv: bool,
    ) -> None:
        nonlocal train_X, train_Y
        if batch_X.numel() == 0:
            return
        batch_X = batch_X.to(device=device, dtype=dtype)
        batch_Y = batch_Y.to(device=device, dtype=dtype)

        if write_csv:
            append_progress_rows(
                progress_csv,
                config_signature=config_signature,
                param_names=param_names,
                objective_names=objective_names,
                records=batch_records,
                objectives=batch_Y,
            )

        evaluation_log.extend(batch_records)
        for record, x_row, y_row in zip(batch_records, batch_X, batch_Y):
            key = tuple(record["key"])
            record_lookup[key] = record
            if write_csv:
                cache_by_key[key] = {
                    "vector": x_row.detach().clone(),
                    "objectives": y_row.detach().clone(),
                    "record": deepcopy(record),
                }

        if train_X.shape[0] == 0:
            train_X = batch_X.detach().clone()
            train_Y = batch_Y.detach().clone()
        else:
            train_X = torch.cat([train_X, batch_X], dim=0)
            train_Y = torch.cat([train_Y, batch_Y], dim=0)

    def process_candidate_batch(batch_X: torch.Tensor) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
        nonlocal train_X, train_Y

        if batch_X.numel() == 0:
            num_obj = train_Y.shape[-1] if train_Y.numel() > 0 else len(objective_names)
            empty_Y = torch.empty(0, num_obj, dtype=dtype, device=device)
            return empty_Y, []

        batch_X = batch_X.to(device=device, dtype=dtype)
        candidate_details: List[Optional[Dict[str, Any]]] = [None] * batch_X.shape[0]
        unique_indices: List[int] = []
        unique_vectors: List[torch.Tensor] = []

        for idx, vector in enumerate(batch_X):
            key = make_param_key(vector)
            cache_entry = cache_by_key.get(key)
            if cache_entry is None:
                unique_indices.append(idx)
                unique_vectors.append(vector)
            else:
                record_copy = deepcopy(cache_entry["record"])
                record_copy["cached_result"] = True
                candidate_details[idx] = {
                    "vector": vector.detach().clone(),
                    "y": cache_entry["objectives"].to(device=device, dtype=dtype),
                    "record": record_copy,
                    "write_csv": False,
                }

        if unique_vectors:
            unique_tensor = torch.stack(unique_vectors, dim=0).to(device=device, dtype=dtype)
            unique_Y, unique_records = runner.evaluate_batch(unique_tensor, dtype=dtype, device=device)
            for rec in unique_records:
                rec["cached_result"] = False
            add_to_dataset(unique_tensor, unique_Y, unique_records, write_csv=True)
            for pos, idx in enumerate(unique_indices):
                candidate_details[idx] = {
                    "vector": unique_tensor[pos].detach().clone(),
                    "y": unique_Y[pos].detach().clone(),
                    "record": unique_records[pos],
                    "write_csv": True,
                }

        cached_vectors: List[torch.Tensor] = []
        cached_y_rows: List[torch.Tensor] = []
        cached_records: List[Dict[str, Any]] = []

        for detail in candidate_details:
            if detail is None:
                raise RuntimeError("Failed to resolve candidate details during caching")
            if not detail["write_csv"]:
                cached_vectors.append(detail["vector"])
                cached_y_rows.append(detail["y"])
                cached_records.append(detail["record"])

        if cached_vectors:
            cached_tensor = torch.stack(cached_vectors, dim=0).to(device=device, dtype=dtype)
            cached_Y_tensor = torch.stack(cached_y_rows, dim=0).to(device=device, dtype=dtype)
            add_to_dataset(cached_tensor, cached_Y_tensor, cached_records, write_csv=False)

        ordered_Y = torch.stack([detail["y"] for detail in candidate_details], dim=0).to(
            device=device, dtype=dtype
        )
        ordered_records = [detail["record"] for detail in candidate_details]
        return ordered_Y, ordered_records

    def seed_from_random_run(needed: int) -> int:
        if needed <= 0 or not cfg.random_run_path:
            return 0

        run_path = Path(cfg.random_run_path)
        if not run_path.exists():
            raise FileNotFoundError(f"Random run file not found: {run_path}")
        if run_path.suffix.lower() != ".csv":
            raise ValueError("Random run file must be a .csv progress file")

        selected_params: List[List[float]] = []
        selected_objectives: List[List[float]] = []
        selected_records: List[Dict[str, Any]] = []
        seen_keys: set = set()

        with open(run_path, "r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            fieldnames = set(reader.fieldnames or [])
            required_fields = {"key", "record_json"}
            required_fields.update({f"param_{name}" for name in param_names})
            required_fields.update({f"obj_{name}" for name in objective_names})
            missing = sorted(required_fields - fieldnames)
            if missing:
                raise ValueError(f"Random run CSV missing columns: {missing}")

            for row_index, row in enumerate(reader):
                if len(selected_params) >= needed:
                    break
                key = key_from_str(row["key"])
                if key in record_lookup or key in seen_keys:
                    continue

                params = [float(row[f"param_{name}"]) for name in param_names]
                objectives = [float(row[f"obj_{name}"]) for name in objective_names]

                record_json = row.get("record_json")
                record = json.loads(record_json) if record_json else {}
                if isinstance(record.get("key"), list):
                    record["key"] = tuple(record["key"])
                record.setdefault("key", key)
                record.setdefault("params_vector", params)
                record.setdefault(
                    "params",
                    {name: float(params[idx]) for idx, name in enumerate(param_names)},
                )
                record["cached_result"] = True
                record["seed_source"] = "random_run"
                record["random_run_path"] = str(run_path)
                record["random_run_row"] = row_index

                selected_params.append(params)
                selected_objectives.append(objectives)
                selected_records.append(record)
                seen_keys.add(key)

        if not selected_params:
            return 0

        batch_X = torch.tensor(selected_params, dtype=dtype, device=device)
        batch_Y = torch.tensor(selected_objectives, dtype=dtype, device=device)
        add_to_dataset(batch_X, batch_Y, selected_records, write_csv=True)
        print(f"[random] seeded {len(selected_params)} points from {run_path}")
        return len(selected_params)

    prefill_points: List[torch.Tensor] = []
    if cfg.include_model_points:
        candidate_prefill = strategy_extreme_points(
            runner.space, strategy=strategy, dtype=dtype, device=device
        )
        for point in candidate_prefill:
            key = make_param_key(point)
            if key in record_lookup:
                continue
            prefill_points.append(point)

    if prefill_points and train_X.shape[0] < cfg.n_init:
        slots = max(cfg.n_init - train_X.shape[0], 0)
        if slots > 0:
            prefill_tensor = torch.stack(prefill_points[:slots], dim=0).to(
                device=device, dtype=dtype
            )
            process_candidate_batch(prefill_tensor)

    current_initial = train_X.shape[0]
    if current_initial < cfg.n_init:
        random_needed = cfg.n_init - current_initial
        seeded = seed_from_random_run(random_needed)
        if seeded > 0:
            current_initial = train_X.shape[0]

    if current_initial < cfg.n_init:
        needed_init = cfg.n_init - current_initial
        init_pool_size = max(cfg.n_init * 4, needed_init + len(record_lookup))
        init_pool = generate_initial_data(init_pool_size, bounds, seed=cfg.seed).to(
            device=device, dtype=dtype
        )
        init_candidates: List[torch.Tensor] = []
        for point in init_pool:
            if make_param_key(point) in record_lookup:
                continue
            init_candidates.append(point)
            if len(init_candidates) >= needed_init:
                break
        if init_candidates:
            init_X = torch.stack(init_candidates, dim=0).to(device=device, dtype=dtype)
            process_candidate_batch(init_X)

    completed_iterations = max(progress_row_count() - cfg.n_init, 0)
    iteration = completed_iterations

    while True:
        if cfg.target_progress_rows is not None:
            rows_remaining = cfg.target_progress_rows - progress_row_count()
            if rows_remaining <= 0:
                break
            q = min(cfg.q, rows_remaining)
        else:
            if iteration >= cfg.n_iter:
                break
            q = cfg.q

        iteration += 1
        rows_before = progress_row_count()
        model = get_model(train_X, train_Y, bounds=bounds)
        acqf = get_nehi_acqf(model, train_X, train_Y, ref_point=list(cfg.ref_point))
        new_X = optimize_acqf_and_get_candidates(
            acqf,
            bounds=bounds,
            q=q,
        ).to(device=device, dtype=dtype)

        new_Y, _ = process_candidate_batch(new_X)
        rows_added = progress_row_count() - rows_before

        X_pf, Y_pf = compute_pareto(train_X, train_Y)
        hv = compute_hv(Y_pf, ref_point=list(cfg.ref_point))

        history.append(
            {
                "iter": iteration,
                "num_points": int(train_X.shape[-2]),
                "progress_rows": progress_row_count(),
                "progress_rows_added": rows_added,
                "pareto_size": int(Y_pf.shape[-2]),
                "hypervolume": hv,
            }
        )

        objective_values = [[float(v) for v in row.tolist()] for row in new_Y]
        if len(objective_values) == 1:
            objective_values = objective_values[0]

        row_progress = ""
        if cfg.target_progress_rows is not None:
            row_progress = f" | rows {progress_row_count():>3d}/{cfg.target_progress_rows}"

        print(
            f"Iter {iteration:>2d} | total pts {train_X.shape[-2]:>3d}{row_progress} | "
            f"Pareto {Y_pf.shape[-2]:>3d} | HV {hv:.4f} | y {objective_values}"
        )

    X_pf, Y_pf = compute_pareto(train_X, train_Y)
    hv = compute_hv(Y_pf, ref_point=list(cfg.ref_point))

    pareto = []
    for i in range(X_pf.shape[0]):
        vector = [float(v) for v in X_pf[i].tolist()]
        key = tuple(round(v, ROUND_DIGITS) for v in vector)
        record = record_lookup.get(key)
        pareto.append(
            {
                "x": vector,
                "objectives": [float(v) for v in Y_pf[i].tolist()],
                "record": record,
            }
        )

    results = {
        "config": {
            "bo": {
                "n_init": cfg.n_init,
                "n_iter": cfg.n_iter,
                "q": cfg.q,
                "seed": cfg.seed,
                "device": cfg.device,
                "dtype": str(cfg.dtype),
                "ref_point": list(cfg.ref_point),
                "out_path": cfg.out_path,
                "include_model_points": cfg.include_model_points,
                "target_progress_rows": cfg.target_progress_rows,
            },
            "param_names": runner.space.names,
        },
        "final_hypervolume": hv,
        "pareto": pareto,
        "all_X": train_X.tolist(),
        "all_Y": train_Y.tolist(),
        "history": history,
        "evaluations": evaluation_log,
    }

    # Resolve JSON output path: default under results/{strategy}/bo if not already under results
    out_path = Path(cfg.out_path)
    if Path("results") not in out_path.parents:
        base_dir = Path("results") / strategy_folder
        if cfg.results_suffix:
            base_dir = base_dir / cfg.results_suffix
        base_dir = base_dir / "bo"
        out_path = base_dir / out_path.name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"Saved Pareto results to: {os.path.abspath(str(out_path))}")

    return results


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Multi-objective BO for model merge experiments")
    p.add_argument("--config", type=str, help="Path to experiment JSON config (optional)", default="configs/qwen3_4B/linear_AB.json")
    p.add_argument("--n-init", type=int, help="Override: initial Sobol evaluations")
    p.add_argument("--n-iter", type=int, help="Override: BO iterations")
    p.add_argument("--q", type=int, help="Override: candidates per iteration")
    p.add_argument("--seed", type=int, help="Override: random seed")
    p.add_argument("--device", type=str, help="Override: torch device for BO tensors")
    p.add_argument("--dtype", type=str, help="Override: torch dtype for BO tensors")
    p.add_argument("--ref-point", type=float, nargs="+", help="Override: hypervolume reference point")
    p.add_argument("--out", type=str, help="Override: output JSON path")
    p.add_argument(
        "--random-run",
        type=str,
        help="Path to random-run CSV progress file; used to seed initial points when available",
    )
    p.add_argument(
        "--include-model-points",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="If true, seed BO with source-checkpoint parameter points supported by the strategy",
    )
    p.add_argument(
        "--resume-matching-progress",
        action="store_true",
        help=(
            "When the current signature's progress CSV is missing, resume from a single "
            "existing progress CSV with the same output stem in the same directory."
        ),
    )
    p.add_argument(
        "--target-progress-rows",
        type=int,
        help=(
            "Continue BO attempts until the progress CSV has this many unique rows. "
            "Cached duplicate proposals do not count toward the target."
        ),
    )
    return p


def apply_overrides(settings: BOSettings, args: argparse.Namespace, num_objectives: int) -> BOSettings:
    target_progress_rows = getattr(args, "target_progress_rows", None)
    data = {
        "n_init": args.n_init if args.n_init is not None else settings.n_init,
        "n_iter": args.n_iter if args.n_iter is not None else settings.n_iter,
        "q": args.q if args.q is not None else settings.q,
        "seed": args.seed if args.seed is not None else settings.seed,
        "device": args.device if args.device is not None else settings.device,
        "dtype": args.dtype if args.dtype is not None else settings.dtype,
        "ref_point": settings.ref_point,
        "out_path": args.out if args.out is not None else settings.out_path,
        "include_model_points": settings.include_model_points
        if args.include_model_points is None
        else args.include_model_points,
        "target_progress_rows": target_progress_rows
        if target_progress_rows is not None
        else settings.target_progress_rows,
    }
    if args.ref_point is not None:
        if len(args.ref_point) != num_objectives:
            raise ValueError("ref-point override must match number of objectives")
        data["ref_point"] = list(args.ref_point)
    return BOSettings(**data)


def main() -> None:
    args = build_argparser().parse_args()
    exp_cfg = load_experiment_config(args.config)
    bo_settings = apply_overrides(exp_cfg.bo, args, num_objectives=len(exp_cfg.objectives))

    runner = ExperimentRunner(exp_cfg)
    suffix = derive_config_suffix(args.config)

    bo_cfg = BOConfig(
        dim=runner.space.dim,
        n_init=bo_settings.n_init,
        n_iter=bo_settings.n_iter,
        q=bo_settings.q,
        seed=bo_settings.seed,
        device=bo_settings.device,
        dtype=resolve_torch_dtype(bo_settings.dtype),
        ref_point=tuple(bo_settings.ref_point),
        out_path=bo_settings.out_path,
        results_suffix=suffix,
        include_model_points=bo_settings.include_model_points,
        random_run_path=args.random_run,
        resume_matching_progress=args.resume_matching_progress,
        target_progress_rows=bo_settings.target_progress_rows,
    )
    run_bo_loop(bo_cfg, runner)


if __name__ == "__main__":
    main()
