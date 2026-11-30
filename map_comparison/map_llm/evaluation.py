from __future__ import annotations

import hashlib
import os
import shutil
import threading
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from lm_eval.evaluator import simple_evaluate
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager, get_task_dict
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hf_logging

from .config import EvaluationConfig, ObjectiveConfig


_MODEL_LOAD_LOCK = threading.Lock()
_TASK_LOAD_LOCK = threading.Lock()
_TASK_MANAGER_LOCK = threading.Lock()
_GLOBAL_TASK_MANAGER: TaskManager | None = None


def _is_code_task(task: str) -> bool:
    normalized = task.lower()
    return "humaneval" in normalized or "mbpp" in normalized


def _reset_code_eval_metric_cache() -> None:
    metrics_root = os.environ.get("HF_METRICS_CACHE")
    if metrics_root is None:
        try:
            from evaluate import config as evaluate_config

            metrics_root = str(evaluate_config.HF_METRICS_CACHE)
        except Exception:
            metrics_root = os.path.join(
                os.path.expanduser("~"), ".cache", "huggingface", "metrics"
            )

    cache_dir = Path(metrics_root).expanduser() / "code_eval"
    try:
        if cache_dir.exists():
            shutil.rmtree(cache_dir)
        (cache_dir / "default").mkdir(parents=True, exist_ok=True)
    except OSError as error:
        print(
            f"[eval] warning: could not reset code_eval cache at {cache_dir}: {error}"
        )


@dataclass(frozen=True)
class ObjectiveResult:
    name: str
    task: str
    metric: str
    value: float
    partition: str


class EvaluationSession:
    """Load one merged causal LM and evaluate all configured MAP objectives."""

    def __init__(self, model_path: str, config: EvaluationConfig, batch_size: int):
        self.model_path = model_path
        self.config = config
        self.batch_size = batch_size
        self._previous_grad_state = torch.is_grad_enabled()
        torch.set_grad_enabled(False)
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        hf_logging.set_verbosity_error()

        backend = config.backend.lower()
        if backend == "vllm":
            self._init_vllm()
        elif backend in {"hf", "huggingface"}:
            self._init_huggingface()
        else:
            raise ValueError("evaluation.backend must be 'vllm' or 'hf'")
        self.backend = backend

        global _GLOBAL_TASK_MANAGER
        with _TASK_MANAGER_LOCK:
            if _GLOBAL_TASK_MANAGER is None:
                _GLOBAL_TASK_MANAGER = TaskManager()
        self.task_manager = _GLOBAL_TASK_MANAGER
        warnings.filterwarnings(
            "ignore",
            message=r"Both `max_new_tokens` .* and `max_length`.*",
            category=UserWarning,
        )

    def _init_vllm(self) -> None:
        os.environ.setdefault("VLLM_USE_V1", "0")
        self._reset_vllm_distributed_state()
        try:
            from lm_eval.models.vllm_causallms import VLLM as EvalVLLM
        except ModuleNotFoundError as error:
            raise ImportError(
                "The vLLM evaluation backend is not installed. "
                "Install requirements-llm.txt or set evaluation.backend to 'hf'."
            ) from error

        model_kwargs = dict(self.config.model_kwargs)
        model_kwargs.setdefault("dtype", self.config.dtype)
        model_kwargs.setdefault("batch_size", self.batch_size)
        self.lm = EvalVLLM(
            pretrained=str(self.model_path),
            trust_remote_code=True,
            **model_kwargs,
        )
        self.model = getattr(self.lm, "model", None)
        self.tokenizer = getattr(self.lm, "tokenizer", None)
        self.simple_eval_device = None

    @staticmethod
    def _reset_vllm_distributed_state() -> None:
        """Allow repeated vLLM sessions in MAP's merge/evaluate loop."""

        try:
            from vllm.distributed import parallel_state
        except ModuleNotFoundError:
            parallel_state = None
        if parallel_state is not None:
            try:
                parallel_state.destroy_model_parallel()
            except Exception:
                pass
            try:
                parallel_state.destroy_distributed_environment()
            except Exception:
                pass

        distributed = getattr(torch, "distributed", None)
        if not distributed or not distributed.is_available():
            return
        try:
            if distributed.is_initialized():
                distributed.destroy_process_group()
        except Exception:
            pass

        distributed_c10d = getattr(distributed, "distributed_c10d", None)
        if distributed_c10d is None:
            return
        for attribute in (
            "_pg_map",
            "_pg_names",
            "_pg_group_ranks",
            "_tags_to_pg",
            "_pg_to_tag",
            "_pg_backend_config",
        ):
            cached = getattr(distributed_c10d, attribute, None)
            if isinstance(cached, dict):
                cached.clear()
        try:
            distributed_c10d._update_default_pg(None)
        except Exception:
            pass

    @staticmethod
    def _torch_dtype(name: str) -> torch.dtype:
        mapping = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
        }
        try:
            return mapping[name.lower()]
        except KeyError as error:
            raise ValueError(f"Unsupported evaluation dtype: {name}") from error

    def _init_huggingface(self) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            use_fast=True,
            trust_remote_code=True,
        )
        model_kwargs = dict(self.config.model_kwargs)
        model_kwargs.setdefault("dtype", self._torch_dtype(self.config.dtype))
        model_kwargs.setdefault("low_cpu_mem_usage", True)
        model_kwargs.setdefault("trust_remote_code", True)
        with _MODEL_LOAD_LOCK:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path, **model_kwargs
            ).to(self.config.device)
        self.lm = HFLM(
            pretrained=self.model,
            tokenizer=self.tokenizer,
            backend="causal",
            batch_size=self.batch_size,
        )
        self.simple_eval_device = self.config.device

    @staticmethod
    def _document_identifier(document: Any, fallback: int) -> str:
        if isinstance(document, dict):
            mapping = document
        else:
            try:
                mapping = dict(document)
            except (TypeError, ValueError):
                mapping = None
        if mapping is not None:
            for key in ("doc_id", "id", "idx", "guid", "example_id"):
                if mapping.get(key) is not None:
                    return str(mapping[key])
        for key in ("doc_id", "id", "idx", "guid", "example_id"):
            if hasattr(document, key) and getattr(document, key) is not None:
                return str(getattr(document, key))
        return str(fallback)

    @classmethod
    def _partition_indices(
        cls,
        task_object: Any,
        split_ratio: float,
        split_seed: int,
        partition: str,
    ) -> list[int]:
        if not 0.0 < split_ratio < 1.0:
            raise ValueError("split_ratio must lie strictly between zero and one")
        if partition not in {"primary", "complement"}:
            raise ValueError("partition must be 'primary' or 'complement'")

        documents = task_object.eval_docs
        if len(documents) < 2:
            raise ValueError("Cannot split a dataset with fewer than two examples")
        ordered: list[tuple[int, str, int]] = []
        for index in range(len(documents)):
            identifier = cls._document_identifier(documents[index], index)
            digest = hashlib.sha1(
                f"{identifier}|{split_seed}".encode("utf-8")
            ).hexdigest()
            ordered.append((int(digest, 16), identifier, index))
        ordered.sort()
        indices = [index for _, _, index in ordered]
        cut = int(round(len(indices) * split_ratio))
        cut = max(1, min(len(indices) - 1, cut))
        return indices[:cut] if partition == "primary" else indices[cut:]

    def evaluate(
        self,
        objective: ObjectiveConfig,
        *,
        partition: str,
        seed: int,
    ) -> ObjectiveResult:
        is_code_task = _is_code_task(objective.task)
        if is_code_task:
            os.environ["HF_ALLOW_CODE_EVAL"] = "1"
            _reset_code_eval_metric_cache()

        task_payload: list[Any]
        if objective.split:
            task_payload = [
                {
                    "task": objective.task,
                    "validation_split": objective.split,
                    "test_split": objective.split,
                }
            ]
        else:
            task_payload = [objective.task]

        with _TASK_LOAD_LOCK:
            task_dictionary = get_task_dict(
                task_payload, task_manager=self.task_manager
            )
        if len(task_dictionary) != 1:
            raise ValueError("Each MAP objective must resolve to exactly one lm-eval task")
        task_key, task_object = next(iter(task_dictionary.items()))
        indices = self._partition_indices(
            task_object,
            objective.split_ratio,
            objective.split_seed,
            partition,
        )

        generation_kwargs = {"temperature": 0.0, **objective.gen_kwargs}
        if objective.max_gen_toks is not None:
            if self.backend == "vllm":
                generation_kwargs["max_gen_toks"] = objective.max_gen_toks
            else:
                generation_kwargs["max_new_tokens"] = objective.max_gen_toks
        if self.backend == "vllm":
            generation_kwargs.setdefault("seed", seed)

        evaluation_kwargs = dict(objective.lm_eval_kwargs)
        evaluation_kwargs.setdefault("num_fewshot", objective.num_fewshot)
        if is_code_task:
            evaluation_kwargs.setdefault("confirm_run_unsafe_code", True)

        try:
            results = simple_evaluate(
                model=self.lm,
                tasks=[task_object],
                task_manager=self.task_manager,
                random_seed=seed,
                device=self.simple_eval_device,
                batch_size=objective.batch_size,
                gen_kwargs=generation_kwargs,
                samples={task_key: indices},
                **evaluation_kwargs,
            )
        finally:
            if is_code_task:
                _reset_code_eval_metric_cache()
        try:
            value = results["results"][objective.task][objective.metric]
        except KeyError as error:
            available = results.get("results", {}).get(objective.task, {})
            raise KeyError(
                f"Metric {objective.metric!r} missing for {objective.task!r}; "
                f"available metrics: {sorted(available)}"
            ) from error
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().item()
        return ObjectiveResult(
            name=objective.name,
            task=objective.task,
            metric=objective.metric,
            value=float(value),
            partition=partition,
        )

    def close(self) -> None:
        for attribute in ("model", "lm", "tokenizer"):
            if hasattr(self, attribute):
                delattr(self, attribute)
        if getattr(self, "backend", None) == "vllm":
            self._reset_vllm_distributed_state()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        torch.set_grad_enabled(self._previous_grad_state)

    def __enter__(self) -> "EvaluationSession":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
