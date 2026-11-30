from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import threading
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from lm_eval.evaluator import simple_evaluate
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager, get_task_dict
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hf_logging


_MODEL_LOAD_LOCK = threading.Lock()
_TASK_LOAD_LOCK = threading.Lock()
# Single TaskManager instance to avoid concurrent YAML constructor swaps
_TASK_MANAGER_LOCK = threading.Lock()
_GLOBAL_TASK_MANAGER: Optional[TaskManager] = None
_CODE_EVAL_OPT_IN_FORCED = False


def _is_code_eval_task(task: str) -> bool:
    normalized = task.lower()
    return "humaneval" in normalized or "mbpp" in normalized


def _reset_code_eval_metric_cache() -> None:
    metrics_root = os.environ.get("HF_METRICS_CACHE")
    if metrics_root is None:
        try:
            from evaluate import config as evaluate_config

            metrics_root = str(evaluate_config.HF_METRICS_CACHE)
        except Exception:  # noqa: BLE001
            metrics_root = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "metrics")

    cache_dir = Path(metrics_root).expanduser() / "code_eval"
    try:
        if cache_dir.exists():
            shutil.rmtree(cache_dir)
        (cache_dir / "default").mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"[eval] warning: could not reset code_eval metric cache at {cache_dir}: {exc}")


def _ensure_code_eval_opt_in(task: str) -> None:
    """Opt into HF code evaluation when running code tasks."""
    global _CODE_EVAL_OPT_IN_FORCED
    if not _is_code_eval_task(task):
        return
    if os.environ.get("HF_ALLOW_CODE_EVAL") == "1":
        return
    os.environ["HF_ALLOW_CODE_EVAL"] = "1"
    if not _CODE_EVAL_OPT_IN_FORCED:
        print("[eval] HF_ALLOW_CODE_EVAL=1 set for code-eval task; ensure you are sandboxed.")
        _CODE_EVAL_OPT_IN_FORCED = True


def _maybe_confirm_unsafe_code(task: str, eval_kwargs: Dict[str, Any]) -> None:
    """Enable lm_eval's unsafe-code confirmation for code benchmarks by default."""
    if _is_code_eval_task(task):
        eval_kwargs.setdefault("confirm_run_unsafe_code", True)


@dataclass
class EvalRequest:
    """Describes a single lm_eval evaluation."""

    task: str
    metric: str
    batch_size: Optional[int] = None
    max_gen_toks: Optional[int] = None
    gen_kwargs: Dict[str, Any] = field(default_factory=dict)
    lm_eval_kwargs: Dict[str, Any] = field(default_factory=dict)
    num_fewshot: Optional[int] = None
    limit: Optional[int] = None
    random_seed: int = 42
    output_path: Optional[str] = None
    split: Optional[str] = None
    shuffle_samples: bool = False
    sample_seed: Optional[int] = None
    split_ratio: Optional[float] = None
    split_partition: str = "primary"
    split_seed: Optional[int] = None


@dataclass
class EvalResult:
    metric_value: float
    metric_name: str
    raw_results: Dict[str, Any]
    output_path: Optional[str] = None


@dataclass
class EvaluationSession:
    """Loads a HuggingFace causal LM once and evaluates multiple tasks."""

    model_path: str
    device: str = "cuda"
    dtype: str = "float16"
    batch_size: int = 16
    cuda_visible_devices: Optional[str] = None
    trust_remote_code: bool = True
    tokenizer_kwargs: Dict[str, Any] = field(default_factory=dict)
    model_kwargs: Dict[str, Any] = field(default_factory=dict)
    backend: str = "vllm"

    def __post_init__(self) -> None:
        if self.cuda_visible_devices is not None:
            os.environ.setdefault("CUDA_VISIBLE_DEVICES", self.cuda_visible_devices)
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

        self._prev_grad_enabled = torch.is_grad_enabled()
        torch.set_grad_enabled(False)
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.benchmark = True

        hf_logging.set_verbosity_error()
        backend = (self.backend or "vllm").lower()
        self._backend = backend

        if backend in {"hf", "huggingface"}:
            self._init_hf_backend()
        elif backend == "vllm":
            self._init_vllm_backend()
        else:
            raise ValueError("backend must be either 'hf' or 'vllm'")

        global _GLOBAL_TASK_MANAGER
        with _TASK_MANAGER_LOCK:
            if _GLOBAL_TASK_MANAGER is None:
                _GLOBAL_TASK_MANAGER = TaskManager()
        self.task_manager = _GLOBAL_TASK_MANAGER

        # Suppress duplicate warning globally
        warnings.filterwarnings(
            "ignore",
            message=r"Both `max_new_tokens` .* and `max_length`\(=.*\) seem to have been set",
            category=UserWarning,
        )

    @staticmethod
    def _resolve_dtype(dtype: str) -> torch.dtype:
        mapping = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "half": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
        }
        try:
            return mapping[dtype.lower()]
        except KeyError as exc:
            raise ValueError(f"Unsupported dtype '{dtype}'. Supported: {sorted(mapping)}") from exc

    @staticmethod
    def _normalize_vllm_dtype(dtype: Optional[str]) -> str:
        if dtype is None:
            return "auto"
        mapping = {
            "float16": "float16",
            "fp16": "float16",
            "half": "float16",
            "bfloat16": "bfloat16",
            "bf16": "bfloat16",
            "float32": "float32",
            "fp32": "float32",
            "auto": "auto",
        }
        normalized = dtype.lower()
        try:
            return mapping[normalized]
        except KeyError as exc:
            raise ValueError(
                f"Unsupported dtype '{dtype}' for vllm backend. Supported: {sorted(mapping)}"
            ) from exc

    def _init_hf_backend(self) -> None:
        dtype = self._resolve_dtype(self.dtype)

        tokenizer_defaults = {"use_fast": True, "trust_remote_code": self.trust_remote_code}
        tokenizer_defaults.update(self.tokenizer_kwargs)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, **tokenizer_defaults)

        model_defaults = {
            "dtype": dtype,
            "low_cpu_mem_usage": True,
            "trust_remote_code": self.trust_remote_code,
        }
        model_defaults.update(self.model_kwargs)

        # HF model loading with low_cpu_mem_usage isn't thread-safe, so guard it here.
        with _MODEL_LOAD_LOCK:
            self.model = AutoModelForCausalLM.from_pretrained(self.model_path, **model_defaults).to(self.device)

        # Avoid HF warning about both max_new_tokens and max_length
        self.lm = HFLM(pretrained=self.model, tokenizer=self.tokenizer, backend="causal", batch_size=self.batch_size)
        self._simple_eval_device = self.device

    def _init_vllm_backend(self) -> None:
        self._reset_vllm_distributed_state()
        try:
            from lm_eval.models.vllm_causallms import VLLM as EvalVLLM
        except ModuleNotFoundError as exc:
            raise ImportError(
                "vLLM backend requested but missing dependencies."
            ) from exc

        pretrained_arg = self.model_path
        try:
            if os.path.exists(pretrained_arg):
                pretrained_arg = os.path.abspath(pretrained_arg)
        except Exception:
            pass

        vllm_args: Dict[str, Any] = {
            "pretrained": pretrained_arg,
            "trust_remote_code": self.trust_remote_code,
        }

        if "dtype" in self.model_kwargs:
            vllm_args["dtype"] = self._normalize_vllm_dtype(self.model_kwargs["dtype"])
        else:
            vllm_args["dtype"] = self._normalize_vllm_dtype(self.dtype)

        user_model_kwargs = dict(self.model_kwargs)
        user_model_kwargs.pop("dtype", None)

        if "batch_size" in user_model_kwargs:
            vllm_args["batch_size"] = user_model_kwargs.pop("batch_size")
        else:
            vllm_args["batch_size"] = self.batch_size

        vllm_args.update(user_model_kwargs)
        # Note: vLLM 0.6.6 does not support a 'deterministic' engine argument.
        # Determinism is handled via per-request seeds in evaluate().

        # Note: multi-GPU data parallel setups are non-trivial; default to tensor_parallel_size from kwargs if present.
        self.lm = EvalVLLM(**vllm_args)
        self.tokenizer = getattr(self.lm, "tokenizer", None)
        self.model = getattr(self.lm, "model", None)
        self._simple_eval_device = None

    @staticmethod
    def _reset_vllm_distributed_state() -> None:
        try:
            from vllm.distributed import parallel_state as ps
        except ModuleNotFoundError:
            ps = None

        if ps is not None:
            try:
                ps.destroy_model_parallel()
            except Exception:
                pass
            try:
                ps.destroy_distributed_environment()
            except Exception:
                pass

        dist = getattr(torch, "distributed", None)
        if not dist or not dist.is_available():
            return

        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            pass

        dist_c10d = getattr(dist, "distributed_c10d", None)
        if dist_c10d is None:
            return

        # Clear cached mappings so a new PG can be created cleanly.
        cache_attrs = [
            "_pg_map",
            "_pg_names",
            "_pg_group_ranks",
            "_tags_to_pg",
            "_pg_to_tag",
            "_pg_backend_config",
        ]
        for attr in cache_attrs:
            try:
                cached = getattr(dist_c10d, attr, None)
                if isinstance(cached, dict):
                    cached.clear()
            except Exception:
                pass

        try:
            dist_c10d._update_default_pg(None, None)
        except Exception:
            pass

        for attr in ("_default_pg_init_method", "_pg_default_device"):
            try:
                if hasattr(dist_c10d, attr):
                    setattr(dist_c10d, attr, None)
            except Exception:
                pass

        group_mod = getattr(dist, "group", None)
        if group_mod is not None and hasattr(group_mod, "WORLD"):
            try:
                group_mod.WORLD = None
            except Exception:
                pass

    def evaluate(self, request: EvalRequest) -> EvalResult:
        per_request_batch = request.batch_size or self.batch_size

        is_code_eval_task = _is_code_eval_task(request.task)
        _ensure_code_eval_opt_in(request.task)
        if is_code_eval_task:
            _reset_code_eval_metric_cache()

        gen_kwargs = dict(request.gen_kwargs)
        if self._backend == "vllm":
            max_tokens_override = None
            for legacy_key in ("max_gen_toks", "max_tokens", "max_new_tokens"):
                if legacy_key in gen_kwargs and max_tokens_override is None:
                    max_tokens_override = gen_kwargs.pop(legacy_key)
                else:
                    gen_kwargs.pop(legacy_key, None)
            if request.max_gen_toks is not None and max_tokens_override is None:
                max_tokens_override = request.max_gen_toks
            if max_tokens_override is not None:
                gen_kwargs["max_gen_toks"] = max_tokens_override
            # Ensure per-request deterministic sampling in vLLM
            gen_kwargs.setdefault("seed", request.random_seed)
        else:
            if request.max_gen_toks is not None:
                gen_kwargs.setdefault("max_new_tokens", request.max_gen_toks)

        eval_kwargs = dict(request.lm_eval_kwargs)
        eval_kwargs.setdefault("num_fewshot", request.num_fewshot or 0)

        limit_value: Optional[Union[int, float]] = request.limit
        if "limit" in eval_kwargs:
            limit_from_kwargs = eval_kwargs.pop("limit")
            if limit_value is None:
                limit_value = limit_from_kwargs

        if limit_value is not None and isinstance(limit_value, (int, float)) and limit_value < 0:
            raise ValueError("limit must be non-negative")

        if request.split_ratio is not None and request.shuffle_samples:
            raise ValueError("split_ratio and shuffle_samples cannot be used together")

        task_payload: List[Union[str, Dict[str, Any], Any]]
        if request.split:
            task_override: Dict[str, Any] = {"task": request.task}
            # Mirror split override for both validation and test to cover task defaults.
            task_override["validation_split"] = request.split
            task_override["test_split"] = request.split
            task_payload = [task_override]
        else:
            task_payload = [request.task]

        task_objects: Optional[Dict[str, Any]] = None

        def ensure_task_objects() -> Dict[str, Any]:
            nonlocal task_objects
            if task_objects is None:
                with _TASK_LOAD_LOCK:
                    if task_objects is None:
                        task_objects = get_task_dict(task_payload, task_manager=self.task_manager)
            return task_objects

        samples: Optional[Dict[str, List[int]]] = None
        if request.split_ratio is not None:
            if not (0.0 < request.split_ratio < 1.0):
                raise ValueError("split_ratio must be in the interval (0, 1)")
            if request.limit is not None or "limit" in eval_kwargs:
                raise ValueError("Cannot combine split_ratio with limit")

            split_seed = request.split_seed if request.split_seed is not None else request.random_seed

            sampled_tasks = ensure_task_objects()
            if len(sampled_tasks) != 1:
                raise ValueError("split_ratio currently supports only single-task evaluations")

            task_key, task_obj = next(iter(sampled_tasks.items()))
            total_examples = len(task_obj.eval_docs)
            if total_examples < 2:
                raise ValueError("Cannot split a dataset with fewer than two examples")

            ordered_indices = self._order_indices_by_doc(task_obj, split_seed)
            raw_cut = int(round(total_examples * request.split_ratio))
            cut = max(1, min(total_examples - 1, raw_cut))

            partition = request.split_partition or "primary"
            if partition not in {"primary", "complement"}:
                raise ValueError("split_partition must be 'primary' or 'complement'")

            primary_indices = ordered_indices[:cut]
            complement_indices = ordered_indices[cut:]
            subset = primary_indices if partition == "primary" else complement_indices

            samples = {task_key: subset}
            task_payload = [task_obj]
            limit_value = None

        if request.shuffle_samples:
            if limit_value is None:
                raise ValueError("shuffle_samples requires --limit to be set")
            if not isinstance(limit_value, int):
                raise TypeError("shuffle_samples currently requires an integer limit")

            sample_seed = request.sample_seed if request.sample_seed is not None else request.random_seed
            sampled_tasks = ensure_task_objects()
            if len(sampled_tasks) != 1:
                raise ValueError("shuffle_samples is only supported for single-task evaluations")

            task_key, task_obj = next(iter(sampled_tasks.items()))
            total_examples = len(task_obj.eval_docs)
            sample_count = min(limit_value, total_examples)

            if sample_count == 0:
                limit_value = 0
            else:
                rng = random.Random(sample_seed)
                indices = rng.sample(range(total_examples), k=sample_count)
                indices.sort()
                samples = {task_key: indices}
                task_payload = [task_obj]
                limit_value = None

        loaded_tasks = ensure_task_objects()
        task_payload = list(loaded_tasks.values())

        _maybe_confirm_unsafe_code(request.task, eval_kwargs)

        eval_phase_start = time.perf_counter()
        try:
            results = simple_evaluate(
                model=self.lm,
                tasks=task_payload,
                task_manager=self.task_manager,
                random_seed=request.random_seed,
                device=self._simple_eval_device,
                batch_size=per_request_batch,
                gen_kwargs=gen_kwargs,
                limit=limit_value,
                samples=samples,
                **eval_kwargs,
            )
        except TypeError as exc:
            try:
                tasks_snapshot = ensure_task_objects()
            except Exception:  # noqa: BLE001
                tasks_snapshot = None
            if tasks_snapshot:
                for task_name, task_obj in tasks_snapshot.items():
                    proc_attr = getattr(task_obj.config, 'process_results', None)
                    print(
                        f"[debug] task='{task_name}' process_results type={type(proc_attr)} value={proc_attr}",
                    )
                    metric_map = getattr(task_obj, '_metric_fn_list', {})
                    print(f"[debug] task='{task_name}' metric_fn_list keys={list(metric_map.keys())}")
            raise
        finally:
            if is_code_eval_task:
                _reset_code_eval_metric_cache()

        eval_phase_seconds = time.perf_counter() - eval_phase_start
        print(f"[eval] simple_evaluate phase: {eval_phase_seconds:.2f}s")

        metric_value = self._extract_metric(results, request.task, request.metric)

        output_path = request.output_path
        if output_path is not None:
            self._dump_results(results, output_path)

        return EvalResult(
            metric_value=metric_value,
            metric_name=request.metric,
            raw_results=results,
            output_path=output_path,
        )

    @staticmethod
    def _order_indices_by_doc(task_obj: Any, seed: int) -> List[int]:
        docs = task_obj.eval_docs
        total = len(docs)
        ordered: List[Tuple[int, str, int]] = []
        for idx in range(total):
            doc = docs[idx]
            doc_identifier = EvaluationSession._extract_doc_identifier(doc, idx)
            key_bytes = f"{doc_identifier}|{seed}".encode("utf-8")
            digest = hashlib.sha1(key_bytes).hexdigest()
            hash_int = int(digest, 16)
            ordered.append((hash_int, doc_identifier, idx))
        ordered.sort()
        return [idx for _, _, idx in ordered]

    @staticmethod
    def _extract_doc_identifier(doc: Any, fallback: int) -> str:
        candidate = None
        if isinstance(doc, dict):
            candidate = EvaluationSession._doc_id_from_mapping(doc)
        else:
            try:
                as_dict = dict(doc)
            except (TypeError, ValueError):
                as_dict = None
            if as_dict is not None:
                candidate = EvaluationSession._doc_id_from_mapping(as_dict)
            else:
                candidate = EvaluationSession._doc_id_from_attributes(doc)
        if candidate is None:
            candidate = str(fallback)
        return candidate

    @staticmethod
    def _doc_id_from_mapping(mapping: Dict[str, Any]) -> Optional[str]:
        for key in ("doc_id", "id", "idx", "guid", "example_id"):
            value = mapping.get(key)
            if value is not None:
                return str(value)
        return None

    @staticmethod
    def _doc_id_from_attributes(obj: Any) -> Optional[str]:
        for key in ("doc_id", "id", "idx", "guid", "example_id"):
            if hasattr(obj, key):
                value = getattr(obj, key)
                if value is not None:
                    return str(value)
        return None

    @staticmethod
    def _extract_metric(results: Dict[str, Any], task: str, metric: str) -> float:
        try:
            value = results["results"][task][metric]
        except KeyError as exc:
            raise KeyError(f"Metric '{metric}' not found in results for task '{task}'") from exc
        if isinstance(value, (np.generic,)):
            return float(value)
        if isinstance(value, torch.Tensor):
            return float(value.detach().cpu().item())
        if isinstance(value, (int, float)):
            return float(value)
        raise TypeError(f"Metric '{metric}' has unsupported type {type(value)}")

    @staticmethod
    def _dump_results(results: Dict[str, Any], output_path: str) -> None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2, default=EvaluationSession._json_default)
        print(f"[eval] saved results -> {output_path}")

    @staticmethod
    def _json_default(o: Any) -> Any:
        if isinstance(o, (np.integer, np.floating, np.bool_)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, torch.Tensor):
            return o.detach().cpu().tolist()
        return str(o)

    def close(self) -> None:
        # Explicitly release GPU memory if possible
        if hasattr(self, "model"):
            del self.model
        if hasattr(self, "lm"):
            del self.lm
        if hasattr(self, "tokenizer"):
            del self.tokenizer
        if getattr(self, "_backend", None) == "vllm":
            self._reset_vllm_distributed_state()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        prev_grad_enabled = getattr(self, "_prev_grad_enabled", None)
        if prev_grad_enabled is not None:
            torch.set_grad_enabled(prev_grad_enabled)
            del self._prev_grad_enabled


__all__ = ["EvalRequest", "EvalResult", "EvaluationSession"]
