"""
Two-stage variant of bo_multi_objective.py.

Each objective is evaluated twice per merged model:
- stage 1: the configured primary split component (used for BO)
- stage 2: the complementary split component (logged as *_test)
"""

from __future__ import annotations

import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from queue import SimpleQueue
from typing import Any, Dict, List, Optional, Tuple

import torch

import bo_multi_objective as base
from evaluation import EvalRequest, EvalResult, EvaluationSession

ORIGINAL_COMPUTE_CONFIG_SIGNATURE = base.compute_config_signature
TWO_STAGE_EVAL_MODE = "primary_plus_complement_logged_test"


def _with_test_suffix(output_path: Optional[str]) -> Optional[str]:
    if output_path is None:
        return None

    path = Path(output_path)
    if path.suffix:
        return str(path.with_name(f"{path.stem}_test{path.suffix}"))
    return str(path.with_name(f"{path.name}_test"))


def _default_two_stage_out_path(out_path: str) -> str:
    path = Path(out_path)
    if "_two_stage" in path.stem:
        return out_path
    if path.suffix:
        return str(path.with_name(f"{path.stem}_two_stage{path.suffix}"))
    return str(path.with_name(f"{path.name}_two_stage"))


def compute_config_signature(
    exp_cfg: base.ExperimentConfig,
    bo_cfg: base.BOConfig,
) -> str:
    payload = {
        "base_signature": ORIGINAL_COMPUTE_CONFIG_SIGNATURE(exp_cfg, bo_cfg),
        "evaluation_mode": TWO_STAGE_EVAL_MODE,
    }
    return hashlib.sha1(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()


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
        + [f"obj_{name}_test" for name in objective_names]
        + ["record_json"]
    )
    file_exists = csv_path.exists()

    if file_exists:
        with open(csv_path, "r", encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh)
            existing_header = next(reader, [])
        if existing_header and existing_header != fieldnames:
            raise ValueError(
                f"Existing CSV header for {csv_path} does not match the two-stage schema. "
                "Use a fresh output path or remove the old progress CSV."
            )

    with open(csv_path, "a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()

        for record, objective_row in zip(records, objectives.detach().cpu()):
            row = {
                "config_signature": config_signature,
                "key": base.key_to_str(tuple(record["key"])),
                "record_json": json.dumps(record),
            }
            for name, value in zip(param_names, record["params_vector"]):
                row[f"param_{name}"] = value
            for name, value in zip(objective_names, objective_row.tolist()):
                row[f"obj_{name}"] = float(value)

            test_values = {
                objective_record["objective"]: objective_record.get("test_value")
                for objective_record in record.get("objectives", [])
            }
            for name in objective_names:
                row[f"obj_{name}_test"] = test_values.get(name)

            writer.writerow(row)


class TwoStageExperimentRunner(base.ExperimentRunner):
    def _build_stage_requests(
        self,
        objective: base.ObjectiveConfig,
        slug: str,
    ) -> Tuple[EvalRequest, EvalRequest]:
        primary_request = objective.make_request(slug)
        if primary_request.split_ratio is None:
            raise ValueError(
                f"Two-stage evaluation requires split_ratio for objective '{objective.name}'"
            )

        partition = primary_request.split_partition or "primary"
        if partition not in {"primary", "complement"}:
            raise ValueError("split_partition must be 'primary' or 'complement'")
        if partition != "primary":
            raise ValueError(
                f"Two-stage evaluation expects objective '{objective.name}' to use the primary split "
                "for stage 1"
            )

        secondary_request = deepcopy(primary_request)
        secondary_request.split_partition = "complement"
        secondary_request.output_path = _with_test_suffix(primary_request.output_path)
        return primary_request, secondary_request

    def _run_single_objective_evaluation(
        self,
        merged_path: str,
        slug: str,
        objective: base.ObjectiveConfig,
        *,
        device_override: Optional[str] = None,
    ) -> Tuple[EvalResult, EvalResult]:
        session_kwargs = dict(objective.session_kwargs())
        if device_override is not None:
            session_kwargs["device"] = device_override

        session = EvaluationSession(
            model_path=merged_path,
            **session_kwargs,
        )
        try:
            primary_request, secondary_request = self._build_stage_requests(objective, slug)
            primary_result = session.evaluate(primary_request)
            secondary_result = session.evaluate(secondary_request)
            return primary_result, secondary_result
        finally:
            session.close()

    def _run_grouped_objective_evaluations(
        self,
        merged_path: str,
        slug: str,
        objectives: List[base.ObjectiveConfig],
    ) -> List[Tuple[base.ObjectiveConfig, EvalResult, EvalResult]]:
        if not objectives:
            return []

        session = EvaluationSession(
            model_path=merged_path,
            **objectives[0].session_kwargs(),
        )
        try:
            results: List[Tuple[base.ObjectiveConfig, EvalResult, EvalResult]] = []
            for objective in objectives:
                primary_request, secondary_request = self._build_stage_requests(objective, slug)
                primary_result = session.evaluate(primary_request)
                secondary_result = session.evaluate(secondary_request)
                results.append((objective, primary_result, secondary_result))
            return results
        finally:
            session.close()

    def _evaluate_objectives_for_merge(
        self,
        merged_path: str,
        slug: str,
    ) -> List[Tuple[base.ObjectiveConfig, EvalResult, EvalResult]]:
        objectives = list(self.config.objectives)
        if not objectives:
            return []

        def should_auto_assign(obj: base.ObjectiveConfig) -> bool:
            if obj.cuda_visible_devices is not None:
                return False
            device = (obj.device or "").lower()
            return device.startswith("cuda") and ":" not in device

        auto_indices = [idx for idx, obj in enumerate(objectives) if should_auto_assign(obj)]
        gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if base.BACKEND == "vllm":
            gpu_count = 1
        use_parallel = gpu_count > 1 and len(auto_indices) > 0

        if not use_parallel:
            grouped_objectives: List[
                Tuple[Tuple[Any, ...], List[Tuple[int, base.ObjectiveConfig]]]
            ] = []
            for index, objective in enumerate(objectives):
                key = objective.session_key()
                for existing_key, entries in grouped_objectives:
                    if existing_key == key:
                        entries.append((index, objective))
                        break
                else:
                    grouped_objectives.append((key, [(index, objective)]))

            results_buffer: List[
                Optional[Tuple[base.ObjectiveConfig, EvalResult, EvalResult]]
            ] = [None] * len(objectives)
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
        results_buffer: List[
            Optional[Tuple[base.ObjectiveConfig, EvalResult, EvalResult]]
        ] = [None] * len(objectives)

        def worker(
            index: int,
        ) -> Tuple[int, base.ObjectiveConfig, EvalResult, EvalResult]:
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
                        primary_result, secondary_result = self._run_single_objective_evaluation(
                            merged_path,
                            slug,
                            objective,
                            device_override=device_override,
                        )
                    except Exception as exc:  # noqa: BLE001
                        if attempt >= max_attempts:
                            raise RuntimeError(
                                f"Evaluation failed after {max_attempts} attempts for objective "
                                f"'{objective.name}'"
                            ) from exc
                        print(
                            f"[eval] retrying objective '{objective.name}' on "
                            f"{device_override or objective.device} "
                            f"(attempt {attempt + 1}/{max_attempts}) after error: {exc}"
                        )
                        continue
                    else:
                        return index, objective, primary_result, secondary_result
            finally:
                if assigned_gpu is not None:
                    gpu_queue.put(assigned_gpu)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(worker, idx): idx for idx in auto_indices}
            for future in futures:
                index, objective, primary_result, secondary_result = future.result()
                results_buffer[index] = (objective, primary_result, secondary_result)

        for index, objective in enumerate(objectives):
            if results_buffer[index] is None:
                primary_result, secondary_result = self._run_single_objective_evaluation(
                    merged_path,
                    slug,
                    objective,
                )
                results_buffer[index] = (objective, primary_result, secondary_result)

        return [result for result in results_buffer if result is not None]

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

            objective_results = self._evaluate_objectives_for_merge(merged_path, slug)
            for objective, primary_result, secondary_result in objective_results:
                objective_values.append(primary_result.metric_value)
                objective_records.append(
                    {
                        "objective": objective.name,
                        "task": objective.task,
                        "metric": primary_result.metric_name,
                        "value": primary_result.metric_value,
                        "output_path": primary_result.output_path,
                        "test_metric": secondary_result.metric_name,
                        "test_value": secondary_result.metric_value,
                        "test_output_path": secondary_result.output_path,
                    }
                )
            if self.cleanup_after_eval:
                self._cleanup_merge_artifact(merged_path)
                artifact_cleaned = True

            values.append(objective_values)
            vector_list = [float(v) for v in vector.tolist()]
            record_key = base.make_param_key_from_sequence(vector_list)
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
                    "evaluation_mode": TWO_STAGE_EVAL_MODE,
                }
            )

        values_tensor = torch.tensor(values, dtype=dtype, device=device)
        return values_tensor, records


def build_argparser():
    parser = base.build_argparser()
    parser.description = "Multi-objective BO with primary/complement two-stage evaluation"
    return parser


def main() -> None:
    base.append_progress_rows = append_progress_rows
    base.compute_config_signature = compute_config_signature

    args = build_argparser().parse_args()
    exp_cfg = base.load_experiment_config(args.config)
    bo_settings = base.apply_overrides(
        exp_cfg.bo,
        args,
        num_objectives=len(exp_cfg.objectives),
    )
    if args.out is None:
        bo_settings.out_path = _default_two_stage_out_path(bo_settings.out_path)

    runner = TwoStageExperimentRunner(exp_cfg)
    suffix = base.derive_config_suffix(args.config)

    bo_cfg = base.BOConfig(
        dim=runner.space.dim,
        n_init=bo_settings.n_init,
        n_iter=bo_settings.n_iter,
        q=bo_settings.q,
        seed=bo_settings.seed,
        device=bo_settings.device,
        dtype=base.resolve_torch_dtype(bo_settings.dtype),
        ref_point=tuple(bo_settings.ref_point),
        out_path=bo_settings.out_path,
        results_suffix=suffix,
        include_model_points=bo_settings.include_model_points,
        random_run_path=args.random_run,
        target_progress_rows=bo_settings.target_progress_rows,
    )
    base.run_bo_loop(bo_cfg, runner)


if __name__ == "__main__":
    main()
