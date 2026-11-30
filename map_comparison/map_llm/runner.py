from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Iterator, Sequence
from uuid import uuid4

import fcntl
import numpy as np

from .config import ExperimentConfig
from .evaluation import EvaluationSession
from .merge import ModelMerger
from .pareto import (
    hypervolume,
    nondominated_mask,
    optimize_surrogates,
    select_diverse_front_points,
)
from .sampling import bayesian_initial_design, bayesian_update_points, initial_points
from .surrogate import (
    QuadraticSurrogate,
    coefficient_of_determination,
    fit_quadratic_surrogate,
)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary_path, path)


_RUNTIME_DISTRIBUTIONS = (
    "deap",
    "lm_eval",
    "mergekit",
    "numpy",
    "scipy",
    "torch",
    "transformers",
    "vllm",
)


def _package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for distribution in _RUNTIME_DISTRIBUTIONS:
        try:
            versions[distribution] = version(distribution)
        except PackageNotFoundError:
            versions[distribution] = "missing"
    return versions


def _source_fingerprint() -> str:
    digest = hashlib.sha256()
    package_root = Path(__file__).resolve().parent
    source_paths = sorted(package_root.glob("*.py"))
    source_paths.append(package_root.parent / "run_map_llm.py")
    for path in source_paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _checkpoint_identity(value: str) -> dict[str, Any]:
    path = Path(value).expanduser()
    identity: dict[str, Any] = {"configured_path": value}
    if not path.exists():
        identity["state"] = "missing"
        return identity

    resolved = path.resolve()
    digest = hashlib.sha256()
    files = [resolved] if resolved.is_file() else sorted(
        item for item in resolved.rglob("*") if item.is_file()
    )
    total_size = 0
    latest_mtime_ns = 0
    for item in files:
        stat = item.stat()
        relative = item.name if resolved.is_file() else str(item.relative_to(resolved))
        digest.update(relative.encode("utf-8"))
        digest.update(str(stat.st_size).encode("ascii"))
        digest.update(str(stat.st_mtime_ns).encode("ascii"))
        total_size += stat.st_size
        latest_mtime_ns = max(latest_mtime_ns, stat.st_mtime_ns)
    identity.update(
        {
            "state": "present",
            "resolved_path": str(resolved),
            "file_count": len(files),
            "total_size": total_size,
            "latest_mtime_ns": latest_mtime_ns,
            "inventory_sha256": digest.hexdigest(),
        }
    )
    return identity


def _model_identities(config: ExperimentConfig) -> dict[str, dict[str, Any]]:
    values = {
        f"expert:{name}": path
        for name, path in zip(config.models.expert_names, config.models.experts)
    }
    if config.merge.strategy == "task_arithmetic" and config.models.base_model:
        values["base_model"] = config.models.base_model
    if config.models.tokenizer_source is not None:
        values["tokenizer_source"] = config.models.tokenizer_source
    return {name: _checkpoint_identity(value) for name, value in values.items()}


# Phase labels recorded on every evaluation. Reuse matches plain MAP's training
# records against Bayesian MAP's initial ones, so the two must stay in step.
_PLAIN_TRAINING_PHASE = "plain-training"
_BAYESIAN_INITIAL_PHASE = "bayesian-initial"

_RESUMABLE_MAP_FIELDS = (
    "plain_points",
    "bayesian_initial_points",
    "bayesian_update_points",
    "bayesian_iterations",
    "pareto_eval_points",
    "population_size",
    "generations",
    "ref_point",
    "results_root",
)


def _serialized_sha256(payload: Any) -> str:
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _config_snapshot(config: ExperimentConfig) -> tuple[str, dict[str, Any]]:
    config_data = asdict(config)
    return _serialized_sha256(config_data), config_data


def _fingerprint_payload(config: ExperimentConfig, method: str) -> dict[str, Any]:
    config_data = asdict(config)
    # Search schedules and output locations do not change an already measured
    # coefficient/objective score, so compatible records can survive budget edits.
    config_data.pop("name", None)
    for field_name in _RESUMABLE_MAP_FIELDS:
        config_data["map"].pop(field_name, None)
    config_data["merge"].pop("cleanup_after_eval", None)
    config_data["merge"].pop("output_root", None)
    return {
        "method": method,
        "score_config": config_data,
        "models": _model_identities(config),
        "source_sha256": _source_fingerprint(),
        "package_versions": _package_versions(),
    }


def _config_fingerprint(
    config: ExperimentConfig, method: str
) -> tuple[str, dict[str, Any]]:
    payload = _fingerprint_payload(config, method)
    return _serialized_sha256(payload), payload


def _score_fingerprint(payload: dict[str, Any]) -> str:
    """Hash of a fingerprint payload with ``method`` dropped.

    Two methods of one experiment differ only by that key, so equal score
    fingerprints mean a number measured under one method is equally valid
    under the other.
    """
    return _serialized_sha256(
        {key: value for key, value in payload.items() if key != "method"}
    )


def _resume_fingerprint(payload: dict[str, Any]) -> str:
    """Compare experiment settings, independently of the pod and code checkout.

    Full fingerprints remain provenance. Resuming an existing method trusts
    that relocated checkpoints still contain the same models in the same roles.
    This projection also works on manifests written before portable resume.
    """
    config_data = json.loads(json.dumps(payload["score_config"]))
    models = config_data["models"]
    experts = models.pop("experts")
    base_model = models.pop("base_model", None)
    tokenizer = models.pop("tokenizer_source", None)
    models["expert_count"] = len(experts)
    models["has_base_model"] = base_model is not None
    if tokenizer is None:
        tokenizer_role = None
    elif tokenizer in experts:
        tokenizer_role = f"expert:{experts.index(tokenizer)}"
    elif tokenizer == base_model:
        tokenizer_role = "base_model"
    else:
        tokenizer_role = "external"
    models["tokenizer_role"] = tokenizer_role
    return _serialized_sha256({"method": payload["method"], "score_config": config_data})


@contextmanager
def _exclusive_run_lock(method_root: Path) -> Iterator[None]:
    method_root.mkdir(parents=True, exist_ok=True)
    lock_path = method_root / ".run.lock"
    with lock_path.open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                f"Another process is already running this method directory: {method_root}"
            ) from error
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class EvaluationCache:
    """Append-only objective cache isolated to one MAP method."""

    def __init__(self, method_root: Path, config: ExperimentConfig, method: str):
        method_root.mkdir(parents=True, exist_ok=True)
        self.path = method_root / "evaluations.jsonl"
        self.manifest_path = method_root / "run_config.json"
        self.fingerprint, fingerprint_inputs = _config_fingerprint(config, method)
        self.config_snapshot_sha256, config_data = _config_snapshot(config)
        self._records: dict[
            tuple[tuple[str, ...], str, str, str], dict[str, Any]
        ] = {}

        activated_utc = datetime.now(timezone.utc).isoformat()
        current_history_entry = {
            "activated_utc": activated_utc,
            "config_sha256": self.config_snapshot_sha256,
            "config": config_data,
        }
        if self.manifest_path.exists():
            with self.manifest_path.open("r", encoding="utf-8") as handle:
                manifest = json.load(handle)
            if manifest.get("fingerprint") != self.fingerprint:
                previous_inputs = manifest.get("fingerprint_inputs")
                if (not previous_inputs or
                        _resume_fingerprint(previous_inputs) !=
                        _resume_fingerprint(fingerprint_inputs)):
                    raise RuntimeError(
                        f"Score-affecting configuration changed for {method_root}. "
                        "Use a new experiment name or search seed; budget-only fields "
                        "may be changed in place."
                    )
                fingerprint_history = manifest.setdefault("fingerprint_history", [])
                fingerprint_history.append({
                    "fingerprint": manifest["fingerprint"],
                    "fingerprint_inputs": previous_inputs,
                    "superseded_utc": activated_utc,
                })
                manifest["fingerprint"] = self.fingerprint
                manifest["fingerprint_inputs"] = fingerprint_inputs
                print(
                    f"[resume] {method_root}: experiment settings match; "
                    "accepting changed checkpoint locations or runtime provenance"
                )

            previous_config = manifest.get("config", {})
            previous_snapshot = manifest.get(
                "active_config_sha256",
                _serialized_sha256(previous_config),
            )
            history = list(manifest.get("config_history", []))
            if not history:
                history.append(
                    {
                        "activated_utc": manifest.get("created_utc"),
                        "config_sha256": previous_snapshot,
                        "config": previous_config,
                    }
                )
            if previous_snapshot != self.config_snapshot_sha256:
                history.append(current_history_entry)
            manifest.update(
                {
                    "schema_version": 3,
                    "search_seed": config.map.seed,
                    "evaluation_seed": config.evaluation.seed,
                    "active_config_sha256": self.config_snapshot_sha256,
                    "config_history": history,
                    "config": config_data,
                }
            )
            _write_json(self.manifest_path, manifest)
        else:
            _write_json(
                self.manifest_path,
                {
                    "schema_version": 3,
                    "created_utc": activated_utc,
                    "method": method,
                    "search_seed": config.map.seed,
                    "evaluation_seed": config.evaluation.seed,
                    "fingerprint": self.fingerprint,
                    "fingerprint_inputs": fingerprint_inputs,
                    "active_config_sha256": self.config_snapshot_sha256,
                    "config_history": [current_history_entry],
                    "runtime": {"python": sys.version},
                    "config": config_data,
                },
            )

        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                        self._records[self._key_from_record(record)] = record
                    except (KeyError, TypeError, ValueError) as error:
                        raise ValueError(
                            f"Invalid evaluation cache record at {self.path}:{line_number}"
                        ) from error
        if self._records:
            print(f"[resume] loaded {len(self._records)} saved {method} objective values")

    @staticmethod
    def _coefficient_key(coefficients: Sequence[float]) -> tuple[str, ...]:
        return tuple(f"{float(value):.10f}" for value in coefficients)

    @classmethod
    def _key(
        cls,
        coefficients: Sequence[float],
        objective_name: str,
        partition: str,
        phase: str,
    ) -> tuple[tuple[str, ...], str, str, str]:
        return cls._coefficient_key(coefficients), objective_name, partition, phase

    @classmethod
    def _key_from_record(
        cls, record: dict[str, Any]
    ) -> tuple[tuple[str, ...], str, str, str]:
        return cls._key(
            record["coefficients"],
            record["objective"],
            record["partition"],
            record["phase"],
        )

    def get(
        self,
        coefficients: Sequence[float],
        objective_name: str,
        partition: str,
        phase: str,
    ) -> dict[str, Any] | None:
        return self._records.get(
            self._key(coefficients, objective_name, partition, phase)
        )

    def put(self, record: dict[str, Any]) -> None:
        key = self._key_from_record(record)
        if key in self._records:
            return
        serialized = json.dumps(record, sort_keys=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(serialized + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self._records[key] = record


class CandidateEvaluator:
    def __init__(self, config: ExperimentConfig, cache: EvaluationCache):
        self.config = config
        self.cache = cache
        self.merger = ModelMerger(config)

    def evaluate(
        self,
        coefficients: Sequence[float],
        requests: Sequence[tuple[int, str]],
        *,
        phase: str,
    ) -> dict[tuple[int, str], float]:
        coefficients = [float(value) for value in coefficients]
        values: dict[tuple[int, str], float] = {}
        pending: list[tuple[int, str]] = []
        for objective_index, partition in requests:
            objective = self.config.objectives[objective_index]
            record = self.cache.get(coefficients, objective.name, partition, phase)
            if record is None:
                pending.append((objective_index, partition))
            else:
                values[(objective_index, partition)] = float(record["value"])

        if not pending:
            print(f"[cache] {phase}: reused {len(requests)} objective result(s)")
            return values

        model_path: Path | None = None
        candidate_evaluation_id = uuid4().hex
        merge_started = time.perf_counter()
        try:
            model_path, slug, merge_materialized = self.merger.materialize(
                coefficients
            )
            merge_seconds = time.perf_counter() - merge_started
            batch_size = max(
                self.config.objectives[index].batch_size for index, _ in pending
            )
            session_started = time.perf_counter()
            with EvaluationSession(
                str(model_path), self.config.evaluation, batch_size
            ) as session:
                session_load_seconds = time.perf_counter() - session_started
                for objective_index, partition in pending:
                    objective = self.config.objectives[objective_index]
                    print(
                        f"[eval] {phase}: {slug} / {objective.name} / {partition}"
                    )
                    evaluation_started = time.perf_counter()
                    result = session.evaluate(
                        objective,
                        partition=partition,
                        seed=self.config.evaluation.seed,
                    )
                    evaluation_seconds = time.perf_counter() - evaluation_started
                    record = {
                        "schema_version": 3,
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "coefficients": coefficients,
                        "merge_strategy": self.config.merge.strategy,
                        "parameters": dict(zip(self.config.parameter_names, coefficients)),
                        "expert_weights": self.config.expert_weights(coefficients),
                        "objective": objective.name,
                        "task": objective.task,
                        "metric": objective.metric,
                        "partition": partition,
                        "value": result.value,
                        "search_seed": self.config.map.seed,
                        "evaluation_seed": self.config.evaluation.seed,
                        "cache_fingerprint": self.cache.fingerprint,
                        "config_snapshot_sha256": (
                            self.cache.config_snapshot_sha256
                        ),
                        "candidate_evaluation_id": candidate_evaluation_id,
                        "merge_materialized": merge_materialized,
                        "session_load_seconds": session_load_seconds,
                        "objective_records_in_candidate_process": len(pending),
                        "merge_timing_shared_across_candidate_records": True,
                        "session_timing_shared_across_candidate_records": True,
                        "phase": phase,
                        "merge_slug": slug,
                        "merge_seconds": merge_seconds,
                        "evaluation_seconds": evaluation_seconds,
                    }
                    self.cache.put(record)
                    values[(objective_index, partition)] = result.value
        finally:
            if model_path is not None:
                self.merger.cleanup(model_path)
        return values


def _fit_all(
    point_sets: Sequence[np.ndarray],
    target_sets: Sequence[np.ndarray],
) -> tuple[list[QuadraticSurrogate], list[float]]:
    surrogates: list[QuadraticSurrogate] = []
    train_r2: list[float] = []
    for points, targets in zip(point_sets, target_sets):
        surrogate = fit_quadratic_surrogate(points, targets)
        surrogates.append(surrogate)
        train_r2.append(coefficient_of_determination(surrogate, points, targets))
    return surrogates, train_r2


def _reuse_plain_initial_evaluations(
    config: ExperimentConfig,
    cache: EvaluationCache,
    method_root: Path,
) -> int:
    """Copy plain MAP's scores for the shared initial design into this cache.

    Bayesian MAP now opens on exactly the points plain MAP starts from and
    scores them identically -- same primary split, same evaluation seed,
    temperature zero -- so without this both runs merge and evaluate the same
    checkpoints. Values are copied only when the plain run's score-affecting
    configuration, checkpoints, sources and package versions all match this
    run's, and anything missing is simply evaluated as before.
    """
    donor_root = method_root.parent / "plain"
    manifest_path = donor_root / "run_config.json"
    records_path = donor_root / "evaluations.jsonl"
    if not manifest_path.exists() or not records_path.exists():
        print(f"[reuse] no plain run at {donor_root}; evaluating the initial design")
        return 0

    with manifest_path.open("r", encoding="utf-8") as handle:
        donor_inputs = json.load(handle).get("fingerprint_inputs")
    # _score_fingerprint drops the "method" key, so which method is named
    # here is immaterial; what is compared is everything else.
    expected = _score_fingerprint(_fingerprint_payload(config, "plain"))
    if not donor_inputs or _score_fingerprint(donor_inputs) != expected:
        print(
            f"[reuse] plain run at {donor_root} was measured under a different "
            "score configuration; evaluating the initial design instead"
        )
        return 0

    donor_records: dict[tuple[tuple[str, ...], str, str, str], dict[str, Any]] = {}
    with records_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if record["phase"] != _PLAIN_TRAINING_PHASE:
                    continue
                donor_records[EvaluationCache._key_from_record(record)] = record
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid evaluation cache record at {records_path}:{line_number}"
                ) from error

    points = bayesian_initial_design(
        config.resolved_bayesian_initial_points,
        config.dimension,
        config.map.seed,
    )
    reused = 0
    requested = 0
    for point in points:
        coefficients = [float(value) for value in point]
        for objective in config.objectives:
            requested += 1
            record = donor_records.get(
                EvaluationCache._key(
                    coefficients, objective.name, "primary", _PLAIN_TRAINING_PHASE
                )
            )
            if record is None or not np.isfinite(float(record["value"])):
                continue
            imported = dict(record)
            imported["phase"] = _BAYESIAN_INITIAL_PHASE
            imported["cache_fingerprint"] = cache.fingerprint
            imported["config_snapshot_sha256"] = cache.config_snapshot_sha256
            imported["merge_materialized"] = False
            imported["reused_from"] = {
                "method": "plain",
                "phase": _PLAIN_TRAINING_PHASE,
                "run": str(donor_root),
                "timestamp_utc": record.get("timestamp_utc"),
                "cache_fingerprint": record.get("cache_fingerprint"),
            }
            cache.put(imported)
            reused += 1
    print(
        f"[reuse] took {reused}/{requested} initial objective values from "
        f"{donor_root}"
    )
    return reused


def _run_plain_training(
    config: ExperimentConfig,
    evaluator: CandidateEvaluator,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    points = initial_points(
        config.resolved_plain_points,
        config.dimension,
        config.map.seed,
        shared_count=config.resolved_bayesian_initial_points,
    )
    targets = np.empty((len(points), len(config.objectives)), dtype=float)
    requests = [(index, "primary") for index in range(len(config.objectives))]
    for point_index, point in enumerate(points):
        print(f"[plain] training candidate {point_index + 1}/{len(points)}")
        result = evaluator.evaluate(point, requests, phase=_PLAIN_TRAINING_PHASE)
        for objective_index in range(len(config.objectives)):
            targets[point_index, objective_index] = result[
                (objective_index, "primary")
            ]
    return (
        [points.copy() for _ in config.objectives],
        [targets[:, index].copy() for index in range(len(config.objectives))],
    )


def _run_bayesian_training(
    config: ExperimentConfig,
    evaluator: CandidateEvaluator,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    shared_points = bayesian_initial_design(
        config.resolved_bayesian_initial_points,
        config.dimension,
        config.map.seed,
    )
    rounds = config.bayesian_rounds(len(shared_points))
    print(
        f"[bayesian] initial design: {len(shared_points)} points "
        f"({config.resolved_bayesian_initial_points} shared with BayOpt), "
        f"{rounds} update rounds"
    )
    point_sets = [shared_points.copy() for _ in config.objectives]
    target_lists: list[list[float]] = [[] for _ in config.objectives]
    initial_requests = [
        (objective_index, "primary")
        for objective_index in range(len(config.objectives))
    ]
    for point_index, point in enumerate(shared_points):
        print(f"[bayesian] initial candidate {point_index + 1}/{len(shared_points)}")
        result = evaluator.evaluate(
            point, initial_requests, phase=_BAYESIAN_INITIAL_PHASE
        )
        for objective_index in range(len(config.objectives)):
            target_lists[objective_index].append(
                result[(objective_index, "primary")]
            )

    for iteration in range(rounds):
        for objective_index, objective in enumerate(config.objectives):
            current_targets = np.asarray(target_lists[objective_index], dtype=float)
            surrogate = fit_quadratic_surrogate(
                point_sets[objective_index], current_targets
            )
            proposal_seed = (
                config.map.seed + 10_000 * (objective_index + 1) + iteration
            )
            np.random.seed(proposal_seed)
            random.seed(proposal_seed)
            proposed = bayesian_update_points(
                point_sets[objective_index],
                current_targets,
                surrogate,
                count=config.map.bayesian_update_points,
            )
            for proposal_index, point in enumerate(proposed):
                print(
                    f"[bayesian] iteration {iteration + 1}/"
                    f"{rounds}, {objective.name} candidate "
                    f"{proposal_index + 1}/{len(proposed)}"
                )
                result = evaluator.evaluate(
                    point,
                    [(objective_index, "primary")],
                    phase=f"bayesian-update-{iteration + 1}-{objective.name}",
                )
                point_sets[objective_index] = np.vstack(
                    (point_sets[objective_index], point)
                )
                target_lists[objective_index].append(
                    result[(objective_index, "primary")]
                )

    return point_sets, [np.asarray(values, dtype=float) for values in target_lists]


def _training_rows(
    config: ExperimentConfig,
    point_sets: Sequence[np.ndarray],
    target_sets: Sequence[np.ndarray],
) -> dict[str, list[dict[str, Any]]]:
    return {
        objective.name: [
            {
                "coefficients": point.tolist(),
                "parameters": dict(zip(config.parameter_names, point.tolist())),
                "expert_weights": config.expert_weights(point),
                "value": float(value),
            }
            for point, value in zip(points, targets)
        ]
        for objective, points, targets in zip(
            config.objectives, point_sets, target_sets
        )
    }

def _partition_masks(
    primary: np.ndarray, complement: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the primary front and its conditional held-out front masks."""
    primary_mask = nondominated_mask(primary)
    primary_indices = np.flatnonzero(primary_mask)
    complement_mask = np.zeros(len(primary), dtype=bool)
    if len(primary_indices):
        conditional_mask = nondominated_mask(complement[primary_indices])
        complement_mask[primary_indices[conditional_mask]] = True
    return primary_mask, complement_mask



def _write_pareto_csv(
    path: Path,
    config: ExperimentConfig,
    decisions: np.ndarray,
    predicted: np.ndarray,
    primary: np.ndarray,
    complement: np.ndarray,
) -> None:
    primary_mask, complement_mask = _partition_masks(primary, complement)
    fieldnames = ["alpha"] if config.merge.strategy == "linear" else []
    fieldnames.extend(f"coefficient_{name}" for name in config.models.expert_names)
    fieldnames.extend(f"predicted_{item.name}" for item in config.objectives)
    fieldnames.extend(f"primary_{item.name}" for item in config.objectives)
    fieldnames.extend(f"complement_{item.name}" for item in config.objectives)
    fieldnames.extend(["primary_nondominated", "complement_nondominated"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row_index in range(len(decisions)):
            row: dict[str, Any] = {}
            if config.merge.strategy == "linear":
                row["alpha"] = float(decisions[row_index, 0])
            for name, value in zip(
                config.models.expert_names, config.expert_weights(decisions[row_index])
            ):
                row[f"coefficient_{name}"] = float(value)
            for objective_index, objective in enumerate(config.objectives):
                row[f"predicted_{objective.name}"] = float(
                    predicted[row_index, objective_index]
                )
                row[f"primary_{objective.name}"] = float(
                    primary[row_index, objective_index]
                )
                row[f"complement_{objective.name}"] = float(
                    complement[row_index, objective_index]
                )
            row["primary_nondominated"] = bool(primary_mask[row_index])
            row["complement_nondominated"] = bool(complement_mask[row_index])
            writer.writerow(row)


def run_method(
    config: ExperimentConfig,
    method: str,
    *,
    reuse_plain_initial: bool = True,
) -> Path:
    if method not in {"plain", "bayesian"}:
        raise ValueError("method must be 'plain' or 'bayesian'")
    config.validate()
    run_root = (
        Path(config.map.results_root).expanduser().resolve()
        / config.name
        / f"seed-{config.map.seed}"
    )
    method_root = run_root / method
    status_path = method_root / "status.json"
    with _exclusive_run_lock(method_root):
        status = {
            "schema_version": 2,
            "state": "running",
            "method": method,
            "search_seed": config.map.seed,
            "evaluation_seed": config.evaluation.seed,
            "config_snapshot_sha256": _config_snapshot(config)[0],
            "started_utc": datetime.now(timezone.utc).isoformat(),
        }
        _write_json(status_path, status)
        try:
            result = _run_method(
                config,
                method,
                method_root,
                reuse_plain_initial=reuse_plain_initial,
            )
        except Exception as error:
            status.update(
                {
                    "state": "failed",
                    "failed_utc": datetime.now(timezone.utc).isoformat(),
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )
            _write_json(status_path, status)
            raise
        status.update(
            {
                "state": "completed",
                "completed_utc": datetime.now(timezone.utc).isoformat(),
                "summary": str(result),
            }
        )
        _write_json(status_path, status)
        return result


def _run_method(
    config: ExperimentConfig,
    method: str,
    method_root: Path,
    *,
    reuse_plain_initial: bool = True,
) -> Path:
    random.seed(config.map.seed)
    np.random.seed(config.map.seed)
    cache = EvaluationCache(method_root, config, method)
    evaluator = CandidateEvaluator(config, cache)
    started = time.perf_counter()

    reused_initial_evaluations = 0
    if method == "plain":
        point_sets, target_sets = _run_plain_training(config, evaluator)
    else:
        if reuse_plain_initial and not cache._records:
            reused_initial_evaluations = _reuse_plain_initial_evaluations(
                config, cache, method_root
            )
        point_sets, target_sets = _run_bayesian_training(config, evaluator)
    surrogates, train_r2 = _fit_all(point_sets, target_sets)

    pareto_decisions, pareto_predictions = optimize_surrogates(
        surrogates,
        dimension=config.dimension,
        population_size=config.map.population_size,
        generations=config.map.generations,
        seed=config.map.seed,
    )
    if len(pareto_decisions) == 0:
        raise RuntimeError("NSGA-III returned an empty predicted Pareto front")
    selected_decisions, selected_predictions = select_diverse_front_points(
        pareto_decisions,
        pareto_predictions,
        config.map.pareto_eval_points,
    )

    primary = np.empty(
        (len(selected_decisions), len(config.objectives)), dtype=float
    )
    complement = np.empty_like(primary)
    requests = [
        (objective_index, partition)
        for objective_index in range(len(config.objectives))
        for partition in ("primary", "complement")
    ]
    for point_index, point in enumerate(selected_decisions):
        print(
            f"[{method}] Pareto candidate {point_index + 1}/"
            f"{len(selected_decisions)}"
        )
        result = evaluator.evaluate(point, requests, phase=f"{method}-pareto")
        for objective_index in range(len(config.objectives)):
            primary[point_index, objective_index] = result[
                (objective_index, "primary")
            ]
            complement[point_index, objective_index] = result[
                (objective_index, "complement")
            ]

    primary_mask, complement_mask = _partition_masks(primary, complement)
    independent_complement_mask = nondominated_mask(complement)
    elapsed_seconds = time.perf_counter() - started
    summary = {
        "schema_version": 3,
        "experiment": config.name,
        "method": method,
        "search_seed": config.map.seed,
        "evaluation_seed": config.evaluation.seed,
        "reused_initial_evaluations": reused_initial_evaluations,
        "cache_fingerprint": cache.fingerprint,
        "config_snapshot_sha256": cache.config_snapshot_sha256,
        "merge_strategy": config.merge.strategy,
        "merge_equation": config.merge_equation,
        "parameter_order": config.parameter_names,
        "decision_dimension": config.dimension,
        "coefficient_bounds": [0.0, 1.0],
        "objective_order": [objective.name for objective in config.objectives],
        "expert_order": config.models.expert_names,
        "training_point_counts": {
            objective.name: int(len(points))
            for objective, points in zip(config.objectives, point_sets)
        },
        "training_observations": _training_rows(
            config, point_sets, target_sets
        ),
        "surrogates": [
            {
                "objective": objective.name,
                "parameters": surrogate.parameters.tolist(),
                "training_r2": float(r2),
            }
            for objective, surrogate, r2 in zip(
                config.objectives, surrogates, train_r2
            )
        ],
        "predicted_pareto_front": {
            "coefficients": pareto_decisions.tolist(),
            "expert_weights": [config.expert_weights(point) for point in pareto_decisions],
            "objectives": pareto_predictions.tolist(),
        },
        "evaluated_pareto_candidates": {
            "coefficients": selected_decisions.tolist(),
            "expert_weights": [config.expert_weights(point) for point in selected_decisions],
            "predicted_objectives": selected_predictions.tolist(),
            "primary_objectives": primary.tolist(),
            "complement_objectives": complement.tolist(),
            "primary_nondominated_indices": np.flatnonzero(primary_mask).tolist(),
            "complement_nondominated_indices": np.flatnonzero(
                complement_mask
            ).tolist(),
            "complement_independent_nondominated_indices": np.flatnonzero(
                independent_complement_mask
            ).tolist(),
        },
        "hypervolume": {
            "reference_point": config.map.ref_point,
            "primary": hypervolume(primary, config.map.ref_point),
            # Keep the held-out split out of candidate selection: use only
            # coefficients selected on the primary front.
            "complement": hypervolume(
                complement[primary_mask], config.map.ref_point
            ),
            "heldout_from_primary_front": hypervolume(
                complement[primary_mask], config.map.ref_point
            ),
            "complement_independent_diagnostic": hypervolume(
                complement, config.map.ref_point
            ),
        },
        "wall_seconds": elapsed_seconds,
        "evaluation_cache": str(cache.path),
        "config": asdict(config),
    }
    summary_path = method_root / "summary.json"
    _write_json(summary_path, summary)
    _write_pareto_csv(
        method_root / "pareto_evaluations.csv",
        config,
        selected_decisions,
        selected_predictions,
        primary,
        complement,
    )
    print(f"[{method}] wrote {summary_path}")
    return summary_path
