#!/usr/bin/env python3
"""Direct CLIP task-vector experiment runner for BO, plain MAP and Bayesian MAP.

Edit model/seeds/budgets in run_scripts/clip_task_vector/run_*.sh (or MAP's
run/task_vector/run_*.sh). This file contains CLI defaults, budgets, the three
search loops, saving/resume and reporting. Search mathematics is in
clip_task_vector_search.py; image evaluation is MAP/clip_task_vector_backend.py.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import copy, deepcopy
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import platform
import sys

import clip_task_vector_search as algorithms
from clip_task_vector_search import (VERSION, coefficient_key, coefficients, digest,
                                     fitting_design, initial_design, quadratic_size, step_seed)

REPO = Path(__file__).resolve().parent
DEFAULT_MAP_ROOT = REPO.parent / "MAP"
DEFAULT_RESULTS = REPO / "results" / VERSION
DEFAULT_CHECKPOINTS_ROOT = Path("/mnt/data/users/utkarsh.agarwal/bayopt_models/clip/task_vectors_checkpoints")
TASKS = ("MNIST", "SVHN", "GTSRB", "Cars", "DTD", "EuroSAT", "RESISC45", "SUN397")
METHODS = ("bo", "map", "map_bayesian")
MODELS = ("ViT-B-32", "ViT-B-16")

@dataclass(frozen=True)
class Protocol:
    task_count: int
    seed: int = 42
    iterations: int = 60
    final_points: int = 25
    n_init: int | None = None
    model: str = "ViT-B-32"

    def __post_init__(self):
        if self.model not in MODELS:
            raise ValueError(f"model must be one of {MODELS}")
        if self.task_count not in (2, 4, 6, 8):
            raise ValueError("task_count must be 2, 4, 6 or 8")
        if not 0 <= self.seed < 2**32:
            raise ValueError("seed must be in [0, 2**32)")
        if self.iterations < 1 or self.final_points < 1:
            raise ValueError("iterations and final_points must be positive")
        if self.shared_count < self.task_count:
            raise ValueError("The shared block must include every expert one-hot")
        if self.plain_fit_count < max(self.shared_count, quadratic_size(self.task_count)):
            raise ValueError("Merge budget cannot fit the shared block, full MAP quadratic and final points")

    @property
    def tasks(self):
        return TASKS[:self.task_count]

    @property
    def shared_count(self):
        # The existing BayOpt rule is 2*(dimension+1), not 2*dimension+1.
        return 2 * (self.task_count + 1) if self.n_init is None else self.n_init

    @property
    def total_merges(self):
        return self.shared_count + self.iterations

    @property
    def plain_fit_count(self):
        return self.total_merges - self.final_points

    def bayesian_budget(self, warmup=None):
        warmup = max(self.shared_count, quadratic_size(self.task_count)) if warmup is None else warmup
        remaining = self.total_merges - warmup - self.final_points
        if remaining < 0:
            raise ValueError("Quadratic fitting and MAP final candidates exceed the reference budget")
        rounds = (remaining + self.task_count - 1) // self.task_count
        adaptive = rounds * self.task_count
        total = warmup + adaptive + self.final_points
        return {"fitting_points": warmup, "full_rounds": rounds, "adaptive_merges": adaptive,
                "total_merges": total, "rounding_extra_merges": total - self.total_merges}

    def describe(self):
        bayes = self.bayesian_budget()
        return {
            "version": VERSION, **asdict(self), "model": self.model, "tasks": list(self.tasks),
            "merge": "base + sum(c_i * (expert_i - base))", "bounds": [0.0, 1.0],
            "shared_initial_points": self.shared_count, "reference_merge_budget": self.total_merges,
            "bo_total_search_merges": self.total_merges, "plain_map_total_merges": self.total_merges,
            "plain_fitting_points": self.plain_fit_count,
            "bayesian_map_budget": bayes,
            "bo_and_plain_validation_task_calls": self.total_merges * self.task_count,
            "bayesian_map_minimum_validation_task_calls": (
                (bayes["fitting_points"] + self.final_points) * self.task_count + bayes["adaptive_merges"]),
            "map_final_test_task_calls": self.final_points * self.task_count,
            "bo_test_task_calls": "validation_Pareto_size * task_count; no fixed cap or padding",
            "reference_calls_per_split": self.task_count,
            "budget_unit": "unique search coefficient configurations (logical merges), including cached shared points",
            "test_policy": "BO: test all validation-Pareto configurations after search. MAP: freeze final candidates, evaluate both splits in one model pass, report test HV on their validation-Pareto subset.",
        }


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    directory = os.open(str(path.parent), os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def write_json(path, value):
    atomic_text(Path(path), json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def read_json(path):
    return json.loads(Path(path).read_text())


def require_clean_start(directory, allowed=()):
    """A missing state file is not permission to overwrite orphaned results."""
    directory = Path(directory)
    if not directory.exists():
        return
    permitted = {".lock", "logs", *allowed}
    existing = sorted(p.name for p in directory.iterdir() if p.name not in permitted)
    if existing:
        raise ValueError(f"No state.json in {directory}, but existing results were found: {existing}. "
                         "Refusing to overwrite them; restore state.json or choose a new results root")


def write_csv(path, rows, fields):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()})
    atomic_text(Path(path), stream.getvalue())


@contextmanager
def locked(directory, *, wait=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            if not wait:
                raise RuntimeError(f"Another process is using {directory}; retry after it finishes") from exc
            print(f"[shared] Waiting for another method to finish writing {directory}", flush=True)
            fcntl.flock(handle, fcntl.LOCK_EX)
            print(f"[shared] Shared measurements are available: {directory}", flush=True)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def measure_task(path, state, backend, record, task, split, owner):
    existing = record.setdefault("measurements", {}).setdefault(split, {}).get(task)
    if existing is not None:
        return existing
    attempt = {"id": len(state["attempts"]), "record_id": record["id"], "task": task,
               "split": split, "owner": owner, "started_at": now(), "status": "running"}
    # A killed process can leave a running attempt; never count it as success.
    for previous in state["attempts"]:
        if previous["status"] == "running":
            previous["status"] = "interrupted_unknown"
    state["attempts"].append(attempt)
    write_json(path, state)
    try:
        result = backend.evaluate(record["coefficients"], task, split)
        correct, total, accuracy = int(result["correct"]), int(result["total"]), float(result["accuracy"])
        if total <= 0 or not 0 <= correct <= total or not math.isfinite(accuracy) or abs(accuracy - correct / total) > 1e-12:
            raise ValueError("Evaluator returned inconsistent accuracy/counts")
        saved = {**result, "accuracy": accuracy, "correct": correct, "total": total,
                 "split_id": backend.split_identity(task, split)["split_id"]}
    except BaseException as error:
        attempt.update(status="failed" if isinstance(error, Exception) else "interrupted_unknown",
                       error=f"{type(error).__name__}: {error}", completed_at=now())
        write_json(path, state)
        raise
    record["measurements"][split][task] = saved
    attempt.update(status="complete", completed_at=now(), correct=correct, total=total,
                   encoder_merges_performed=result.get("encoder_merges_performed", 0))
    write_json(path, state)
    return saved


def source_identity(map_root):
    import hashlib
    sources = {"runner/" + name: REPO / name for name in
               ("run_clip_task_vector.py", "clip_task_vector_search.py")}
    sources.update({"map/" + name: Path(map_root) / name for name in
                    ("MAP.py", "utils.py", "Sampling.py", "clip_map_backend.py", "clip_map_surrogate.py", "clip_task_vector_backend.py")})
    sources.update({"bo/" + name: REPO / "clip_merge" / name for name in
                    ("acquisition.py", "partition_worker.py")})
    packages = {name: importlib.metadata.version(name) for name in
                ("torch", "torchvision", "open-clip-torch", "numpy", "scipy", "deap", "botorch", "gpytorch", "moocore")}
    return {"sources": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in sources.items()},
            "packages": packages}


def vector(record, tasks, split="validation"):
    measured = record.get("measurements", {}).get(split, {})
    return [measured[t]["accuracy"] for t in tasks] if all(t in measured for t in tasks) else None


def record(identifier, point, phase, requested_tasks, metadata=None):
    return {"id": identifier, "coefficients": point,
            "coefficient_key": None if point is None else coefficient_key(point),
            "phase": phase, "requested_tasks": list(requested_tasks), "measurements": {},
            "proposal": metadata or {}}


def ensure_shared(directory, protocol, backend, sources, owner, *, test_reference=False):
    """Any method can produce the immutable common design and its measured scores."""
    shared = directory / "shared"
    manifest = {"version": VERSION, "protocol": asdict(protocol), "inputs": backend.provenance,
                "code": sources, "design": initial_design(protocol)}
    identity = digest(manifest)
    with locked(shared, wait=True):
        manifest_path, state_path = shared / "manifest.json", shared / "state.json"
        if state_path.exists() and not manifest_path.exists():
            raise ValueError(f"Shared state exists without its manifest at {shared}; refusing to replace its provenance")
        if not state_path.exists():
            require_clean_start(shared, allowed=("manifest.json",))
        if manifest_path.exists():
            if read_json(manifest_path) != manifest:
                raise ValueError("Shared experiment inputs/code/design changed; use a new results root")
        else:
            write_json(manifest_path, manifest)
        if state_path.exists():
            state = read_json(state_path)
            if state["identity"] != identity:
                raise ValueError("Shared measurement state does not match its manifest")
        else:
            state = {"identity": identity, "attempts": [], "records": [
                record(f"shared-{i:04d}", point, "shared_initial", protocol.tasks)
                for i, point in enumerate(manifest["design"])],
                "references": {"validation": record("reference-validation", None, "reference", protocol.tasks)}}
        if test_reference:
            reference = state["references"].setdefault("test", record("reference-test", None, "reference", protocol.tasks))
            for task in protocol.tasks:
                measure_task(state_path, state, backend, reference, task, "test", owner)
        else:
            for item in [state["references"]["validation"], *state["records"]]:
                for task in protocol.tasks:
                    measure_task(state_path, state, backend, item, task, "validation", owner)
        write_json(state_path, state)
    return state


class Experiment:
    def __init__(self, protocol, method, directory, backend, sources, *, resume=False,
                 population_size=100, generations=150, batch_limit=1, partition_workers=1,
                 heldout=True):
        if method not in ("bo", "map", "map_bayesian"):
            raise ValueError(f"Unknown method: {method}")
        self.protocol, self.method, self.directory = protocol, method, Path(directory)
        self.backend, self.sources, self.tasks = backend, sources, list(protocol.tasks)
        self.options = dict(population_size=population_size, generations=generations,
                            batch_limit=batch_limit, partition_workers=partition_workers, heldout=heldout)
        self.path = self.directory / method
        self.resume = resume

    @property
    def merge_budget(self):
        return (self.protocol.bayesian_budget(self.warmup_count)["total_merges"]
                if self.method == "map_bayesian" else self.protocol.total_merges)

    def run(self):
        # Validate budget/rank without evaluating anything.
        self.design, self.warmup_count = fitting_design(self.protocol)
        with locked(self.path):
            state_path = self.path / "state.json"
            configuration_path = self.path / "configuration.json"
            configuration = {"version": VERSION, "protocol": asdict(self.protocol), "method": self.method,
                             "options": self.options, "input_identity": digest(self.backend.provenance),
                             "code": self.sources}
            config_id = digest(configuration)
            if state_path.exists():
                if not self.resume:
                    raise ValueError(f"Saved run exists: {self.path}. Use --resume or a new results root")
                self.state = read_json(state_path)
                if self.state["configuration_id"] != config_id:
                    raise ValueError("Run configuration/input/code changed; cannot resume")
                if not configuration_path.exists() or read_json(configuration_path) != configuration:
                    raise ValueError("Saved run configuration is missing or changed; refusing to replace it")
                if self.state["status"] == "complete":
                    print(f"[complete] Preserving completed results: {self.path}", flush=True)
                    return self.state
            else:
                require_clean_start(self.path, allowed=("configuration.json",))
                if configuration_path.exists() and read_json(configuration_path) != configuration:
                    raise ValueError("An incompatible configuration exists without state.json; refusing to overwrite it")
                self.state = {"configuration_id": config_id, "status": "created", "records": [],
                              "attempts": [], "progress": [], "references": {}, "frozen_final_ids": None,
                              "validation_pareto_ids": None,
                              "warmup_count": self.warmup_count}
                write_json(configuration_path, configuration)
            self.save()
            try:
                self._run_search()
            except BaseException:
                self.state["status"] = "interrupted"
                self.save()
                self.export()
                raise
            self.state["status"] = "complete"
            self.save()
            self.export()
            return self.state

    def _run_search(self):
        shared = ensure_shared(self.directory, self.protocol, self.backend, self.sources, self.method)
        self.state["shared_identity"] = shared["identity"]
        self.state["references"]["validation"] = deepcopy(shared["references"]["validation"])
        for source in shared["records"]:
            existing = next((r for r in self.state["records"] if r["id"] == source["id"]), None)
            if existing is None:
                existing = deepcopy(source)
                existing["measurement_origin"] = "shared/state.json"
                self.state["records"].append(existing)
            elif (existing["coefficients"] != source["coefficients"] or
                  existing["measurements"]["validation"] != source["measurements"]["validation"]):
                raise ValueError("Method shared prefix differs from the common measured block")
            self.completed(existing)
        self.state["shared_initial_hypervolume"] = self.hypervolume(self.state["records"][:self.protocol.shared_count])
        self.state["status"] = "search"
        self.save()

        if self.method == "bo":
            self.run_bo()
        elif self.method == "map":
            self.run_map()
        else:
            self.run_bayesian_map()
        if len(self.state["records"]) != self.merge_budget:
            raise RuntimeError("Search did not consume the exact logical merge budget")
        if self.method == "bo":
            ids = self.validation_pareto(self.state["records"])
            if self.state["frozen_final_ids"] is None:
                # Include the shared initial block and every BO proposal.
                # There is no 25-point cap and no dominated-point padding.
                self.state.update(frozen_final_ids=ids, validation_pareto_ids=ids,
                                  selection_split="validation", selection_frozen_at=now(),
                                  test_selection_rule="all validation-Pareto configurations from shared initialization + BO search")
                self.save()
            elif self.state["frozen_final_ids"] != ids or self.state["validation_pareto_ids"] != ids:
                raise ValueError("Saved BO test candidates differ from the validation Pareto set")
            if self.options["heldout"]:
                self.state["status"] = "test"
                self.test_reference()
                for item in self.final_records():
                    print(f"[test] BO validation-Pareto candidate {item['id']}", flush=True)
                    for task in self.tasks:
                        measure_task(self.path / "state.json", self.state, self.backend, item, task, "test", self.method)
                    self.export()
        else:
            # Test observations already exist from the final-candidate pass.
            # Select the reported subset using validation scores alone.
            ids = self.validation_pareto(self.final_records())
            if self.state["validation_pareto_ids"] is not None and self.state["validation_pareto_ids"] != ids:
                raise ValueError("Saved MAP validation Pareto selection changed")
            self.state["validation_pareto_ids"] = ids
            self.state["validation_pareto_frozen_at"] = self.state.get("validation_pareto_frozen_at", now())
            self.save()
        self.export()

    def new_record(self, identifier, point, phase, tasks, metadata=None):
        existing = next((r for r in self.state["records"] if r["id"] == identifier), None)
        if existing:
            return existing
        point = coefficients(point, len(self.tasks))
        if coefficient_key(point) in self.excluded():
            raise ValueError("Duplicate merge proposal cannot consume the merge budget")
        item = record(identifier, point, phase, tasks, metadata)
        self.state["records"].append(item)
        self.save()  # Includes a pending proposal, making resume exact.
        return item

    def excluded(self):
        return {r["coefficient_key"] for r in self.state["records"]}

    def measure(self, item):
        print(f"[validation] {self.method} {item['id']} ({len(self.state['progress'])}/{self.merge_budget} complete)", flush=True)
        for task in item["requested_tasks"]:
            measure_task(self.path / "state.json", self.state, self.backend, item, task, "validation", self.method)
        self.completed(item)
        self.export()

    def completed(self, item):
        if item.get("search_complete"):
            return
        if any(t not in item["measurements"].get("validation", {}) for t in item["requested_tasks"]):
            raise RuntimeError("Cannot count an incomplete proposal against the search budget")
        item["search_complete"] = True
        measured = [r for r in self.state["records"] if r.get("search_complete")]
        self.state["progress"].append({
            "logical_search_merges": len(measured), "candidate_id": item["id"], "phase": item["phase"],
            "validation_task_evaluations": sum(len(r["measurements"]["validation"]) for r in measured),
            "complete_objective_vectors": sum(vector(r, self.tasks) is not None for r in measured),
            "hypervolume": self.hypervolume(measured),
        })
        self.save()

    def hypervolume(self, records, split="validation"):
        from clip_map_surrogate import hypervolume
        reference = self.state["references"].get(split)
        if reference is None:
            return None
        values = [v for r in records if (v := vector(r, self.tasks, split)) is not None]
        return hypervolume(values, vector(reference, self.tasks, split))

    def run_bo(self):
        for step in range(self.protocol.iterations):
            identifier = f"bo-{step:04d}"
            item = next((r for r in self.state["records"] if r["id"] == identifier), None)
            if item is None:
                rows = self.state["records"]
                point, metadata = algorithms.propose_bo(
                    [r["coefficients"] for r in rows], [vector(r, self.tasks) for r in rows],
                    vector(self.state["references"]["validation"], self.tasks),
                    step_seed(self.protocol.seed, "bo", step), self.excluded(),
                    batch_limit=self.options["batch_limit"], partition_workers=self.options["partition_workers"])
                item = self.new_record(identifier, point, "bo", self.tasks, metadata)
            self.measure(item)

    def fitting_rows(self, task):
        return [r for r in self.state["records"] if r["phase"] != "final"
                and task in r["measurements"].get("validation", {})]

    def fit_all(self):
        return [algorithms.fit_map([r["coefficients"] for r in self.fitting_rows(t)],
                                   [r["measurements"]["validation"][t]["accuracy"] for r in self.fitting_rows(t)])
                for t in self.tasks]

    def run_map(self):
        for i in range(self.protocol.shared_count, self.protocol.plain_fit_count):
            self.measure(self.new_record(f"fit-{i:04d}", self.design[i], "plain_fitting", self.tasks))
        self.final_map()

    def run_bayesian_map(self):
        for i in range(self.protocol.shared_count, self.warmup_count):
            self.measure(self.new_record(f"fit-{i:04d}", self.design[i], "quadratic_warmup", self.tasks))
        budget = self.protocol.bayesian_budget(self.warmup_count)
        print(f"[Bayesian MAP] {budget['fitting_points']} fitting + "
              f"{budget['full_rounds']} full rounds x {len(self.tasks)} tasks + "
              f"{self.protocol.final_points} final = {budget['total_merges']} merges "
              f"({budget['rounding_extra_merges']} rounding overhead)", flush=True)
        for round_index in range(budget["full_rounds"]):
            print(f"[Bayesian MAP] round {round_index + 1}/{budget['full_rounds']}", flush=True)
            for objective_index, task in enumerate(self.tasks):
                step = round_index * len(self.tasks) + objective_index
                identifier = f"adaptive-{step:04d}"
                item = next((r for r in self.state["records"] if r["id"] == identifier), None)
                if item is None:
                    rows = self.fitting_rows(task)
                    point, metadata = algorithms.propose_map_bayesian(
                        [r["coefficients"] for r in rows], [r["measurements"]["validation"][task]["accuracy"] for r in rows],
                        step_seed(self.protocol.seed, "map_bayesian", step), self.excluded())
                    item = self.new_record(identifier, point, "adaptive", [task], metadata)
                self.measure(item)
        self.final_map()

    def final_map(self):
        if "final_proposals" not in self.state:
            # Fit after the last measured update, as in paper Algorithm 3.
            fits = self.fit_all()
            proposals = algorithms.select_map_final(
                fits, self.protocol.final_points, step_seed(self.protocol.seed, "map_final", 0), self.excluded(),
                population_size=self.options["population_size"], generations=self.options["generations"])
            self.state.update(final_fits=fits, final_proposals=proposals)
            self.save()
        if self.state["frozen_final_ids"] is None:
            # Freeze all proposals before any final validation OR test scoring.
            for i, proposal in enumerate(self.state["final_proposals"]):
                self.new_record(f"final-{i:04d}", proposal["coefficients"], "final", self.tasks, proposal)
            self.state.update(frozen_final_ids=[f"final-{i:04d}" for i in range(len(self.state["final_proposals"]))],
                              selection_split="validation", selection_frozen_at=now(),
                              test_selection_rule="final surrogate-selected candidates; reported test HV uses their validation-Pareto subset")
            if len(self.state["frozen_final_ids"]) != self.protocol.final_points:
                raise RuntimeError("MAP final candidate set has the wrong size")
            self.save()
        if self.state["frozen_final_ids"] != [f"final-{i:04d}" for i in range(len(self.state["final_proposals"]))]:
            raise ValueError("MAP final candidates differ from their frozen surrogate selection")
        if self.options["heldout"]:
            self.test_reference()
        self.state["status"] = "final_candidates"
        # Like the LLM runner: each frozen model is merged once, then both splits
        # are evaluated before switching to the next coefficient vector.
        for i, proposal in enumerate(self.state["final_proposals"]):
            item = next(r for r in self.state["records"] if r["id"] == f"final-{i:04d}")
            print(f"[final {i + 1}/{self.protocol.final_points}] {self.method} {item['id']}", flush=True)
            for task in self.tasks:
                measure_task(self.path / "state.json", self.state, self.backend, item, task, "validation", self.method)
                if self.options["heldout"]:
                    measure_task(self.path / "state.json", self.state, self.backend, item, task, "test", self.method)
            self.completed(item)
            self.export()

    def test_reference(self):
        if "test" not in self.state["references"]:
            shared = ensure_shared(self.directory, self.protocol, self.backend, self.sources, self.method, test_reference=True)
            self.state["references"]["test"] = deepcopy(shared["references"]["test"])
            self.save()

    def validation_pareto(self, rows):
        from clip_map_surrogate import pareto_indices
        values = [vector(r, self.tasks) for r in rows]
        if any(v is None for v in values):
            raise ValueError("Validation Pareto selection requires complete measured objective vectors")
        return [rows[i]["id"] for i in pareto_indices(values)]

    def final_records(self):
        by_id = {r["id"]: r for r in self.state["records"]}
        return [by_id[i] for i in self.state["frozen_final_ids"] or []]

    def test_hv_records(self):
        by_id = {r["id"]: r for r in self.state["records"]}
        return [by_id[i] for i in self.state["validation_pareto_ids"] or []]

    def export(self):
        export_experiment(self)

    def save(self):
        write_json(self.path / "state.json", self.state)


def export_experiment(experiment):
    e, state = experiment, experiment.state
    records, tasks = state["records"], e.tasks
    final = e.final_records()
    selected = e.test_hv_records()
    test_ready = (state["validation_pareto_ids"] is not None and "test" in state["references"]
                  and all(vector(r, tasks, "test") is not None for r in selected))
    complete = [r for r in records if r.get("search_complete")]
    summary = {
        "version": VERSION, "configuration_id": state.get("configuration_id"), "method": e.method, "tasks": tasks, "model": e.protocol.model,
        "seed": e.protocol.seed, "status": state["status"],
        "reference_merge_budget": e.protocol.total_merges,
        "planned_search_merges": e.merge_budget, "logical_search_merges": len(complete),
        "rounding_extra_merges": e.merge_budget - e.protocol.total_merges,
        "shared_initial_points": e.protocol.shared_count, "shared_identity": state.get("shared_identity"),
        "bayesian_map_fitting_points": e.warmup_count if e.method == "map_bayesian" else None,
        "bayesian_map_full_rounds": e.protocol.bayesian_budget(e.warmup_count)["full_rounds"] if e.method == "map_bayesian" else None,
        "logical_validation_task_evaluations": sum(len(r.get("measurements", {}).get("validation", {})) for r in records),
        "complete_validation_vectors": sum(vector(r, tasks) is not None for r in records),
        "complete_test_vectors": sum(vector(r, tasks, "test") is not None for r in final),
        "planned_test_candidate_vectors": len(state["frozen_final_ids"]) if state["frozen_final_ids"] is not None else None,
        "test_hv_candidate_vectors": len(selected) if state["validation_pareto_ids"] is not None else None,
        "test_hv_complete": test_ready,
        "physical_local_task_attempts": len(state["attempts"]),
        "physical_local_completed_task_calls": sum(a["status"] == "complete" for a in state["attempts"]),
        "physical_local_encoder_merges": sum(a.get("encoder_merges_performed", 0) for a in state["attempts"]),
        "shared_scores_imported": sum(len(r.get("measurements", {}).get("validation", {})) for r in records
                                      if r["phase"] == "shared_initial"),
        "budget_note": "BO uses initial+60; MAP final candidates are included in the reference merge budget and scored on both splits in one model pass. Bayesian MAP rounds up to full rounds and reports the extra merges. Shared cache reuse, BO's Pareto-test reconstructions, references and retries are separate physical costs.",
        "curve_note": "Partial Bayesian MAP vectors consume merges but cannot contribute to measured hypervolume; no missing objective is predicted or imputed.",
    }
    shared_path = e.directory / "shared" / "state.json"
    if shared_path.exists():
        shared = read_json(shared_path)
        attempts = [a for a in shared["attempts"] if a["owner"] == e.method]
        summary["physical_shared_task_attempts_by_this_method"] = len(attempts)
        summary["physical_shared_encoder_merges_by_this_method"] = sum(a.get("encoder_merges_performed", 0) for a in attempts)
    metrics = {
        "shared_initial_hypervolume": state.get("shared_initial_hypervolume"),
        "validation_all_measured_hypervolume": e.hypervolume(records),
        "validation_final_hypervolume": e.hypervolume(final),
        "test_final_hypervolume": e.hypervolume(selected, "test") if test_ready else None,
        "test_all_final_candidates_hypervolume_diagnostic": (e.hypervolume(final, "test")
            if final and "test" in state["references"] and all(vector(r, tasks, "test") is not None for r in final) else None),
        "validation_reference": vector(state["references"]["validation"], tasks) if "validation" in state["references"] else None,
        "test_reference": vector(state["references"]["test"], tasks, "test") if "test" in state["references"] else None,
        "selection_split": state.get("selection_split"),
        "frozen_final_ids": state["frozen_final_ids"],
        "validation_pareto_ids": state["validation_pareto_ids"],
        "test_hypervolume_selection": "validation Pareto only; no selection using test scores",
        "accuracy_unit": "fraction", "objective_order": tasks, "model": e.protocol.model,
    }
    write_json(e.path / "summary.json", summary)
    write_json(e.path / "metrics.json", metrics)
    write_json(e.path / "final_candidates.json", final)
    write_json(e.path / "validation_pareto_candidates.json", selected)
    write_csv(e.path / "hv_progress.csv", state["progress"],
              ["logical_search_merges", "candidate_id", "phase", "validation_task_evaluations",
               "complete_objective_vectors", "hypervolume"])
    measurements = []
    for item in records:
        for split, measured in item["measurements"].items():
            for task, score in measured.items():
                measurements.append({"candidate_id": item["id"], "phase": item["phase"],
                                     "coefficients": item["coefficients"], "split": split,
                                     "task": task, **score})
    write_csv(e.path / "measurements.csv", measurements,
              ["candidate_id", "phase", "coefficients", "split", "task", "accuracy", "correct", "total", "split_id"])


def import_map(map_root: Path):
    root = map_root.resolve(strict=True)
    for name in ("MAP.py", "utils.py", "clip_map_backend.py"):
        if not (root / name).is_file():
            raise FileNotFoundError(f"Missing MAP source: {root / name}")
    for name in ("MAP", "utils", "clip_map_backend", "clip_task_vector_backend"):
        module = sys.modules.get(name)
        if module is not None and Path(module.__file__).resolve().parent != root:
            raise RuntimeError(f"A different {name} module is already imported: {module.__file__}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return importlib.import_module("MAP")


def check_backend(backend):
    torch = backend.torch
    checks = []
    # Use a genuine multi-expert task-vector merge, including sums greater than
    # one for N=6/8. This must not accidentally take the old simplex path.
    point = [0.25] * len(backend.tasks)
    backend._set_weights(point)
    for task in backend.tasks:
        head = backend.heads[task].to(backend.device)
        try:
            model = backend.ImageClassifier(backend.encoder, head).eval()
            for split in ("validation", "test"):
                loader = backend.loaders[task, split]
                iterator = iter(loader)
                try:
                    batch = backend.maybe_dictionarize(next(iterator))
                    images, labels = batch["images"].to(backend.device), batch["labels"].to(backend.device)
                finally:
                    del iterator  # Stop prefetch workers; this is only a readiness check.
                with torch.inference_mode():
                    first = model(images)
                    second = model(images)
                if not torch.isfinite(first).all().item():
                    raise ValueError(f"Nonfinite logits for {task}/{split}")
                if not torch.equal(first, second):
                    raise ValueError(f"Repeated forward pass differs for {task}/{split}")
                if first.shape != (len(labels), head.weight.shape[0]):
                    raise ValueError(f"Unexpected logits shape for {task}/{split}: {first.shape}")
                if labels.min().item() < 0 or labels.max().item() >= first.shape[1]:
                    raise ValueError(f"Labels out of range for {task}/{split}")
                checks.append({"task": task, "split": split, "examples": len(backend.datasets[task, split]),
                               "batch_examples_checked": len(labels), "logits_finite": True,
                               "repeat_forward_exact": True,
                               "split_id": backend.split_identity(task, split)["split_id"]})
                print(f"[preflight] {task}/{split}: {len(backend.datasets[task, split])} examples, "
                      f"{len(labels)} images decoded/scored, exact repeat passed", flush=True)
                del images, labels, first, second, batch
        finally:
            head.cpu()
    return {"kind": "readiness_check_not_benchmark_results", "passed": True, "model": backend.args.model,
            "device": str(backend.device), "gpu": backend.provenance["execution"]["gpu"],
            "checkpoints": len(backend.tasks) + 1, "heads": len(backend.tasks),
            "all_input_hashes_recorded": True, "heldout_valid": backend.heldout_valid,
            "smoke_coefficients": point, "checks": checks,
            "data_root": str(backend.data_root),
            "checkpoint_root": str(backend.args.checkpoints_dir),
            "scope": "All checkpoint/head contents and dataset fingerprints checked; one real batch per split scored twice. No search, scores saved, or benchmark directories created."}


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--task-setup", type=int, choices=(2, 4, 6, 8), required=True)
    p.add_argument("--model", choices=MODELS, default="ViT-B-32")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--iterations", type=int, default=60, help="BO updates after shared initialization; defines MAP's reference budget; Bayesian MAP rounds up to full task rounds")
    p.add_argument("--n-init", type=int, help="Shared initial block size; default 2*(task count+1)")
    p.add_argument("--final-points", type=int, default=25, help="MAP final-candidate allocation inside its merge budget; never caps BO's validation Pareto test set")
    p.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS)
    p.add_argument("--map-root", type=Path, default=Path(os.environ.get("MAP_ROOT", DEFAULT_MAP_ROOT)))
    p.add_argument("--task-vectors-root", type=Path, default=Path(os.environ.get("TASK_VECTORS_ROOT", REPO / "external/task_vectors")))
    p.add_argument("--checkpoints-root", type=Path, default=Path(os.environ.get("CLIP_CHECKPOINTS_ROOT", DEFAULT_CHECKPOINTS_ROOT)))
    p.add_argument("--checkpoints-dir", type=Path, default=os.environ.get("CLIP_CHECKPOINTS_DIR"),
                   help="Override the full checkpoint directory; otherwise checkpoints-root/model")
    p.add_argument("--pretrained-checkpoint", type=Path)
    p.add_argument("--heads-dir", type=Path)
    p.add_argument("--data-location", type=Path, default=Path(os.environ.get("CLIP_DATA_LOCATION", "/mnt/data/users/utkarsh.agarwal/clip_data")))
    p.add_argument("--provenance-manifest", type=Path)
    p.add_argument("--dataset-layout", choices=("auto", "standard", "prepared"), default="auto")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--evaluation-seed", type=int, default=0, help="Fixed across search seeds and methods")
    p.add_argument("--threads", type=int, default=1, help="CPU math threads; pinned for reproducibility")
    p.add_argument("--population-size", type=int, default=100)
    p.add_argument("--generations", type=int, default=150)
    p.add_argument("--acq-batch-limit", type=int, default=1)
    p.add_argument("--acq-partition-workers", type=int, default=1)
    p.add_argument("--heldout", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--preflight", action="store_true", help="Load/hash all inputs and score one batch per split twice; no search or result writes")
    return p


class Tee:
    def __init__(self, first, second):
        self.first, self.second = first, second

    def write(self, value):
        self.first.write(value)
        self.second.write(value)
        self.flush()
        return len(value)

    def flush(self):
        self.first.flush()
        self.second.flush()


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        protocol = Protocol(args.task_setup, args.seed, args.iterations, args.final_points, args.n_init, args.model)
    except ValueError as error:
        p.error(str(error))
    if (args.batch_size < 1 or args.num_workers < 0 or args.threads < 1 or args.generations < 1
            or args.population_size < max(4, args.final_points) or args.acq_batch_limit < 1
            or args.acq_partition_workers < 1 or not 0 <= args.evaluation_seed < 2**32):
        p.error("Invalid resource, population, or evaluation-seed option")
    args.checkpoints_dir = args.checkpoints_dir or args.checkpoints_root / args.model
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().resolve())
    directory = args.results_root / args.model / f"{args.task_setup}tasks" / f"seed_{args.seed}"
    description = {**protocol.describe(), "method": args.method, "output": str(directory / args.method),
                   "total_search_merges": (protocol.bayesian_budget()["total_merges"]
                                           if args.method == "map_bayesian" else protocol.total_merges),
                   "shared_output": str(directory / "shared"), "evaluation_seed": args.evaluation_seed,
                   "heldout": args.heldout, "checkpoints_dir": str(args.checkpoints_dir),
                   "data_location": str(args.data_location), "batch_size": args.batch_size,
                   "num_workers": args.num_workers, "device": args.device}
    print(json.dumps(description, indent=2), flush=True)
    if args.dry_run:
        return 0

    # Set before importing torch / initializing a CUDA context.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(args.threads)
    import torch
    torch.set_num_threads(args.threads)
    import_map(args.map_root)
    from clip_task_vector_backend import TaskVectorBackend
    design, warmup = fitting_design(protocol)
    actual_merges = protocol.bayesian_budget(warmup)["total_merges"] if args.method == "map_bayesian" else protocol.total_merges
    print(f"[design] shared={protocol.shared_count}; MAP quadratic warmup={warmup}; "
          f"reference budget={protocol.total_merges}; {args.method} merges={actual_merges}", flush=True)
    sources = source_identity(args.map_root)
    backend_args = copy(args)
    backend_args.seed = args.evaluation_seed
    if args.preflight:
        backend = TaskVectorBackend(backend_args, protocol.tasks)
        try:
            print(json.dumps(check_backend(backend), indent=2), flush=True)
        finally:
            backend.close()
        return 0
    backend = None
    logs = directory / args.method / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    with (logs / f"{stamp}_{os.getpid()}.log").open("a", buffering=1) as log:
        stdout, stderr = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = Tee(stdout, log), Tee(stderr, log)
        try:
            backend = TaskVectorBackend(backend_args, protocol.tasks)
            backend.provenance["execution"]["cpu_threads"] = args.threads
            backend.provenance["execution"]["python"] = platform.python_version()
            backend.provenance["execution"]["cublas_workspace_config"] = os.environ["CUBLAS_WORKSPACE_CONFIG"]
            experiment = Experiment(
                protocol, args.method, directory, backend, sources, resume=args.resume,
                population_size=args.population_size, generations=args.generations,
                batch_limit=args.acq_batch_limit, partition_workers=args.acq_partition_workers, heldout=args.heldout)
            experiment.run()
        except BaseException:
            import traceback
            traceback.print_exc()
            raise
        finally:
            if backend is not None:
                backend.close()
            sys.stdout, sys.stderr = stdout, stderr
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
