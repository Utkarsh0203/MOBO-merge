"""Plain MAP quadratic surrogates with a convex-simplex search domain.

This module performs no model or dataset evaluation.  It reuses MAP's quadratic
model, sigmoid activation and NSGA-III reference directions, and DEAP's original
evolutionary algorithm.  MAP.py's unconstrained bounds and its conflation of
decision and objective dimensions are deliberately replaced here: there are N
accuracy objectives but only N-1 independent linear weight coordinates.

All proposals are snapped to a 1e-12 simplex grid *before* prediction, storage or
evaluation. Equal coefficient keys therefore mean identical proposed vectors.
Predictions remain explicitly named predictions; the measured metric helpers
accept complete accuracy vectors supplied by the runner, never surrogate state.
"""

from __future__ import annotations

import hashlib
import json
import random
import warnings
from typing import Iterable, Sequence

import numpy as np
from deap import algorithms, base, creator, tools
from scipy.optimize import OptimizeWarning, curve_fit

from MAP import create_reference_points, quadratic_model, sigmoid


# DEAP 1.4.4 delegates to moocore; older releases bundle this private module.
# deap.tools.hypervolume is not a scalar-volume replacement: it returns the
# index of the individual with the smallest hypervolume contribution.
try:
    from deap.tools._hypervolume import hv as _legacy_hv
except ModuleNotFoundError as error:
    if error.name not in {"deap.tools._hypervolume", "deap.tools._hypervolume.hv"}:
        raise
    from moocore import hypervolume as _moocore_hypervolume

    HYPERVOLUME_BACKEND = "moocore.hypervolume"

    def _minimization_hypervolume(points, reference):
        return float(_moocore_hypervolume(points, ref=reference, maximise=False))
else:
    HYPERVOLUME_BACKEND = "deap.tools._hypervolume.hv.hypervolume"

    def _minimization_hypervolume(points, reference):
        return float(_legacy_hv.hypervolume(points, reference))


SIMPLEX_GRID = 10**12
ALGORITHM_VERSION = "plain-map-simplex-v1"


def _simplex_units(weights: Sequence[float]) -> np.ndarray:
    array = np.asarray(weights, dtype=float)
    if array.ndim != 1 or len(array) < 2 or not np.isfinite(array).all():
        raise ValueError("Weights must be a finite one-dimensional vector of length >= 2")
    if np.any(array < -1e-12) or not np.isclose(array.sum(), 1.0, atol=1e-10, rtol=0):
        raise ValueError("Weights must be nonnegative and sum to one")
    array = np.maximum(array, 0.0)
    scaled = array / array.sum() * SIMPLEX_GRID
    units = np.floor(scaled).astype(np.int64)
    missing = SIMPLEX_GRID - int(units.sum())
    # Stable sorting makes equal fractional remainders favor earlier objectives.
    if missing:
        order = np.argsort(-(scaled - units), kind="stable")
        units[order[:missing]] += 1
    if np.any(units < 0) or int(units.sum()) != SIMPLEX_GRID:
        raise ValueError("Could not canonicalize simplex coefficients")
    return units


def canonical_weights(weights: Sequence[float]) -> list[float]:
    """Return the actual coefficients used for both cache identity and merging."""
    return (_simplex_units(weights) / SIMPLEX_GRID).tolist()


def coefficient_key(weights: Sequence[float]) -> str:
    """Stable SHA-256 of integer simplex coordinates, independent of float repr."""
    payload = json.dumps(_simplex_units(weights).tolist(), separators=(",", ":"))
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def sample_initial(n_tasks: int, count: int, seed: int) -> list[list[float]]:
    """Exactly count unique uniform-simplex Dirichlet(1,...,1) proposals."""
    if n_tasks < 2 or count < 1:
        raise ValueError("At least two tasks and one initialization point are required")
    generator = np.random.default_rng(seed)
    result: list[list[float]] = []
    seen: set[str] = set()
    while len(result) < count:
        weights = canonical_weights(generator.dirichlet(np.ones(n_tasks)))
        key = coefficient_key(weights)
        if key not in seen:
            seen.add(key)
            result.append(weights)
    return result


def _coordinates_to_weights(coordinates: Sequence[float]) -> list[float]:
    coordinates = np.asarray(coordinates, dtype=float)
    if coordinates.ndim != 1 or not np.isfinite(coordinates).all():
        raise ValueError("Invalid independent coordinates")
    if np.any(coordinates < -1e-12) or coordinates.sum() > 1.0 + 1e-10:
        raise ValueError("Independent coordinates are outside the simplex")
    return canonical_weights(np.append(coordinates, max(0.0, 1.0 - coordinates.sum())))


def _repair_coordinates(individual: list[float]) -> None:
    """Project bounded independent coordinates onto x >= 0, sum(x) <= 1."""
    x = np.maximum(np.asarray(individual, dtype=float), 0.0)
    if not np.isfinite(x).all():
        raise ValueError("Evolution produced non-finite coefficients")
    if x.sum() > 1.0:
        ordered = np.sort(x)[::-1]
        cumulative = np.cumsum(ordered) - 1.0
        positive = ordered - cumulative / np.arange(1, len(x) + 1) > 0
        rho = np.flatnonzero(positive)[-1]
        threshold = cumulative[rho] / (rho + 1)
        x = np.maximum(x - threshold, 0.0)
    individual[:] = _coordinates_to_weights(x)[:-1]


def _quadratic_design(coordinates: np.ndarray) -> np.ndarray:
    """Match MAP.quadratic_model's squared, cross, linear, constant ordering."""
    dimension = coordinates.shape[1]
    columns = [coordinates[:, index] ** 2 for index in range(dimension)]
    columns.extend(
        coordinates[:, first] * coordinates[:, second]
        for first in range(dimension)
        for second in range(first + 1, dimension)
    )
    columns.extend(coordinates[:, index] for index in range(dimension))
    columns.append(np.ones(len(coordinates)))
    return np.column_stack(columns)


def fit_surrogates(
    weights: Sequence[Sequence[float]],
    accuracies: Sequence[Sequence[float]],
    task_order: Sequence[str],
) -> dict:
    """Fit all MAP sigmoid-quadratic objectives, or fail before optimization.

    This is the repository's sigmoid nonlinear least-squares model and fitting
    objective, with a deterministic logit-linear starting estimate and explicit
    convergence/rank checks. A second fit from the original all-ones starting
    estimate provides a fallback. No regularization, acquisition function or
    Bayesian update is introduced. Fits target measured fractions directly;
    only the starting estimate clips 0/1 scores before taking their logits.
    """
    task_order = list(task_order)
    if len(task_order) < 2 or len(set(task_order)) != len(task_order):
        raise ValueError("Task order must contain at least two distinct objectives")
    full_weights = np.asarray([canonical_weights(row) for row in weights], dtype=float)
    y = np.asarray(accuracies, dtype=float)
    n_tasks = len(task_order)
    if full_weights.ndim != 2 or full_weights.shape[1] != n_tasks:
        raise ValueError("Weight dimensions must match task order")
    if y.shape != (len(full_weights), n_tasks):
        raise ValueError("Every initialization point must have every measured objective")
    if not np.isfinite(y).all() or np.any(y < 0) or np.any(y > 1):
        raise ValueError("Fitting requires complete measured accuracy fractions in [0,1]")
    x = full_weights[:, :-1]
    design = _quadratic_design(x)
    parameter_count = design.shape[1]
    rank = int(np.linalg.matrix_rank(design))
    if len(x) < parameter_count or rank != parameter_count:
        raise ValueError(
            f"Quadratic fit needs {parameter_count} independent points; "
            f"received {len(x)} rows with design rank {rank}"
        )

    def model(independent, *parameters):
        return quadratic_model(independent, parameters, activation=sigmoid)

    fitted = []
    diagnostics = []
    for column, task in enumerate(task_order):
        observed = y[:, column]
        clipped = np.clip(observed, 1e-8, 1.0 - 1e-8)
        logit_initial, *_ = np.linalg.lstsq(design, np.log(clipped / (1 - clipped)), rcond=None)
        attempts = []
        successful = []
        for name, initial in (
            ("logit_linear_initialization", logit_initial),
            ("repository_ones_initialization", np.ones(parameter_count)),
        ):
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", OptimizeWarning)
                    parameters, covariance = curve_fit(
                        model, x.T, observed, p0=initial, maxfev=100000
                    )
                predicted = model(x.T, *parameters)
                if not np.isfinite(parameters).all() or not np.isfinite(predicted).all():
                    raise ValueError("Fit returned non-finite parameters or predictions")
                rmse = float(np.sqrt(np.mean((predicted - observed) ** 2)))
                attempt = {
                    "initialization": name,
                    "status": "complete",
                    "training_rmse": rmse,
                    "covariance_finite": bool(np.isfinite(covariance).all()),
                    "warnings": [str(item.message) for item in caught],
                }
                successful.append((rmse, len(attempts), parameters))
            except (ValueError, RuntimeError, FloatingPointError) as error:
                attempt = {"initialization": name, "status": "failed", "error": str(error)}
            attempts.append(attempt)
        if not successful:
            raise RuntimeError(f"MAP quadratic fit failed for objective {task}: {attempts}")
        rmse, winning_index, parameters = min(successful, key=lambda result: result[:2])
        fitted.append(parameters.tolist())
        diagnostics.append({
            "task": task,
            "training_rmse": rmse,
            "selected_initialization": attempts[winning_index]["initialization"],
            "attempts": attempts,
        })
    return {
        "algorithm": "Plain MAP",
        "algorithm_version": ALGORITHM_VERSION,
        "model": "MAP.quadratic_model with MAP.sigmoid",
        "coordinate_system": "first N-1 convex weights; last = 1 - sum(first N-1)",
        "simplex_grid": SIMPLEX_GRID,
        "task_order": task_order,
        "independent_dimension": n_tasks - 1,
        "parameter_count_per_objective": parameter_count,
        "initialization_vectors": len(full_weights),
        "design_rank": rank,
        "design_condition_number": float(np.linalg.cond(design)),
        "parameters": fitted,
        "fit_diagnostics": diagnostics,
    }


def _predict(model: dict, weights: Sequence[float]) -> tuple[float, ...]:
    x = np.asarray(canonical_weights(weights)[:-1], dtype=float)
    return tuple(float(quadratic_model(x, p, activation=sigmoid)) for p in model["parameters"])


def _fitness_types(n_objectives: int):
    fitness_name = f"ClipMapSimplexFitness{n_objectives}"
    individual_name = f"ClipMapSimplexIndividual{n_objectives}"
    if not hasattr(creator, fitness_name):
        creator.create(fitness_name, base.Fitness, weights=(1.0,) * n_objectives)
    if not hasattr(creator, individual_name):
        creator.create(individual_name, list, fitness=getattr(creator, fitness_name))
    return getattr(creator, individual_name)


def _diverse_subset(indices: Sequence[int], predictions: np.ndarray, count: int) -> list[int]:
    """Deterministic objective-extreme seeds, then maximin predicted diversity."""
    remaining = list(indices)
    if len(remaining) <= count:
        return remaining
    values = predictions[remaining]
    low, high = values.min(axis=0), values.max(axis=0)
    normalized = (predictions - low) / np.where(high > low, high - low, 1.0)
    chosen = []
    for objective in range(predictions.shape[1]):
        if len(chosen) == count:
            break
        candidate = max(remaining, key=lambda index: (predictions[index, objective], -index))
        if candidate not in chosen:
            chosen.append(candidate)
    remaining = [index for index in remaining if index not in chosen]
    while len(chosen) < count:
        distances = np.min(
            np.sum((normalized[remaining, None, :] - normalized[chosen][None, :, :]) ** 2, axis=2),
            axis=1,
        )
        best = int(np.argmax(distances))
        chosen.append(remaining.pop(best))
    return chosen


def select_final(
    model: dict,
    count: int,
    seed: int,
    excluded_weights: Iterable[Sequence[float]],
    population_size: int = 100,
    generations: int = 150,
) -> dict:
    """Optimize only surrogates and freeze exactly count unique new proposals.

    The pool comprises the evolved Pareto archive and last population. If this
    pool has fewer than count distinct new configurations, uniform-simplex
    surrogate-only samples replenish it. Candidates are selected in ascending
    non-domination rank. A partially needed rank is thinned using predicted
    objective extremes followed by maximin normalized predicted-score distance.
    Thus rank-zero candidates are used first, with explicitly labeled lower-rank
    fallback when the optimized front has fewer than count new points.
    """
    n_tasks = len(model["task_order"])
    if len(model["parameters"]) != n_tasks or model["independent_dimension"] != n_tasks - 1:
        raise ValueError("Surrogate dimensions must match every task objective")
    if count < 1 or population_size < max(count, 4) or generations < 1:
        raise ValueError("Invalid final count, population size, or generation count")
    excluded = {coefficient_key(weights) for weights in excluded_weights}
    individual_type = _fitness_types(n_tasks)
    generator = np.random.default_rng(seed)
    toolbox = base.Toolbox()
    prediction_calls = 0

    def individual():
        return individual_type(canonical_weights(generator.dirichlet(np.ones(n_tasks)))[:-1])

    def evaluate(candidate):
        nonlocal prediction_calls
        weights = _coordinates_to_weights(candidate)
        prediction_calls += 1
        return _predict(model, weights)

    def mate(first, second):
        tools.cxSimulatedBinaryBounded(first, second, eta=20.0, low=0.0, up=1.0)
        _repair_coordinates(first)
        _repair_coordinates(second)
        return first, second

    def mutate(candidate):
        tools.mutPolynomialBounded(
            candidate, eta=20.0, low=0.0, up=1.0, indpb=1.0 / (n_tasks - 1)
        )
        _repair_coordinates(candidate)
        return (candidate,)

    toolbox.register("individual", individual)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", evaluate)
    toolbox.register("mate", mate)
    toolbox.register("mutate", mutate)
    references = create_reference_points(n_tasks, [2, 1], [1, 0.5])
    toolbox.register("select", tools.selNSGA3, ref_points=references)
    # DEAP uses Python random and NumPy's legacy global RNG. Keep their state
    # isolated from the evaluator while making re-created selections repeatable.
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        random.seed(seed)
        np.random.seed(seed)
        population = toolbox.population(n=population_size)
        archive = tools.ParetoFront()
        population, _ = algorithms.eaMuPlusLambda(
            population, toolbox, mu=population_size, lambda_=population_size,
            cxpb=0.7, mutpb=0.3, ngen=generations, halloffame=archive, verbose=False,
        )
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)

    pool = {}
    duplicate_pool_proposals = 0
    excluded_pool_proposals = 0
    for source, members in (("optimized_pareto_archive", archive), ("last_population", population)):
        for member in members:
            weights = _coordinates_to_weights(member)
            key = coefficient_key(weights)
            if key in excluded:
                excluded_pool_proposals += 1
            elif key in pool:
                duplicate_pool_proposals += 1
            else:
                pool[key] = {
                    "weights": weights,
                    "surrogate_predictions": list(member.fitness.values),
                    "source": source,
                }
    supplemental = 0
    while len(pool) < count:
        weights = canonical_weights(generator.dirichlet(np.ones(n_tasks)))
        key = coefficient_key(weights)
        if key in excluded or key in pool:
            continue
        pool[key] = {
            "weights": weights,
            "surrogate_predictions": list(_predict(model, weights)),
            "source": "supplemental_simplex_surrogate_only",
        }
        supplemental += 1
        prediction_calls += 1
    # Sort by coefficient key so tie handling does not depend on archive order.
    proposals = [pool[key] for key in sorted(pool)]
    members = []
    for index, proposal in enumerate(proposals):
        member = individual_type([index])
        member.fitness.values = proposal["surrogate_predictions"]
        members.append(member)
    fronts = tools.sortNondominated(members, k=count, first_front_only=False)
    predictions = np.asarray([proposal["surrogate_predictions"] for proposal in proposals])
    selected = []
    first_front_size = len(fronts[0])
    for rank, front in enumerate(fronts):
        indices = sorted(int(member[0]) for member in front)
        for index in _diverse_subset(indices, predictions, count - len(selected)):
            proposal = proposals[index]
            selected.append({
                "weights": proposal["weights"],
                "surrogate_predictions": proposal["surrogate_predictions"],
                "selection_rank": rank,
                "selection_source": proposal["source"],
            })
        if len(selected) == count:
            break
    if len(selected) != count or len({coefficient_key(p["weights"]) for p in selected}) != count:
        raise RuntimeError("Surrogate optimization did not produce the exact unique final budget")
    return {
        "algorithm": "Plain MAP",
        "algorithm_version": ALGORITHM_VERSION,
        "seed": seed,
        "selection_uses": "surrogate predictions fitted to complete initialization validation vectors only",
        "selection_policy": "non-domination ranks, objective extremes, then maximin normalized prediction distance",
        "optimizer": "DEAP eaMuPlusLambda + NSGA-III, repaired N-1 simplex coordinates",
        "population_size": population_size,
        "generations": generations,
        "crossover_probability": 0.7,
        "mutation_probability": 0.3,
        "reference_directions": references.tolist(),
        "surrogate_vector_evaluation_calls": prediction_calls,
        "surrogate_task_prediction_calls": prediction_calls * n_tasks,
        "measured_point_cost": 0,
        "archive_size": len(archive),
        "unique_new_pool_size": len(pool),
        "first_front_size": first_front_size,
        "excluded_initialization_proposals": excluded_pool_proposals,
        "duplicate_pool_proposals": duplicate_pool_proposals,
        "supplemental_simplex_predictions": supplemental,
        "lower_rank_selected_count": sum(candidate["selection_rank"] > 0 for candidate in selected),
        "candidates": selected,
    }


def _complete_fraction_vectors(vectors: Sequence[Sequence[float]]) -> np.ndarray:
    array = np.asarray(vectors, dtype=float)
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError("Metrics require complete finite measured objective vectors")
    if np.any(array < 0.0) or np.any(array > 1.0):
        raise ValueError("Measured accuracies must be fractions in [0, 1]")
    return array


def pareto_indices(vectors: Sequence[Sequence[float]]) -> list[int]:
    """Indices of all non-dominated measured maximization vectors, including ties."""
    if len(vectors) == 0:
        return []
    array = _complete_fraction_vectors(vectors)
    result = []
    for index, point in enumerate(array):
        dominated = np.all(array >= point, axis=1) & np.any(array > point, axis=1)
        if not np.any(dominated):
            result.append(index)
    return result


def hypervolume(vectors: Sequence[Sequence[float]], reference: Sequence[float]) -> float:
    """Exact maximization HV above the same-split zero-shot reference fractions.

    A point contributes a rectangle only if it weakly dominates the reference
    in every objective. Scores below the reference are never clipped, imputed or
    normalized. The exact minimization backend (legacy DEAP or moocore) receives
    negated scores and reference; units are (accuracy fraction)**number_of_tasks.
    """
    reference_array = np.asarray(reference, dtype=float)
    if reference_array.ndim != 1 or len(reference_array) < 2:
        raise ValueError("Hypervolume requires a same-order reference for >=2 tasks")
    _complete_fraction_vectors([reference_array])
    if len(vectors) == 0:
        return 0.0
    array = _complete_fraction_vectors(vectors)
    if array.shape[1] != len(reference_array):
        raise ValueError("Reference and measured objective dimensions do not match")
    eligible = array[np.all(array >= reference_array, axis=1)]
    if len(eligible) == 0:
        return 0.0
    eligible = np.unique(eligible, axis=0)
    eligible = eligible[pareto_indices(eligible)]
    return _minimization_hypervolume(-eligible, -reference_array)
