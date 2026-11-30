from __future__ import annotations

import random
from typing import Sequence

import numpy as np

from .surrogate import QuadraticSurrogate


def nondominated_mask(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    mask = np.ones(len(values), dtype=bool)
    for index, value in enumerate(values):
        if not mask[index]:
            continue
        dominated_by_other = np.any(
            np.all(values >= value, axis=1) & np.any(values > value, axis=1)
        )
        if dominated_by_other:
            mask[index] = False
    return mask


def _reference_points(objective_count: int) -> np.ndarray:
    from deap import tools

    groups = [
        tools.uniform_reference_points(objective_count, 2, 1.0),
        tools.uniform_reference_points(objective_count, 1, 0.5),
    ]
    return np.unique(np.concatenate(groups, axis=0), axis=0)


def optimize_surrogates(
    surrogates: Sequence[QuadraticSurrogate],
    *,
    dimension: int,
    population_size: int,
    generations: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if not surrogates:
        raise ValueError("At least one objective surrogate is required")
    from deap import algorithms, base, creator, tools

    random.seed(seed)
    objective_count = len(surrogates)
    fitness_name = f"FitnessMAPLLMMaxM{objective_count}"
    individual_name = f"IndividualMAPLLMD{dimension}M{objective_count}"
    if not hasattr(creator, fitness_name):
        creator.create(
            fitness_name,
            base.Fitness,
            weights=(1.0,) * objective_count,
        )
    if not hasattr(creator, individual_name):
        creator.create(
            individual_name,
            list,
            fitness=getattr(creator, fitness_name),
        )

    np.random.seed(seed)
    toolbox = base.Toolbox()
    toolbox.register("attribute", np.random.uniform, 0.0, 1.0)
    toolbox.register(
        "individual",
        tools.initRepeat,
        getattr(creator, individual_name),
        toolbox.attribute,
        n=dimension,
    )
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register(
        "evaluate",
        lambda individual: tuple(
            surrogate.predict_one(individual) for surrogate in surrogates
        ),
    )
    toolbox.register(
        "mate",
        tools.cxSimulatedBinaryBounded,
        low=[0.0] * dimension,
        up=[1.0] * dimension,
        eta=20.0,
    )
    toolbox.register(
        "mutate",
        tools.mutPolynomialBounded,
        low=[0.0] * dimension,
        up=[1.0] * dimension,
        eta=20.0,
        indpb=1.0 / dimension,
    )
    toolbox.register(
        "select",
        tools.selNSGA3,
        ref_points=_reference_points(objective_count),
    )

    population = toolbox.population(n=population_size)
    hall_of_fame = tools.ParetoFront()
    algorithms.eaMuPlusLambda(
        population,
        toolbox,
        mu=population_size,
        lambda_=population_size,
        cxpb=0.7,
        mutpb=0.3,
        ngen=generations,
        halloffame=hall_of_fame,
        verbose=False,
    )
    decisions = np.asarray([list(individual) for individual in hall_of_fame])
    objectives = np.asarray(
        [list(individual.fitness.values) for individual in hall_of_fame]
    )
    return decisions, objectives


def select_diverse_front_points(
    decisions: np.ndarray,
    objectives: np.ndarray,
    count: int,
) -> tuple[np.ndarray, np.ndarray]:
    if len(decisions) <= count:
        return decisions, objectives
    objective_min = objectives.min(axis=0)
    span = objectives.max(axis=0) - objective_min
    span[span == 0.0] = 1.0
    normalized = (objectives - objective_min) / span

    selected: list[int] = []
    for objective_index in range(objectives.shape[1]):
        extreme = int(np.argmax(normalized[:, objective_index]))
        if extreme not in selected:
            selected.append(extreme)
        if len(selected) == count:
            break
    while len(selected) < count:
        remaining = [index for index in range(len(decisions)) if index not in selected]
        distances = []
        for index in remaining:
            nearest = min(
                float(np.linalg.norm(normalized[index] - normalized[chosen]))
                for chosen in selected
            )
            distances.append(nearest)
        selected.append(remaining[int(np.argmax(distances))])
    return decisions[selected], objectives[selected]


def hypervolume(values: np.ndarray, reference_point: Sequence[float]) -> float:
    """Exact dominated hypervolume for the two- and three-objective MAP runs."""

    values = np.asarray(values, dtype=float)
    reference = np.asarray(reference_point, dtype=float)
    if values.size == 0:
        return 0.0
    values = values[np.all(values > reference, axis=1)]
    if values.size == 0:
        return 0.0
    values = values[nondominated_mask(values)]

    def recursive(points: np.ndarray, ref: np.ndarray) -> float:
        if points.shape[1] == 1:
            return max(0.0, float(np.max(points[:, 0]) - ref[0]))
        boundaries = np.unique(np.concatenate(([ref[0]], points[:, 0])))
        total = 0.0
        for lower, upper in zip(boundaries[:-1], boundaries[1:]):
            active = points[points[:, 0] >= upper]
            if len(active):
                total += float(upper - lower) * recursive(active[:, 1:], ref[1:])
        return total

    return recursive(values, reference)
