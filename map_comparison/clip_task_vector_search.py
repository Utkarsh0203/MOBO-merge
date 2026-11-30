"""Shared sampling and search math for the direct CLIP task-vector runner.

The algorithms and random streams are unchanged by the file-layout refactor.
There is no model/data loading at import time, including for --dry-run.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import random
import warnings

VERSION = "clip-task-vector-v2"
# Keep proposal RNG identical; v2 changes test selection and budget accounting.
SEED_NAMESPACE = "clip-task-vector-v1"

def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def coefficient_key(coefficients) -> str:
    """Exact float identity: never attach a cached score to different coefficients."""
    return digest([float(x).hex() for x in coefficients])


def coefficients(values, dimension: int) -> list[float]:
    result = [float(x) for x in values]
    if len(result) != dimension or any(not math.isfinite(x) or not 0 <= x <= 1 for x in result):
        raise ValueError(f"Expected {dimension} independent coefficients in [0, 1]")
    return [0.0 if x == 0 else x for x in result]


def quadratic_size(dimension: int) -> int:
    return (dimension + 1) * (dimension + 2) // 2


def initial_design(protocol, count: int | None = None) -> list[list[float]]:
    """BayOpt's task-vector one-hots, then its float32 scrambled Sobol stream.

    This reproduces the existing tv_linear initialization, including draw dtype
    and rounded duplicate rejection, without importing the LLM runner. Extensions
    retain exactly the same prefix. No angular-bin coverage points are added.
    """
    import torch
    count = protocol.shared_count if count is None else count
    if count < protocol.task_count:
        raise ValueError("Design count must include all expert corners")
    points = torch.eye(protocol.task_count, dtype=torch.float64).tolist()
    seen = {tuple(round(x, 8) for x in row) for row in points}
    engine = torch.quasirandom.SobolEngine(protocol.task_count, scramble=True, seed=protocol.seed)
    while len(points) < count:
        for row in engine.draw(max(count * 4, 16), dtype=torch.float32).double().tolist():
            key = tuple(round(x, 8) for x in row)
            if key in seen:
                continue
            seen.add(key)
            points.append(row)
            if len(points) == count:
                break
    return points


def quadratic_features(points):
    import numpy as np
    x = np.asarray(points, dtype=float)
    d = x.shape[1]
    return np.column_stack([*[x[:, i] ** 2 for i in range(d)],
                            *[x[:, i] * x[:, j] for i in range(d) for j in range(i + 1, d)],
                            *[x[:, i] for i in range(d)], np.ones(len(x))])


def fitting_design(protocol) -> tuple[list[list[float]], int]:
    """MAP may need observations beyond the shared BO prefix to identify its fit.

    These are paid fitting measurements, not shared-initial points and not bin
    fillers. Fail before model loading if the fixed budget cannot identify a fit.
    """
    import numpy as np
    points = initial_design(protocol, protocol.plain_fit_count)
    size = quadratic_size(protocol.task_count)
    for count in range(max(protocol.shared_count, size), len(points) + 1):
        if np.linalg.matrix_rank(quadratic_features(points[:count])) == size:
            return points, count
    raise ValueError("MAP design is rank deficient within the fixed merge budget")


def step_seed(seed: int, phase: str, step: int, attempt: int = 0) -> int:
    # Proposal RNG is independent of evaluations, cache hits, and interruptions.
    return int(digest([SEED_NAMESPACE, seed, phase, step, attempt])[:8], 16)


def merge_task_vectors(base_state, expert_states, point):
    """FP32 base-plus-deltas arithmetic, in fixed task order; no normalization."""
    values = coefficients(point, len(expert_states))
    state = {}
    for name, base in base_state.items():
        merged = base.clone()
        if base.is_floating_point() or base.is_complex():
            for weight, expert in zip(values, expert_states):
                if weight:
                    merged.add_(expert[name] - base, alpha=weight)
        state[name] = merged
    return state


@contextmanager
def seeded(seed):
    import numpy as np
    import torch
    python_state, numpy_state = random.getstate(), np.random.get_state()
    # Algorithms use CPU tensors. Evaluator CUDA RNG is managed independently.
    with torch.random.fork_rng(devices=[]):
        random.seed(seed)
        np.random.seed(seed)
        torch.random.default_generator.manual_seed(seed)
        try:
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)


def fit_map(points, targets):
    import numpy as np
    from MAP import quadratic_model, sigmoid
    from scipy.optimize import curve_fit
    x, y = np.asarray(points, dtype=float), np.asarray(targets, dtype=float)
    if x.ndim != 2 or y.shape != (len(x),) or not np.isfinite(y).all() or np.any((y < 0) | (y > 1)):
        raise ValueError("MAP requires measured accuracy fractions for every fitting row")
    size = quadratic_size(x.shape[1])
    design = quadratic_features(x)
    rank = int(np.linalg.matrix_rank(design))
    if rank != size:
        raise ValueError(f"Full MAP quadratic needs rank {size}; got {rank}")

    def model(values, *parameters):
        return quadratic_model(values, parameters, activation=sigmoid)

    # Same sigmoid quadratic, least-squares objective and all-ones start as the
    # authors/LLM adapter. Only the solver's work limit is increased for N=4..8.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        parameters, _ = curve_fit(model, x.T, y, p0=np.ones(size), maxfev=100000)
    predicted = model(x.T, *parameters)
    if not np.isfinite(parameters).all() or not np.isfinite(predicted).all():
        raise ValueError("MAP fit produced nonfinite parameters or predictions")
    return {"parameters": parameters.tolist(), "rank": rank, "training_points": len(x),
            "rmse": float(np.sqrt(np.mean((predicted - y) ** 2))),
            "warnings": [str(w.message) for w in caught]}


def propose_map_bayesian(points, targets, seed, excluded):
    import numpy as np
    from MAP import bayesian_pipeline, quadratic_model, sigmoid
    from utils import get_sample_n_bins, mean_plus_half_std
    fit = fit_map(points, targets)
    x = np.asarray(points, dtype=float)
    bins = get_sample_n_bins(x.shape[1])
    with seeded(seed):
        for attempt in range(1000):
            proposal, distribution = bayesian_pipeline(
                data=x, nb_task=1, params=fit["parameters"], sampled_n_bins=bins,
                ground_truth_target=np.asarray(targets, dtype=float),
                acquisition_function=mean_plus_half_std,
                quadratic_model_func=quadratic_model, activation=sigmoid,
                temperature=0.07, points_to_sample=1, prior_dist=None,
                lamba=0.5, std_percentage=20, std_sample=30,
                r_dist_type="uniform", r_dist_info={"min": 0.2, "max": 0.8})
            point = coefficients(proposal[0], x.shape[1])
            if coefficient_key(point) in excluded:
                continue
            probabilities = np.asarray(list(distribution.values()))
            if not np.isfinite(probabilities).all() or not np.isclose(probabilities.sum(), 1):
                raise ValueError("Upstream MAP sampler produced invalid bin probabilities")
            return point, {
                "fit": fit, "seed": seed, "duplicate_rejections": attempt,
                "total_bins": len(distribution), "positive_probability_bins": int((probabilities > 0).sum()),
                "bin_probabilities": [{"center": list(k), "probability": float(v)} for k, v in distribution.items()],
            }
    raise RuntimeError("MAP sampler did not produce a new merge after 1000 attempts")


def select_map_final(fits, count, seed, excluded, *, population_size=100, generations=150):
    import numpy as np
    from MAP import create_reference_points, quadratic_model, sigmoid
    from deap import algorithms, base, tools
    from clip_map_surrogate import _fitness_types, _diverse_subset

    dimension = len(fits)
    individual_type = _fitness_types(dimension)
    toolbox = base.Toolbox()
    toolbox.register("attr_float", np.random.uniform, 0.0, 1.0)
    toolbox.register("individual", tools.initRepeat, individual_type, toolbox.attr_float, n=dimension)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", lambda x: tuple(float(quadratic_model(
        np.asarray(x), fit["parameters"], activation=sigmoid)) for fit in fits))
    toolbox.register("mate", tools.cxSimulatedBinaryBounded, eta=20.0, low=0.0, up=1.0)
    toolbox.register("mutate", tools.mutPolynomialBounded, eta=20.0, low=0.0, up=1.0, indpb=1.0 / dimension)
    toolbox.register("select", tools.selNSGA3,
                     ref_points=create_reference_points(dimension, [2, 1], [1.0, 0.5]))
    with seeded(seed):
        population = toolbox.population(n=population_size)
        archive = tools.ParetoFront()
        population, _ = algorithms.eaMuPlusLambda(
            population, toolbox, mu=population_size, lambda_=population_size,
            cxpb=0.7, mutpb=0.3, ngen=generations, halloffame=archive, verbose=False)
        pool = {}
        for source, members in (("predicted_pareto_archive", archive), ("last_population", population)):
            for member in members:
                point = coefficients(member, dimension)
                key = coefficient_key(point)
                if key not in excluded and key not in pool:
                    pool[key] = {"coefficients": point, "predictions": list(member.fitness.values), "source": source}
        # Keep the fixed final measurement allocation even if the predicted
        # front collapses. Lower ranks/supplemental proposals are disclosed.
        while len(pool) < count:
            point = np.random.uniform(0, 1, dimension).tolist()
            key = coefficient_key(point)
            if key not in excluded and key not in pool:
                pool[key] = {"coefficients": point, "predictions": list(toolbox.evaluate(point)),
                             "source": "supplemental_surrogate_only"}
    proposals = [pool[k] for k in sorted(pool)]
    members = []
    for index, proposal in enumerate(proposals):
        member = individual_type([index])
        member.fitness.values = proposal["predictions"]
        members.append(member)
    fronts = tools.sortNondominated(members, k=count)
    predictions = np.asarray([p["predictions"] for p in proposals])
    selected = []
    for rank, front in enumerate(fronts):
        indices = sorted(int(member[0]) for member in front)
        for index in _diverse_subset(indices, predictions, count - len(selected)):
            selected.append({**proposals[index], "predicted_rank": rank})
        if len(selected) == count:
            break
    return selected


def propose_bo(points, values, reference, seed, excluded, *, batch_limit=1, partition_workers=1):
    """Existing BayOpt SingleTaskGP + exact qLogNEHVI, q=1, on the common cube.

    This avoids importing the legacy runner's LLM stack and GPU environment
    mutation. GP transforms, fitting fallback, MC samples and optimization
    settings match bo_multi_objective.py and clip_merge/acquisition.py.
    """
    import numpy as np
    import torch
    from botorch.fit import fit_gpytorch_mll
    from botorch.optim.fit import fit_gpytorch_mll_torch
    from botorch.models import SingleTaskGP
    from botorch.models.transforms.input import Normalize
    from botorch.models.transforms.outcome import Standardize
    from botorch.optim import optimize_acqf
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from clip_merge.acquisition import build_acquisition

    x, y = torch.tensor(points, dtype=torch.double), torch.tensor(values, dtype=torch.double)
    d = x.shape[1]
    bounds = torch.stack((torch.zeros(d, dtype=torch.double), torch.ones(d, dtype=torch.double)))
    with seeded(seed):
        model = SingleTaskGP(x, y, input_transform=Normalize(d=d, bounds=bounds),
                             outcome_transform=Standardize(m=y.shape[1]))
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        try:
            fit_gpytorch_mll(mll)
        except RuntimeError as error:
            if "does not require grad" not in str(error):
                raise
            mll.train()
            try:
                fit_gpytorch_mll_torch(mll)
            except RuntimeError as fallback_error:
                if "does not require grad" not in str(fallback_error):
                    raise
                warnings.warn("GP fitting skipped after the existing insufficient-gradient fallback")
        model.eval()
        acquisition = build_acquisition(model, x, y, reference, partition_workers=partition_workers)
        for attempt in range(5):
            candidate, _ = optimize_acqf(
                acquisition, bounds=bounds, q=1, num_restarts=5 * d, raw_samples=50 * d,
                options={"batch_limit": batch_limit, "maxiter": 200}, sequential=True)
            point = coefficients(candidate.detach().cpu()[0].tolist(), d)
            # Match legacy BO's duplicate tolerance, but do not assign a cached
            # observation to the nearby candidate or count it as a new merge.
            rounded = tuple(round(v, 8) for v in point)
            if coefficient_key(point) not in excluded and rounded not in {
                    tuple(round(v, 8) for v in row) for row in points}:
                return point, {"seed": seed, "duplicate_rejections": attempt}
        # A repeated optimum must not consume an iteration or permanently stall
        # the fixed merge budget. Fall back to the best *new* raw Sobol candidate
        # under the same acquisition (not a random-search observation).
        pool = torch.quasirandom.SobolEngine(d, scramble=True, seed=seed).draw(
            max(256, 50 * d), dtype=torch.double)
        seen = {tuple(round(v, 8) for v in row) for row in points}
        eligible = [row for row in pool if tuple(round(v, 8) for v in row.tolist()) not in seen]
        best, best_value = None, -float("inf")
        with torch.no_grad():
            for row in eligible:
                value = float(acquisition(row.reshape(1, 1, d)).item())
                if np.isfinite(value) and value > best_value:
                    best, best_value = row, value
        if best is not None:
            return best.tolist(), {"seed": seed, "duplicate_rejections": 5,
                                   "source": "best_unseen_sobol_acquisition_fallback", "acquisition_value": best_value}
    raise RuntimeError("BO could not find a finite acquisition value for a new configuration")
