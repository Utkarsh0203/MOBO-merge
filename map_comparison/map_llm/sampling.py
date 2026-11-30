from __future__ import annotations

import numpy as np

from Sampling import Sampling

from .surrogate import QuadraticSurrogate

# BayOpt rounds every parameter vector to this many digits before deduplicating
# candidates (``ROUND_DIGITS`` in ``bo_multi_objective.py``). Matching it here
# makes the shared design drop exactly the repeats BayOpt drops.
_SHARED_ROUND_DIGITS = 8


def _shared_key(point) -> tuple[float, ...]:
    return tuple(round(float(value), _SHARED_ROUND_DIGITS) for value in point)


def _sobol_points(count: int, dimension: int, seed: int) -> np.ndarray:
    """BayOpt's Sobol pool for ``seed``.

    ``generate_initial_data`` calls botorch's ``draw_sobol_samples`` against
    unit bounds built with ``torch.zeros``/``torch.ones``, so the engine draws
    in float32 before the [0, 1] rescale widens it to double. Drawing in
    float32 and widening here reproduces those values bit for bit without
    depending on botorch being installed.
    """
    import torch
    from torch.quasirandom import SobolEngine

    engine = SobolEngine(dimension, scramble=True, seed=seed)
    return engine.draw(count, dtype=torch.float32).to(torch.float64).numpy()


def _strategy_extreme_points(dimension: int) -> list[list[float]]:
    """BayOpt's prefill points for the strategy this dimension implies.

    ``strategy_extreme_points`` yields alpha=1 then alpha=0 for ``linear``,
    which is MAP's one-variable case, and one expert one-hot point per weight
    for ``tv_linear``, which is MAP's task-arithmetic case.
    """
    if dimension == 1:
        return [[1.0], [0.0]]
    return [list(row) for row in np.eye(dimension)]


def shared_initial_design(count: int, dimension: int, seed: int) -> np.ndarray:
    """The points BayOpt's search starts from at ``seed``.

    BayOpt prefills its strategy's extreme points (``--include-model-points``,
    i.e. ``strategy_extreme_points``) and then tops the set up to ``n_init``
    from a scrambled Sobol pool, skipping any draw whose rounded key it has
    already recorded. Reproducing that order is what lets MAP and BayOpt begin
    from identical points at the same seed, for both merge families.
    """
    extremes = _strategy_extreme_points(dimension)
    if count < len(extremes):
        raise ValueError(
            f"Initial point count must cover all {len(extremes)} extreme points"
        )

    points = [list(point) for point in extremes]
    seen = {_shared_key(point) for point in points}
    remaining = count - len(points)
    if remaining > 0:
        # BayOpt sizes the pool as max(n_init * 4, needed + already recorded)
        # and walks it in order, so an oversized pool never shifts the prefix.
        pool = _sobol_points(max(count * 4, remaining + len(seen)), dimension, seed)
        for candidate in pool:
            key = _shared_key(candidate)
            if key in seen:
                continue
            points.append(list(candidate))
            seen.add(key)
            remaining -= 1
            if remaining == 0:
                break
        if remaining > 0:
            raise ValueError(
                f"Sobol pool exhausted before reaching {count} unique initial points"
            )
    return np.asarray(points, dtype=float)


def _linear_bin_fillers(design: np.ndarray) -> np.ndarray:
    """A point for each angular acquisition bin the design leaves empty.

    Bins that already hold an observation get nothing; only the empty ones are
    topped up, so the design grows by one point on most seeds.

    MAP scores a bin from the residuals of the points inside it, so a bin with
    no observation scores -inf, draws no proposals, and can never be entered
    again. BayOpt's linear design covers three of the four bins, so top it up
    with each empty bin's midpoint direction. Sharing BayOpt's opening points
    then costs no bin coverage.
    """
    from utils import get_sample_n_bins

    bin_count = get_sample_n_bins(2)
    edges = np.linspace(0.0, np.pi / 2.0, bin_count + 1)
    alpha = np.asarray(design, dtype=float).reshape(-1)
    occupied = set(
        np.minimum(
            np.searchsorted(edges, np.arctan2(1.0 - alpha, alpha), side="right") - 1,
            bin_count - 1,
        ).tolist()
    )
    fillers = []
    for index in range(bin_count):
        if index in occupied:
            continue
        middle = 0.5 * (edges[index] + edges[index + 1])
        cosine, sine = np.cos(middle), np.sin(middle)
        fillers.append([float(cosine / (cosine + sine))])
    return np.asarray(fillers, dtype=float).reshape(-1, 1)


def bayesian_initial_design(count: int, dimension: int, seed: int) -> np.ndarray:
    """The points Bayesian MAP starts from: BayOpt's design, plus bin cover.

    The first ``count`` points are exactly BayOpt's, which is what keeps the
    three methods paired. For the linear family they are followed by one point
    per angular bin they leave empty, because MAP's acquisition cannot recover
    such a bin later. The caller trades one update round per added point, so
    the objective-evaluation budget is unchanged.
    """
    design = shared_initial_design(count, dimension, seed)
    if dimension != 1:
        return design
    fillers = _linear_bin_fillers(design)
    if not fillers.size:
        return design
    return np.vstack((design, fillers))


def initial_points(
    count: int,
    dimension: int,
    seed: int,
    *,
    shared_count: int | None = None,
) -> np.ndarray:
    """Training design for one MAP method.

    The first ``shared_count`` points are BayOpt's initial design for ``seed``
    so that BayOpt, plain MAP and Bayesian MAP all open on the same candidates.
    Plain MAP asks for more points than that and keeps MAP's checked-in lattice
    sampler for the remainder.
    """
    shared_count = count if shared_count is None else shared_count
    if not 0 < shared_count <= count:
        raise ValueError("shared_count must be positive and at most count")

    shared = bayesian_initial_design(shared_count, dimension, seed)
    if count <= len(shared):
        return shared

    if dimension == 1:
        return np.vstack(
            (shared, _linear_interior_points(count, count - len(shared), seed, shared))
        )

    # Saving/restoring NumPy state keeps MAP's global-RNG lattice sampler
    # deterministic without perturbing lm-eval or the Bayesian sampler.
    random_state = np.random.get_state()
    np.random.seed(seed)
    try:
        lattice = Sampling(dimension).generate_adjusted_nd_points(count - len(shared))
    finally:
        np.random.set_state(random_state)

    lattice = np.asarray(lattice, dtype=float)
    seen = {_shared_key(point) for point in shared}
    kept = [row for row in lattice if _shared_key(row) not in seen]
    if len(kept) != len(lattice):
        raise ValueError(
            "MAP lattice points collided with the shared initial design; "
            "the plain design would be short"
        )
    return np.vstack((shared, np.asarray(kept, dtype=float)))


def bayesian_update_points(
    points: np.ndarray,
    targets: np.ndarray,
    surrogate: QuadraticSurrogate,
    *,
    count: int,
) -> np.ndarray:
    if surrogate.dimension == 1:
        return _linear_bayesian_update_points(points, targets, surrogate, count=count)
    from MAP import bayesian_pipeline, quadratic_model, sigmoid
    from utils import get_sample_n_bins, mean_plus_half_std

    updated_points, _ = bayesian_pipeline(
        data=np.asarray(points, dtype=float),
        nb_task=1,
        params=surrogate.parameters.tolist(),
        sampled_n_bins=get_sample_n_bins(points.shape[1]),
        ground_truth_target=np.asarray(targets, dtype=float),
        acquisition_function=mean_plus_half_std,
        quadratic_model_func=quadratic_model,
        activation=sigmoid,
        temperature=0.07,
        points_to_sample=count,
        prior_dist=None,
        lamba=0.5,
        std_percentage=20,
        std_sample=30,
        r_dist_type="uniform",
        r_dist_info={"min": 0.2, "max": 0.8},
    )
    return np.clip(np.asarray(updated_points, dtype=float), 0.0, 1.0)


def _linear_interior_points(
    total: int, draw: int, seed: int, exclude: np.ndarray
) -> np.ndarray:
    """MAP's interior design on the AB line, minus points already chosen.

    Keeps MAP's checked-in grid draw for plain MAP's remaining training points:
    a 1/(2*total) grid with the endpoints stripped, sampled with a local RNG so
    lm-eval and the Bayesian sampler's streams stay untouched.
    """
    grid = np.linspace(0.0, 1.0, 2 * total + 1)[1:-1]
    excluded = np.asarray(exclude, dtype=float).reshape(-1)
    if excluded.size:
        grid = grid[
            ~np.any(np.isclose(grid[:, None], excluded, atol=1e-12, rtol=0), axis=1)
        ]
    if draw > grid.size:
        raise ValueError(
            f"Linear interior grid holds {grid.size} points, cannot draw {draw}"
        )
    return (
        np.random.default_rng(seed)
        .choice(grid, size=draw, replace=False)
        .reshape(-1, 1)
    )


def _linear_bin_scores(
    points: np.ndarray,
    targets: np.ndarray,
    surrogate: QuadraticSurrogate,
) -> tuple[dict[tuple[float], float], float]:
    """MAP residual-UCB scores in angle coordinates of (alpha, 1-alpha)."""
    from utils import get_sample_n_bins, mean_plus_half_std

    points = np.asarray(points, dtype=float)
    targets = np.asarray(targets, dtype=float).reshape(-1)
    if points.shape != (len(targets), 1) or not len(targets):
        raise ValueError("Linear proposals require nonempty (N, 1) points and N targets")
    if not np.all(np.isfinite(points)) or np.any((points < 0) | (points > 1)):
        raise ValueError("Linear alpha values must be finite and lie in [0, 1]")
    if not np.all(np.isfinite(targets)):
        raise ValueError("Linear proposal targets must be finite")
    alpha = points[:, 0]
    angles = np.arctan2(1.0 - alpha, alpha)
    bin_count = get_sample_n_bins(2)
    edges = np.linspace(0.0, np.pi / 2.0, bin_count + 1)
    # Include alpha=0 (angle=pi/2) in the last bin. Interior bins remain
    # left-closed/right-open, so every observation belongs to exactly one bin.
    bin_indices = np.minimum(np.searchsorted(edges, angles, side="right") - 1, bin_count - 1)
    losses = (surrogate.predict(points) - targets) ** 2
    scores = {
        (float((lower + upper) / 2.0),): mean_plus_half_std(
            bin_indices == index, losses, lamba=0.5, std_percentage=20, std_sample=30
        )
        for index, (lower, upper) in enumerate(zip(edges[:-1], edges[1:]))
    }
    return scores, float(edges[1] - edges[0])


def _linear_bayesian_update_points(
    points: np.ndarray,
    targets: np.ndarray,
    surrogate: QuadraticSurrogate,
    *,
    count: int,
) -> np.ndarray:
    from utils import normalize_dict, sample_keys, sample_theta_uniformly

    if count <= 0:
        raise ValueError("Proposal count must be positive")
    scores, bin_size = _linear_bin_scores(points, targets, surrogate)
    probabilities = normalize_dict(scores, temperature=0.07)
    allocations = sample_keys(probabilities, count)
    proposals = []
    for middle, number in allocations.items():
        if number == 0:
            continue
        angles = sample_theta_uniformly(middle, bin_size, number)[:, 0]
        # Normalize MAP's sampled direction onto c_a+c_b=1. The sampled
        # radius cancels, so no radial draw is needed for the linear family.
        cosine, sine = np.cos(angles), np.sin(angles)
        alpha = cosine / (cosine + sine)
        proposals.append(np.clip(alpha, 0.0, 1.0).reshape(-1, 1))
    return np.vstack(proposals)
