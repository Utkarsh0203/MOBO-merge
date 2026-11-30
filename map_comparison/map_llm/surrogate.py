from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def sigmoid(values: np.ndarray | float) -> np.ndarray:
    clipped = np.clip(values, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def quadratic_parameter_count(dimension: int) -> int:
    return (dimension + 1) * (dimension + 2) // 2


def quadratic_features(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    if points.ndim == 1:
        points = points.reshape(1, -1)
    if points.ndim != 2:
        raise ValueError("Quadratic input must be a one- or two-dimensional array")

    columns: list[np.ndarray] = []
    dimension = points.shape[1]
    for index in range(dimension):
        columns.append(points[:, index] ** 2)
    for first in range(dimension):
        for second in range(first + 1, dimension):
            columns.append(points[:, first] * points[:, second])
    for index in range(dimension):
        columns.append(points[:, index])
    columns.append(np.ones(points.shape[0], dtype=float))
    return np.column_stack(columns)


@dataclass(frozen=True)
class QuadraticSurrogate:
    parameters: np.ndarray
    dimension: int

    def predict(self, points: np.ndarray) -> np.ndarray:
        features = quadratic_features(points)
        if features.shape[1] != len(self.parameters):
            raise ValueError("Surrogate parameter count does not match input dimension")
        return sigmoid(features @ self.parameters)

    def predict_one(self, point: list[float] | np.ndarray) -> float:
        return float(self.predict(np.asarray(point, dtype=float))[0])


def fit_quadratic_surrogate(points: np.ndarray, targets: np.ndarray) -> QuadraticSurrogate:
    points = np.asarray(points, dtype=float)
    targets = np.asarray(targets, dtype=float).reshape(-1)
    if points.ndim != 2 or points.shape[0] != targets.shape[0]:
        raise ValueError("points and targets must contain the same number of rows")
    expected_parameters = quadratic_parameter_count(points.shape[1])
    if points.shape[0] < expected_parameters:
        raise ValueError(
            f"A {points.shape[1]}D full quadratic needs at least "
            f"{expected_parameters} observations; received {points.shape[0]}"
        )
    if np.any(targets < 0.0) or np.any(targets > 1.0):
        raise ValueError("The MAP accuracy surrogate expects objective values in [0, 1]")

    features = quadratic_features(points)
    from scipy.optimize import curve_fit

    def model(_: np.ndarray, *parameters: float) -> np.ndarray:
        return sigmoid(features @ np.asarray(parameters, dtype=float))

    parameters, _ = curve_fit(
        model,
        points.T,
        targets,
        p0=np.ones(expected_parameters, dtype=float),
    )
    return QuadraticSurrogate(
        parameters=np.asarray(parameters, dtype=float),
        dimension=points.shape[1],
    )


def coefficient_of_determination(
    surrogate: QuadraticSurrogate,
    points: np.ndarray,
    targets: np.ndarray,
) -> float:
    targets = np.asarray(targets, dtype=float).reshape(-1)
    predictions = surrogate.predict(points)
    residual_sum = float(np.sum((targets - predictions) ** 2))
    total_sum = float(np.sum((targets - np.mean(targets)) ** 2))
    if total_sum == 0.0:
        return 1.0 if residual_sum == 0.0 else 0.0
    return 1.0 - residual_sum / total_sum
