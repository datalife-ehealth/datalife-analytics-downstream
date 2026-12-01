"""Cross-fitted augmented inverse-probability estimate for a censored mean."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from .regimes import RegimeM3Data

_NORMAL_975 = 1.959963984540054


@dataclass(frozen=True, slots=True)
class AIPWMeanResult:
    """Immutable point estimate and normal-approximation uncertainty summary."""

    estimate: float
    std_error: float
    ci_lower: float
    ci_upper: float
    n: int
    observed_rate: float
    clipped_count: int


def _standardize(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale == 0.0] = 1.0
    return (train - mean) / scale, (test - mean) / scale


def _design(values: np.ndarray) -> np.ndarray:
    return np.column_stack((np.ones(values.shape[0]), values))


def _predict_logistic(
    train: np.ndarray, labels: np.ndarray, test: np.ndarray, regularization: float
) -> np.ndarray:
    train_scaled, test_scaled = _standardize(train, test)
    rate = float(labels.mean())
    if rate == 0.0 or rate == 1.0:
        return np.full(test.shape[0], (labels.sum() + 0.5) / (labels.size + 1.0))

    design = _design(train_scaled)
    penalty = np.full(design.shape[1], regularization)
    penalty[0] *= 1e-4
    coefficients = np.zeros(design.shape[1], dtype=np.float64)

    def objective(beta: np.ndarray) -> float:
        linear = design @ beta
        return float(
            np.logaddexp(0.0, linear).sum()
            - np.dot(labels, linear)
            + 0.5 * np.dot(penalty * beta, beta)
        )

    for _ in range(100):
        linear = np.clip(design @ coefficients, -35.0, 35.0)
        probability = 1.0 / (1.0 + np.exp(-linear))
        gradient = design.T @ (probability - labels) + penalty * coefficients
        weights = probability * (1.0 - probability)
        hessian = (design.T * weights) @ design + np.diag(penalty)
        step_direction = np.linalg.solve(hessian, gradient)
        if np.linalg.norm(step_direction, ord=np.inf) < 1e-9:
            break

        current = objective(coefficients)
        step = 1.0
        while step > 1e-8:
            candidate = coefficients - step * step_direction
            if objective(candidate) <= current:
                coefficients = candidate
                break
            step *= 0.5
        else:
            break

    test_design = _design(test_scaled)
    linear = np.clip(test_design @ coefficients, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-linear))


def _predict_mean(
    train_features: np.ndarray,
    train_outcomes: np.ndarray,
    test_features: np.ndarray,
    regularization: float,
) -> np.ndarray:
    train_scaled, test_scaled = _standardize(train_features, test_features)
    design = _design(train_scaled)
    penalty = np.eye(design.shape[1], dtype=np.float64) * regularization
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ train_outcomes)
    return np.clip(_design(test_scaled) @ coefficients, 0.0, 1.0)


def _crossfit_folds(observed: np.ndarray, fold_count: int, random_state: int) -> list[np.ndarray]:
    rng = np.random.default_rng(random_state)
    folds: list[list[int]] = [[] for _ in range(fold_count)]
    observed_indices = np.flatnonzero(observed)
    missing_indices = np.flatnonzero(~observed)
    rng.shuffle(observed_indices)
    rng.shuffle(missing_indices)

    for index, row in enumerate(observed_indices):
        folds[index % fold_count].append(int(row))
    for row in missing_indices:
        target = min(range(fold_count), key=lambda index: len(folds[index]))
        folds[target].append(int(row))
    return [np.asarray(sorted(fold), dtype=np.int64) for fold in folds]


def compute_aipw_mean(
    m3_data: RegimeM3Data,
    *,
    n_splits: int = 5,
    random_state: int = 0,
    clip_min: float = 0.01,
    clip_max: float = 0.99,
    regularization: float = 1e-6,
) -> AIPWMeanResult:
    """Estimate the full-cohort mean using deterministic cross-fitting.

    The propensity and outcome nuisance models are ridge logistic and ridge
    linear regressions implemented with NumPy. The influence-function standard
    error uses the sample variance of the cross-fitted scores.
    """
    if not isinstance(m3_data, RegimeM3Data):
        raise ValueError("m3_data must be RegimeM3Data")
    if not isinstance(n_splits, Integral) or isinstance(n_splits, bool) or n_splits < 2:
        raise ValueError("n_splits must be an integer of at least two")
    if not isinstance(random_state, Integral) or isinstance(random_state, bool):
        raise ValueError("random_state must be an integer")
    if (
        isinstance(clip_min, bool)
        or isinstance(clip_max, bool)
        or not np.isfinite(clip_min)
        or not np.isfinite(clip_max)
        or not 0.0 < clip_min < clip_max < 1.0
    ):
        raise ValueError("clip bounds must satisfy 0 < clip_min < clip_max < 1")
    if not np.isfinite(regularization) or regularization <= 0.0:
        raise ValueError("regularization must be finite and positive")

    features = np.asarray(m3_data.H, dtype=np.float64)
    observed = np.asarray(m3_data.R, dtype=np.bool_)
    losses = np.asarray(m3_data.observed_losses, dtype=np.float64)
    n = int(observed.size)
    observed_n = int(observed.sum())
    observed_rate = observed_n / n

    if observed_n == 0:
        raise ValueError("AIPW mean is undefined when all outcomes are censored")
    if observed_n == n:
        estimate = float(losses.mean())
        std_error = float(losses.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
        return AIPWMeanResult(
            estimate=estimate,
            std_error=std_error,
            ci_lower=estimate - _NORMAL_975 * std_error,
            ci_upper=estimate + _NORMAL_975 * std_error,
            n=n,
            observed_rate=1.0,
            clipped_count=0,
        )
    if observed_n < 2:
        raise ValueError("cross-fitting requires at least two observed outcomes")

    fold_count = min(int(n_splits), n)
    folds = _crossfit_folds(observed, fold_count, int(random_state))
    outcomes = np.zeros(n, dtype=np.float64)
    outcomes[observed] = losses
    propensity = np.empty(n, dtype=np.float64)
    outcome_mean = np.empty(n, dtype=np.float64)

    for test_indices in folds:
        train_mask = np.ones(n, dtype=np.bool_)
        train_mask[test_indices] = False
        train_indices = np.flatnonzero(train_mask)
        observed_train = train_indices[observed[train_indices]]
        if observed_train.size == 0:
            raise ValueError("each cross-fitting training fold must contain observed outcomes")

        propensity[test_indices] = _predict_logistic(
            features[train_indices],
            observed[train_indices].astype(np.float64),
            features[test_indices],
            regularization,
        )
        outcome_mean[test_indices] = _predict_mean(
            features[observed_train],
            outcomes[observed_train],
            features[test_indices],
            regularization,
        )

    clipped = (propensity < clip_min) | (propensity > clip_max)
    propensity = np.clip(propensity, clip_min, clip_max)
    scores = outcome_mean + observed.astype(np.float64) / propensity * (outcomes - outcome_mean)
    estimate = float(scores.mean())
    std_error = float(scores.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return AIPWMeanResult(
        estimate=estimate,
        std_error=std_error,
        ci_lower=estimate - _NORMAL_975 * std_error,
        ci_upper=estimate + _NORMAL_975 * std_error,
        n=n,
        observed_rate=observed_rate,
        clipped_count=int(clipped.sum()),
    )


__all__ = ["AIPWMeanResult", "compute_aipw_mean"]
