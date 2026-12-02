"""Overlap, effective-sample-size, and disclosure diagnostics."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .regimes import RegimeM1Data, RegimeM3Data

FloatArray = NDArray[np.float64]


class NonFiniteNumericsError(FloatingPointError):
    """Raised when diagnostic fitting or reductions become numerically unstable."""


@dataclass(frozen=True, slots=True)
class GovernanceThresholds:
    """Validated release and identification thresholds for the inference engine."""

    min_positivity: float = 0.05
    min_ess_ratio: float = 0.25
    max_bound_width: float = 0.35
    max_ledger_error: float = 0.15
    min_cell_count: int = 10
    max_cumulative_drift: float = 0.20

    def __post_init__(self) -> None:
        for name in (
            "min_positivity",
            "min_ess_ratio",
            "max_bound_width",
            "max_ledger_error",
            "max_cumulative_drift",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not np.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be a finite value in [0, 1]")
        if (
            not isinstance(self.min_cell_count, Integral)
            or isinstance(self.min_cell_count, bool)
            or self.min_cell_count < 1
        ):
            raise ValueError("min_cell_count must be a positive integer")
        object.__setattr__(self, "min_cell_count", int(self.min_cell_count))


@dataclass(frozen=True, slots=True)
class IdentifiabilityDiagnostics:
    """Compact diagnostics derived from one eligible cohort and its query history."""

    n_eligible: int
    n_observed: int
    observed_rate: float
    missing_rate: float
    min_propensity: float
    effective_sample_size: float
    ess_ratio: float
    max_weight: float
    weight_p99: float
    min_subgroup_count: int | None
    has_small_cell: bool
    cumulative_drift: float


def _labels(values: ArrayLike, name: str, expected_size: int | None = None) -> list[str]:
    labels = np.asarray(values, dtype=object)
    if labels.ndim != 1 or (expected_size is not None and labels.size != expected_size):
        raise ValueError(f"{name} must be a one-dimensional vector with the expected length")
    normalized: list[str] = []
    for value in labels:
        if isinstance(value, np.generic):
            value = value.item()
        try:
            hash(value)
        except TypeError as exc:
            raise ValueError(f"{name} values must be hashable scalars") from exc
        normalized.append("<missing>" if value is None else str(value))
    return normalized


def _estimate_propensity(data: RegimeM1Data, observed: NDArray[np.bool_]) -> FloatArray:
    """Fit a small ridge-logistic model, or use the cohort rate without M3 covariates."""
    rate = float(observed.mean())
    if not isinstance(data, RegimeM3Data) or rate in (0.0, 1.0):
        return np.full(data.total_n, np.clip(rate, 1e-6, 1.0 - 1e-6), dtype=np.float64)

    features = np.asarray(data.H, dtype=np.float64)
    max_magnitude = float(np.max(np.abs(features), initial=0.0))
    safe_magnitude = np.sqrt(np.finfo(np.float64).max) / 4.0
    if not np.isfinite(max_magnitude) or max_magnitude > safe_magnitude:
        raise NonFiniteNumericsError("covariate magnitude exceeds stable diagnostic range")
    column_magnitude = np.max(np.abs(features), axis=0)
    column_magnitude[column_magnitude == 0.0] = 1.0
    scaled_features = features / column_magnitude
    center = scaled_features.mean(axis=0)
    scale = scaled_features.std(axis=0)
    scale[scale == 0.0] = 1.0
    design = np.column_stack(((scaled_features - center) / scale,))
    design = np.column_stack((np.ones(data.total_n), design))
    if not np.all(np.isfinite(design)):
        raise NonFiniteNumericsError("standardized covariates are non-finite")
    penalty = np.full(design.shape[1], 1e-3, dtype=np.float64)
    penalty[0] = 1e-8
    coefficients = np.zeros(design.shape[1], dtype=np.float64)
    labels = observed.astype(np.float64)

    for _ in range(60):
        linear = np.clip(design @ coefficients, -30.0, 30.0)
        probabilities = 1.0 / (1.0 + np.exp(-linear))
        gradient = design.T @ (probabilities - labels) + penalty * coefficients
        weights = probabilities * (1.0 - probabilities)
        hessian = (design.T * weights) @ design + np.diag(penalty)
        if not np.all(np.isfinite(gradient)) or not np.all(np.isfinite(hessian)):
            raise NonFiniteNumericsError("propensity fit produced non-finite derivatives")
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step)):
            raise NonFiniteNumericsError("propensity fit produced non-finite coefficients")
        coefficients -= step
        if np.linalg.norm(step, ord=np.inf) < 1e-8:
            break

    linear = np.clip(design @ coefficients, -30.0, 30.0)
    propensity = np.clip(1.0 / (1.0 + np.exp(-linear)), 1e-6, 1.0)
    if not np.all(np.isfinite(propensity)):
        raise NonFiniteNumericsError("propensity predictions are non-finite")
    return propensity


def _total_variation(left: Sequence[str], right: Sequence[str]) -> float:
    left_counts = Counter(left)
    right_counts = Counter(right)
    categories = set(left_counts) | set(right_counts)
    distance = 0.5 * sum(
        abs(left_counts.get(label, 0) / len(left) - right_counts.get(label, 0) / len(right))
        for label in categories
    )
    if not np.isfinite(distance):
        raise NonFiniteNumericsError("query-history drift is non-finite")
    return float(distance)


def compute_identifiability_diagnostics(
    data: RegimeM1Data,
    *,
    propensity_scores: ArrayLike | None = None,
    subgroup_labels: ArrayLike | None = None,
    historical_subgroup_labels: ArrayLike | None = None,
    query_history_subgroup_labels: Sequence[ArrayLike] | None = None,
    historical_observed: ArrayLike | None = None,
    min_cell_count: int = 10,
) -> IdentifiabilityDiagnostics:
    """Compute propensity overlap, IPW ESS, small-cell, and cumulative-drift metrics.

    ``RegimeM1Data.q`` is the existing contract's *observed* rate. The returned
    ``missing_rate`` is therefore ``1 - q``. M3 covariates are used to estimate
    propensities when callers do not provide cross-fitted or externally fitted scores.
    """
    if not isinstance(data, RegimeM1Data):
        raise TypeError("data must be RegimeM1Data or RegimeM3Data")
    if (
        not isinstance(min_cell_count, Integral)
        or isinstance(min_cell_count, bool)
        or min_cell_count < 1
    ):
        raise ValueError("min_cell_count must be a positive integer")
    n = int(data.total_n)
    observed_count = int(data.observed_losses.size)
    if isinstance(data, RegimeM3Data):
        observed = np.asarray(data.R, dtype=np.bool_)
    else:
        observed = np.zeros(n, dtype=np.bool_)
        observed[:observed_count] = True

    if propensity_scores is None:
        propensity = _estimate_propensity(data, observed)
    else:
        try:
            propensity = np.asarray(propensity_scores, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("propensity_scores must be numeric") from exc
        if (
            propensity.shape != (n,)
            or not np.all(np.isfinite(propensity))
            or np.any((propensity <= 0.0) | (propensity > 1.0))
        ):
            raise ValueError("propensity_scores must be finite probabilities in (0, 1]")
    if not np.all(np.isfinite(propensity)):
        raise NonFiniteNumericsError("propensity scores are non-finite")

    weights = np.zeros(n, dtype=np.float64)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        weights[observed] = 1.0 / propensity[observed]
        weight_sum = float(weights.sum())
        squared_sum = float(np.dot(weights, weights))
    if not np.all(np.isfinite(weights)) or not np.isfinite(weight_sum + squared_sum):
        raise NonFiniteNumericsError("inverse-probability weights are non-finite")
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        ess = weight_sum * weight_sum / squared_sum if squared_sum > 0.0 else 0.0
    observed_rate = observed_count / n

    counts: Counter[str] = Counter()
    if subgroup_labels is not None:
        current_labels = _labels(subgroup_labels, "subgroup_labels", n)
        counts = Counter(current_labels)
        min_count = min(counts.values())
    else:
        current_labels = []
        min_count = n

    if query_history_subgroup_labels is not None:
        if subgroup_labels is None or historical_subgroup_labels is not None:
            raise ValueError(
                "query_history_subgroup_labels requires current labels and "
                "excludes historical labels"
            )
        history = [
            _labels(labels, "query_history_subgroup_labels")
            for labels in query_history_subgroup_labels
        ]
        if not history or any(not labels for labels in history):
            raise ValueError("query_history_subgroup_labels must contain non-empty rounds")
        history.append(current_labels)
        drift = sum(
            _total_variation(left, right) for left, right in zip(history, history[1:], strict=False)
        )
    elif historical_subgroup_labels is not None:
        if subgroup_labels is None:
            raise ValueError("subgroup_labels are required with historical_subgroup_labels")
        historical_labels = _labels(historical_subgroup_labels, "historical_subgroup_labels")
        if not historical_labels:
            raise ValueError("historical_subgroup_labels must not be empty")
        drift = _total_variation(current_labels, historical_labels)
    elif historical_observed is not None:
        prior = np.asarray(historical_observed)
        if prior.ndim != 1 or prior.size == 0 or not np.all(np.isin(prior, [0, 1, False, True])):
            raise ValueError("historical_observed must be a non-empty binary vector")
        drift = abs(observed_rate - float(prior.astype(np.bool_).mean()))
    else:
        drift = 0.0

    weight_p99 = float(np.quantile(weights[observed], 0.99)) if observed.any() else 0.0
    ess_ratio = ess / n
    if not np.all(np.isfinite([weight_p99, ess, ess_ratio, observed_rate, drift])):
        raise NonFiniteNumericsError("diagnostic summary contains non-finite values")
    has_small_cell = min_count < min_cell_count
    return IdentifiabilityDiagnostics(
        n_eligible=n,
        n_observed=observed_count,
        observed_rate=observed_rate,
        missing_rate=1.0 - observed_rate,
        min_propensity=float(propensity.min()),
        effective_sample_size=ess,
        ess_ratio=ess_ratio,
        max_weight=float(weights.max(initial=0.0)),
        weight_p99=weight_p99,
        min_subgroup_count=None if has_small_cell else int(min_count),
        has_small_cell=has_small_cell,
        cumulative_drift=float(drift),
    )


__all__ = [
    "GovernanceThresholds",
    "IdentifiabilityDiagnostics",
    "NonFiniteNumericsError",
    "compute_identifiability_diagnostics",
]
