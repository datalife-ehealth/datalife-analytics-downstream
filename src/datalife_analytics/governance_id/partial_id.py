"""Partial-identification bounds for bounded outcomes and audited missingness."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import linprog

from .regimes import RegimeM0Data, RegimeM1Data, RegimeM2Data, RegimeM3Data

_RegimeData = RegimeM0Data | RegimeM1Data | RegimeM2Data | RegimeM3Data


class PartialIdentificationError(ValueError):
    """Raised when a requested bound cannot be constructed from its inputs."""


@dataclass(frozen=True, slots=True)
class PartialIdResult:
    """Identified interval and solver metadata; infeasible endpoints are ``None``."""

    lower: float | None
    upper: float | None
    width: float | None
    regime: Literal["M0", "M1", "M2", "M3"]
    is_informative: bool
    misclassification_adjusted: bool
    solver_status: str


def _probability_rate(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise PartialIdentificationError(f"{name} must be a finite probability")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise PartialIdentificationError(f"{name} must be a finite probability") from exc
    if not np.isfinite(result) or not 0.0 <= result <= 1.0:
        raise PartialIdentificationError(f"{name} must be in [0, 1]")
    return result


def _class_bounds(
    value: ArrayLike | None, name: str, class_count: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    if value is None:
        return None
    try:
        bounds = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise PartialIdentificationError(f"{name} must be numeric bounds") from exc
    if bounds.shape == (2,):
        bounds = np.broadcast_to(bounds, (class_count, 2)).copy()
    if (
        bounds.shape != (class_count, 2)
        or not np.all(np.isfinite(bounds))
        or np.any((bounds < 0.0) | (bounds > 1.0))
        or np.any(bounds[:, 0] > bounds[:, 1])
    ):
        raise PartialIdentificationError(
            f"{name} must be a pair or a (n_reasons, 2) array of ordered probabilities"
        )
    return bounds[:, 0], bounds[:, 1]


def _stratum_reason_bounds(
    value: ArrayLike,
    *,
    stratum_count: int,
    reason_count: int,
    global_lower: NDArray[np.float64],
    global_upper: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    try:
        bounds = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise PartialIdentificationError("stratum_reason_risk_bounds must be numeric") from exc
    if (
        bounds.shape != (stratum_count, reason_count, 2)
        or not np.all(np.isfinite(bounds))
        or np.any((bounds < 0.0) | (bounds > 1.0))
        or np.any(bounds[:, :, 0] > bounds[:, :, 1])
        or np.any(bounds[:, :, 0] < global_lower[None, :] - 1e-12)
        or np.any(bounds[:, :, 1] > global_upper[None, :] + 1e-12)
    ):
        raise PartialIdentificationError(
            "stratum_reason_risk_bounds must be ordered (n_strata, n_reasons, 2) "
            "restrictions within the global reason-specific bounds"
        )
    return bounds[:, :, 0], bounds[:, :, 1]


def _result(
    lower: float,
    upper: float,
    *,
    regime: Literal["M0", "M1", "M2", "M3"],
    missing_rate: float,
    misclassification_adjusted: bool,
    solver_status: str,
) -> PartialIdResult:
    lower = float(np.clip(lower, 0.0, 1.0))
    upper = float(np.clip(upper, lower, 1.0))
    width = upper - lower
    return PartialIdResult(
        lower=lower,
        upper=upper,
        width=width,
        regime=regime,
        is_informative=width < missing_rate - 1e-9,
        misclassification_adjusted=misclassification_adjusted,
        solver_status=solver_status,
    )


def _failed_result(
    regime: Literal["M2", "M3"], *, status: str, misclassification_adjusted: bool
) -> PartialIdResult:
    return PartialIdResult(
        lower=None,
        upper=None,
        width=None,
        regime=regime,
        is_informative=False,
        misclassification_adjusted=misclassification_adjusted,
        solver_status=status,
    )


def compute_partial_identification_bounds(
    data: _RegimeData,
    *,
    observed_rate: float | None = None,
    total_n: int | None = None,
    sensitivity_bounds: ArrayLike | None = None,
    specificity_bounds: ArrayLike | None = None,
    stratum_reason_shares: ArrayLike | None = None,
    stratum_reason_risk_bounds: ArrayLike | None = None,
) -> PartialIdResult:
    """Compute Manski or linear-program bounds on full-cohort mean risk.

    ``RegimeM1Data.q`` is the observed rate in the repository's existing API, so
    its missing rate is ``1 - q``. M0 has no cohort-size field; callers must supply
    its observed rate (and may additionally supply ``total_n`` for consistency).

    Misclassification is represented by a flow matrix from latent to logged
    reasons. Sensitivity/specificity intervals, the cohort-level ``epsilon`` cap,
    and optional per-class accuracy lower bounds become linear constraints.
    For M3, released stratum margins constrain missing mass in each authorized
    covariate stratum; ``stratum_reason_shares`` may add reason-by-stratum margins.
    Optional ``stratum_reason_risk_bounds`` provide tighter outcome-risk envelopes
    with shape ``(n_strata, n_reasons, 2)``. Without these stratum-specific outcome
    assumptions, M3 margins only enforce consistency and the full-cohort interval
    has the same width as M2.
    """
    if not isinstance(data, (RegimeM0Data, RegimeM1Data)):
        raise TypeError("data must be a RegimeM0Data, RegimeM1Data, RegimeM2Data, or RegimeM3Data")

    if isinstance(data, RegimeM0Data) and not isinstance(data, RegimeM1Data):
        if observed_rate is None:
            raise PartialIdentificationError("M0 bounds require observed_rate")
        obs_rate = _probability_rate(observed_rate, "observed_rate")
        observed_n = int(data.observed_losses.size)
        if total_n is not None:
            if isinstance(total_n, bool) or not isinstance(total_n, (int, np.integer)):
                raise PartialIdentificationError("total_n must be a positive integer")
            if (
                total_n <= 0
                or observed_n > total_n
                or not np.isclose(observed_n / total_n, obs_rate, rtol=1e-9, atol=1e-12)
            ):
                raise PartialIdentificationError("total_n does not reproduce observed_rate")
        elif (observed_n == 0 and obs_rate > 0.0) or (observed_n > 0 and obs_rate == 0.0):
            raise PartialIdentificationError(
                "observed_losses and observed_rate are inconsistent without total_n"
            )
        if sensitivity_bounds is not None or specificity_bounds is not None:
            raise PartialIdentificationError("M0 has no missing-reason labels to adjust")
        if stratum_reason_risk_bounds is not None:
            raise PartialIdentificationError("M0 has no stratum-specific reason-risk bounds")
        mean_observed = float(data.observed_losses.mean()) if observed_n else 0.0
        lower = obs_rate * mean_observed
        missing_rate = 1.0 - obs_rate
        return _result(
            lower,
            lower + missing_rate,
            regime="M0",
            missing_rate=missing_rate,
            misclassification_adjusted=False,
            solver_status="closed_form",
        )

    if not isinstance(data, RegimeM1Data):
        raise TypeError("data must be a supported regime data class")
    if stratum_reason_risk_bounds is not None and not isinstance(data, RegimeM3Data):
        raise PartialIdentificationError("stratum_reason_risk_bounds require M3 data")
    if isinstance(data, RegimeM3Data):
        regime: Literal["M2", "M3"] = "M3"
    elif isinstance(data, RegimeM2Data):
        regime = "M2"
    else:
        regime = "M2"
        lower = data.q * data.a
        missing_rate = 1.0 - data.q
        return _result(
            lower,
            lower + missing_rate,
            regime="M1",
            missing_rate=missing_rate,
            misclassification_adjusted=False,
            solver_status="closed_form",
        )

    if (sensitivity_bounds is None) != (specificity_bounds is None):
        raise PartialIdentificationError(
            "sensitivity_bounds and specificity_bounds must be supplied together"
        )
    category_count = len(data.reason_names)
    sensitivity = _class_bounds(sensitivity_bounds, "sensitivity_bounds", category_count)
    specificity = _class_bounds(specificity_bounds, "specificity_bounds", category_count)
    accuracy_lower = (
        np.asarray(data.class_acc_lower, dtype=np.float64)
        if data.class_acc_lower is not None
        else None
    )
    robust_labels = bool(
        sensitivity is not None
        or specificity is not None
        or data.epsilon > 0.0
        or (accuracy_lower is not None and np.any(accuracy_lower < 1.0))
    )

    if regime == "M3" and data.stratum_weights is not None:
        weights = np.asarray(data.stratum_weights, dtype=np.float64)
        observation_rates = np.asarray(data.stratum_obs_rates, dtype=np.float64)
        stratum_missing = weights * (1.0 - observation_rates)
    else:
        weights = np.array([1.0], dtype=np.float64)
        stratum_missing = np.array([1.0 - data.q], dtype=np.float64)
    stratum_count = int(stratum_missing.size)
    missing_rate = float(1.0 - data.q)
    if not np.isclose(stratum_missing.sum(), missing_rate, rtol=1e-9, atol=1e-9):
        raise PartialIdentificationError("stratum margins do not reproduce the missing rate")

    stratum_risk_bounds: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None
    if stratum_reason_risk_bounds is not None:
        stratum_risk_bounds = _stratum_reason_bounds(
            stratum_reason_risk_bounds,
            stratum_count=stratum_count,
            reason_count=category_count,
            global_lower=np.asarray(data.a_k, dtype=np.float64),
            global_upper=np.asarray(data.b_k, dtype=np.float64),
        )

    reason_strata: NDArray[np.float64] | None = None
    if stratum_reason_shares is not None:
        try:
            reason_strata = np.asarray(stratum_reason_shares, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise PartialIdentificationError("stratum_reason_shares must be numeric") from exc
        if (
            reason_strata.shape != (stratum_count, category_count)
            or not np.all(np.isfinite(reason_strata))
            or np.any(reason_strata < 0.0)
            or not np.allclose(reason_strata.sum(axis=1), stratum_missing, atol=1e-9, rtol=1e-9)
        ):
            raise PartialIdentificationError(
                "stratum_reason_shares must match strata and sum to each stratum's missing mass"
            )

    p_size = stratum_count * category_count
    r_offset = p_size
    f_offset = 2 * p_size
    variable_count = 2 * p_size + (
        stratum_count * category_count * category_count if robust_labels else 0
    )

    def p_index(stratum: int, reason: int) -> int:
        return stratum * category_count + reason

    def r_index(stratum: int, reason: int) -> int:
        return r_offset + p_index(stratum, reason)

    def f_index(stratum: int, true_reason: int, logged_reason: int) -> int:
        return f_offset + (stratum * category_count + true_reason) * category_count + logged_reason

    equalities: list[NDArray[np.float64]] = []
    equality_rhs: list[float] = []
    inequalities: list[NDArray[np.float64]] = []
    inequality_rhs: list[float] = []

    def add_eq(entries: list[tuple[int, float]], rhs: float) -> None:
        row = np.zeros(variable_count, dtype=np.float64)
        for index, coefficient in entries:
            row[index] += coefficient
        equalities.append(row)
        equality_rhs.append(float(rhs))

    def add_ub(entries: list[tuple[int, float]], rhs: float = 0.0) -> None:
        row = np.zeros(variable_count, dtype=np.float64)
        for index, coefficient in entries:
            row[index] += coefficient
        inequalities.append(row)
        inequality_rhs.append(float(rhs))

    for stratum, mass in enumerate(stratum_missing):
        add_eq([(p_index(stratum, reason), 1.0) for reason in range(category_count)], mass)

    if reason_strata is not None:
        for stratum in range(stratum_count):
            for reason in range(category_count):
                add_eq([(p_index(stratum, reason), 1.0)], reason_strata[stratum, reason])

    if robust_labels:
        assert sensitivity is not None or specificity is not None or data.epsilon >= 0.0
        for stratum in range(stratum_count):
            for true_reason in range(category_count):
                add_eq(
                    [
                        (f_index(stratum, true_reason, logged_reason), 1.0)
                        for logged_reason in range(category_count)
                    ]
                    + [(p_index(stratum, true_reason), -1.0)],
                    0.0,
                )
        for logged_reason in range(category_count):
            add_eq(
                [
                    (f_index(stratum, true_reason, logged_reason), 1.0)
                    for stratum in range(stratum_count)
                    for true_reason in range(category_count)
                ],
                data.tilde_p[logged_reason],
            )
        off_diagonal = [
            (f_index(stratum, true_reason, logged_reason), 1.0)
            for stratum in range(stratum_count)
            for true_reason in range(category_count)
            for logged_reason in range(category_count)
            if true_reason != logged_reason
        ]
        if data.epsilon > 0.0:
            add_ub(off_diagonal, data.epsilon)

        for reason in range(category_count):
            true_mass = [(p_index(s, reason), 1.0) for s in range(stratum_count)]
            diagonal = [(f_index(s, reason, reason), 1.0) for s in range(stratum_count)]
            if sensitivity is not None:
                add_ub(
                    [(index, sensitivity[0][reason]) for index, _ in true_mass]
                    + [(index, -1.0) for index, _ in diagonal]
                )
                add_ub(
                    [(index, 1.0) for index, _ in diagonal]
                    + [(index, -sensitivity[1][reason]) for index, _ in true_mass]
                )
            if specificity is not None:
                total_missing = [
                    (p_index(s, k), 1.0)
                    for s in range(stratum_count)
                    for k in range(category_count)
                ]
                true_negative = [
                    (f_index(s, true_k, logged_k), 1.0)
                    for s in range(stratum_count)
                    for true_k in range(category_count)
                    for logged_k in range(category_count)
                    if true_k != reason and logged_k != reason
                ]
                add_ub(
                    [(index, specificity[0][reason]) for index, _ in total_missing]
                    + [(index, -specificity[0][reason]) for index, _ in true_mass]
                    + [(index, -1.0) for index, _ in true_negative]
                )
                add_ub(
                    [(index, 1.0) for index, _ in true_negative]
                    + [(index, -specificity[1][reason]) for index, _ in total_missing]
                    + [(index, specificity[1][reason]) for index, _ in true_mass]
                )
            if accuracy_lower is not None:
                correct = diagonal + [
                    (f_index(s, true_k, logged_k), 1.0)
                    for s in range(stratum_count)
                    for true_k in range(category_count)
                    for logged_k in range(category_count)
                    if true_k != reason and logged_k != reason
                ]
                add_ub(
                    [(index, -1.0) for index, _ in correct]
                    + [(index, accuracy_lower[reason]) for index, _ in total_missing]
                )
    else:
        for reason in range(category_count):
            add_eq(
                [(p_index(stratum, reason), 1.0) for stratum in range(stratum_count)],
                data.tilde_p[reason],
            )

    for stratum in range(stratum_count):
        for reason in range(category_count):
            if stratum_risk_bounds is None:
                lower_risk = float(data.a_k[reason])
                upper_risk = float(data.b_k[reason])
            else:
                lower_risk = float(stratum_risk_bounds[0][stratum, reason])
                upper_risk = float(stratum_risk_bounds[1][stratum, reason])
            add_ub([(p_index(stratum, reason), lower_risk), (r_index(stratum, reason), -1.0)])
            add_ub([(r_index(stratum, reason), 1.0), (p_index(stratum, reason), -upper_risk)])

    objective = np.zeros(variable_count, dtype=np.float64)
    objective[r_offset:f_offset] = 1.0
    base_risk = data.q * data.a
    matrix_eq = np.vstack(equalities) if equalities else None
    vector_eq = np.asarray(equality_rhs, dtype=np.float64) if equality_rhs else None
    matrix_ub = np.vstack(inequalities) if inequalities else None
    vector_ub = np.asarray(inequality_rhs, dtype=np.float64) if inequality_rhs else None
    low = linprog(
        objective,
        A_ub=matrix_ub,
        b_ub=vector_ub,
        A_eq=matrix_eq,
        b_eq=vector_eq,
        bounds=(0.0, None),
        method="highs",
    )
    high = linprog(
        -objective,
        A_ub=matrix_ub,
        b_ub=vector_ub,
        A_eq=matrix_eq,
        b_eq=vector_eq,
        bounds=(0.0, None),
        method="highs",
    )
    if not low.success or not high.success:
        status = "infeasible" if low.status == 2 or high.status == 2 else "solver_error"
        return _failed_result(regime, status=status, misclassification_adjusted=robust_labels)

    lower = base_risk + float(low.fun)
    upper = base_risk - float(high.fun)
    return _result(
        lower,
        upper,
        regime=regime,
        missing_rate=missing_rate,
        misclassification_adjusted=robust_labels,
        solver_status="optimal",
    )


__all__ = [
    "PartialIdResult",
    "PartialIdentificationError",
    "compute_partial_identification_bounds",
]
