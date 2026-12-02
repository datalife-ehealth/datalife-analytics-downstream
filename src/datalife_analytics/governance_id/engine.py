"""Fail-closed three-mode governance and statistical inference orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from .aipw import AIPWMeanResult, compute_aipw_mean
from .diagnostics import (
    GovernanceThresholds,
    IdentifiabilityDiagnostics,
    NonFiniteNumericsError,
    compute_identifiability_diagnostics,
)
from .partial_id import PartialIdResult, compute_partial_identification_bounds
from .regimes import RegimeM0Data, RegimeM1Data, RegimeM2Data, RegimeM3Data
from .slice_contract import GovernedSliceError, validate_governed_slice

InferenceMode = Literal["CORRECT", "BOUND", "ABSTAIN"]
RegimeName = Literal["M0", "M1", "M2", "M3"]
_REGIME_RANK = {"M0": 0, "M1": 1, "M2": 2, "M3": 3}


@dataclass(frozen=True, slots=True)
class GovernedInferenceResult:
    """Certified point estimate, partial interval, or explicit abstention."""

    mode: InferenceMode
    point_estimate: float | None
    ci_lower: float | None
    ci_upper: float | None
    bound_lower: float | None
    bound_upper: float | None
    abstain_reasons: tuple[str, ...]
    diagnostics: IdentifiabilityDiagnostics | None
    suppressed_subgroups: tuple[str, ...]
    audit_record: dict[str, Any]


def _regime_name(data: object) -> RegimeName | None:
    if isinstance(data, RegimeM3Data):
        return "M3"
    if isinstance(data, RegimeM2Data):
        return "M2"
    if isinstance(data, RegimeM1Data):
        return "M1"
    if isinstance(data, RegimeM0Data):
        return "M0"
    return None


def _suppressed_labels(labels: ArrayLike | None, minimum: int) -> tuple[str, ...]:
    if labels is None:
        return ()
    counts: dict[str, int] = {}
    for value in np.asarray(labels, dtype=object).tolist():
        key = "<missing>" if value is None else str(value)
        counts[key] = counts.get(key, 0) + 1
    return tuple(
        f"suppressed_subgroup_{index}"
        for index, _ in enumerate(
            sorted(key for key, count in counts.items() if count < minimum), start=1
        )
    )


def _audit(
    mode: InferenceMode,
    reasons: tuple[str, ...],
    *,
    approved_regime: str,
    required_regime: str,
    diagnostics: IdentifiabilityDiagnostics | None,
    ledger_error: float | None,
    solver_status: str | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "mode": mode,
        "reason_codes": reasons,
        "approved_regime": approved_regime,
        "required_regime": required_regime,
        "ledger_error_rate": ledger_error,
    }
    if mode == "CORRECT":
        record["assumption"] = "conditional exchangeability (MAR)"
    if diagnostics is not None:
        record.update(
            {
                "n_eligible": diagnostics.n_eligible,
                "n_observed": diagnostics.n_observed,
                "observed_rate": diagnostics.observed_rate,
                "ess_ratio": diagnostics.ess_ratio,
                "cumulative_drift": diagnostics.cumulative_drift,
            }
        )
    if solver_status is not None:
        record["solver_status"] = solver_status
    return record


def _result(
    mode: InferenceMode,
    *,
    approved_regime: str,
    required_regime: str,
    diagnostics: IdentifiabilityDiagnostics | None = None,
    reasons: tuple[str, ...] = (),
    suppressed: tuple[str, ...] = (),
    ledger_error: float | None = None,
    point: float | None = None,
    ci: tuple[float, float] | None = None,
    bound: tuple[float, float] | None = None,
    solver_status: str | None = None,
) -> GovernedInferenceResult:
    return GovernedInferenceResult(
        mode=mode,
        point_estimate=point,
        ci_lower=ci[0] if ci is not None else None,
        ci_upper=ci[1] if ci is not None else None,
        bound_lower=bound[0] if bound is not None else None,
        bound_upper=bound[1] if bound is not None else None,
        abstain_reasons=reasons,
        diagnostics=diagnostics,
        suppressed_subgroups=suppressed,
        audit_record=_audit(
            mode,
            reasons,
            approved_regime=approved_regime,
            required_regime=required_regime,
            diagnostics=diagnostics,
            ledger_error=ledger_error,
            solver_status=solver_status,
        ),
    )


def _quartile_labels(features: np.ndarray) -> NDArray[np.int64]:
    if features.ndim != 2 or features.shape[1] == 0:
        return np.zeros(features.shape[0], dtype=np.int64)
    edges = np.quantile(features[:, 0], [0.25, 0.5, 0.75])
    return np.digitize(features[:, 0], edges, right=True).astype(np.int64)


def _diagnostic_data(data: object, n: int, observed_n: int) -> RegimeM1Data | None:
    if isinstance(data, RegimeM1Data):
        return data
    if isinstance(data, RegimeM0Data) and observed_n <= n:
        rate = observed_n / n
        losses = np.asarray(data.observed_losses, dtype=np.float64)
        return RegimeM1Data(
            observed_losses=losses,
            total_n=n,
            q=rate,
            a=float(losses.mean()) if losses.size else 0.0,
        )
    return None


def run_governed_inference(
    data: RegimeM0Data | RegimeM1Data | RegimeM2Data | RegimeM3Data,
    *,
    slice_df: pd.DataFrame | None,
    covariate_cols: list[str] | tuple[str, ...],
    query_time: datetime | str | np.datetime64 | pd.Timestamp | None = None,
    approved_regime: RegimeName = "M3",
    required_regime: RegimeName | None = None,
    ignorability_assumed: bool = False,
    propensity_scores: ArrayLike | None = None,
    subgroup_labels: ArrayLike | None = None,
    historical_subgroup_labels: ArrayLike | None = None,
    query_history_subgroup_labels: tuple[ArrayLike, ...] | None = None,
    historical_observed: ArrayLike | None = None,
    ledger_error: float = 0.0,
    thresholds: GovernanceThresholds | None = None,
    sensitivity_bounds: ArrayLike | None = None,
    specificity_bounds: ArrayLike | None = None,
    stratum_reason_shares: ArrayLike | None = None,
    stratum_reason_risk_bounds: ArrayLike | None = None,
    random_state: int = 0,
    n_splits: int = 5,
) -> GovernedInferenceResult:
    """Apply authorization, temporal contract, disclosure, and identification gates.

    The function intentionally requires a governed slice and query time. In contrast
    to a raw estimator, a missing or invalid contract returns an ``ABSTAIN`` result
    with a coded reason and no statistical output.
    """
    if not isinstance(thresholds, (GovernanceThresholds, type(None))):
        raise TypeError("thresholds must be GovernanceThresholds")
    selected_thresholds = thresholds or GovernanceThresholds()
    data_regime = _regime_name(data)
    if data_regime is None:
        raise TypeError("data must be a supported governance regime data class")
    required = required_regime or ("M3" if ignorability_assumed else data_regime)
    if approved_regime not in _REGIME_RANK or required not in _REGIME_RANK:
        raise ValueError("approved_regime and required_regime must be M0, M1, M2, or M3")

    if _REGIME_RANK[approved_regime] < _REGIME_RANK[required]:
        return _result(
            "ABSTAIN",
            approved_regime=approved_regime,
            required_regime=required,
            reasons=("INSUFFICIENT_AUTHORIZATION",),
        )
    if _REGIME_RANK[data_regime] > _REGIME_RANK[approved_regime]:
        return _result(
            "ABSTAIN",
            approved_regime=approved_regime,
            required_regime=required,
            reasons=("DATA_EXCEEDS_APPROVED_REGIME",),
        )
    if _REGIME_RANK[data_regime] < _REGIME_RANK[required]:
        return _result(
            "ABSTAIN",
            approved_regime=approved_regime,
            required_regime=required,
            reasons=("INSUFFICIENT_RELEASED_DATA",),
        )
    if query_time is None:
        return _result(
            "ABSTAIN",
            approved_regime=approved_regime,
            required_regime=required,
            reasons=("QUERY_TIME_MISSING",),
        )
    if slice_df is None:
        return _result(
            "ABSTAIN",
            approved_regime=approved_regime,
            required_regime=required,
            reasons=("GOVERNED_SLICE_MISSING",),
        )
    try:
        validate_governed_slice(slice_df, covariate_cols, query_time=query_time)
    except GovernedSliceError as exc:
        message = str(exc)
        if message.startswith("query_time"):
            reason = "QUERY_TIME_INVALID"
        elif "strictly before query_time" in message:
            reason = "QUERY_TIME_OUT_OF_BOUNDS"
        else:
            reason = "SLICE_CONTRACT_INVALID"
        return _result(
            "ABSTAIN",
            approved_regime=approved_regime,
            required_regime=required,
            reasons=(reason,),
        )

    eligible_n = int(len(slice_df))
    observed_n = int(slice_df["value"].notna().sum())
    if isinstance(data, RegimeM0Data):
        data_n = eligible_n
        data_observed_n = int(data.observed_losses.size)
    else:
        data_n = data.total_n
        data_observed_n = int(data.observed_losses.size)
    if data_n != eligible_n or data_observed_n != observed_n:
        return _result(
            "ABSTAIN",
            approved_regime=approved_regime,
            required_regime=required,
            reasons=("REGIME_SLICE_MISMATCH",),
        )
    if isinstance(data, RegimeM3Data) and not np.array_equal(
        np.asarray(data.R, dtype=np.bool_), slice_df["value"].notna().to_numpy(dtype=np.bool_)
    ):
        return _result(
            "ABSTAIN",
            approved_regime=approved_regime,
            required_regime=required,
            reasons=("REGIME_SLICE_MISMATCH",),
        )
    try:
        slice_observed = pd.to_numeric(slice_df["value"], errors="coerce").to_numpy(
            dtype=np.float64, na_value=np.nan
        )
        if not np.array_equal(slice_observed[~np.isnan(slice_observed)], data.observed_losses):
            raise ValueError("observed outcome values differ")
        if isinstance(data, RegimeM3Data):
            covariates = (
                slice_df.loc[:, list(covariate_cols)]
                .apply(pd.to_numeric, errors="raise")
                .to_numpy(dtype=np.float64, na_value=np.nan)
            )
            if not np.array_equal(covariates, np.asarray(data.H, dtype=np.float64)):
                raise ValueError("baseline covariates differ")
    except (KeyError, TypeError, ValueError):
        return _result(
            "ABSTAIN",
            approved_regime=approved_regime,
            required_regime=required,
            reasons=("REGIME_SLICE_MISMATCH",),
        )

    if isinstance(data, RegimeM3Data) and subgroup_labels is None:
        subgroup_labels = _quartile_labels(np.asarray(data.H, dtype=np.float64))
    diagnostic_data = _diagnostic_data(data, eligible_n, observed_n)
    if diagnostic_data is None:
        return _result(
            "ABSTAIN",
            approved_regime=approved_regime,
            required_regime=required,
            reasons=("DIAGNOSTICS_UNAVAILABLE",),
        )
    try:
        diagnostics = compute_identifiability_diagnostics(
            diagnostic_data,
            propensity_scores=propensity_scores,
            subgroup_labels=subgroup_labels,
            historical_subgroup_labels=historical_subgroup_labels,
            query_history_subgroup_labels=query_history_subgroup_labels,
            historical_observed=historical_observed,
            min_cell_count=selected_thresholds.min_cell_count,
        )
    except NonFiniteNumericsError:
        return _result(
            "ABSTAIN",
            approved_regime=approved_regime,
            required_regime=required,
            reasons=("NON_FINITE_NUMERICS",),
        )
    except (TypeError, ValueError):
        return _result(
            "ABSTAIN",
            approved_regime=approved_regime,
            required_regime=required,
            reasons=("DIAGNOSTICS_INVALID",),
        )

    suppressed = _suppressed_labels(subgroup_labels, selected_thresholds.min_cell_count)
    reasons: list[str] = []
    if diagnostics.has_small_cell:
        reasons.append("SMALL_CELL_SUPPRESSION")
    if diagnostics.cumulative_drift > selected_thresholds.max_cumulative_drift:
        reasons.append("CUMULATIVE_DRIFT_THRESHOLD")
    try:
        ledger_rate = float(ledger_error)
    except (TypeError, ValueError):
        ledger_rate = float("nan")
    if not np.isfinite(ledger_rate) or not 0.0 <= ledger_rate <= 1.0:
        reasons.append("INVALID_LEDGER_ERROR_RATE")
        ledger_value: float | None = None
    else:
        ledger_value = ledger_rate
        if ledger_rate > selected_thresholds.max_ledger_error:
            reasons.append("LEDGER_ERROR_THRESHOLD")
    if reasons:
        return _result(
            "ABSTAIN",
            approved_regime=approved_regime,
            required_regime=required,
            diagnostics=diagnostics,
            reasons=tuple(reasons),
            suppressed=suppressed,
            ledger_error=ledger_value,
        )

    should_use_aipw = (
        ignorability_assumed
        and isinstance(data, RegimeM3Data)
        and diagnostics.min_propensity >= selected_thresholds.min_positivity
        and diagnostics.ess_ratio >= selected_thresholds.min_ess_ratio
    )
    aipw_result: AIPWMeanResult | None = None
    if should_use_aipw and isinstance(data, RegimeM3Data):
        try:
            aipw_result = compute_aipw_mean(data, n_splits=n_splits, random_state=random_state)
        except (ValueError, np.linalg.LinAlgError):
            aipw_result = None
        if aipw_result is not None:
            return _result(
                "CORRECT",
                approved_regime=approved_regime,
                required_regime=required,
                diagnostics=diagnostics,
                ledger_error=ledger_value,
                point=aipw_result.estimate,
                ci=(aipw_result.ci_lower, aipw_result.ci_upper),
            )

    if not ignorability_assumed:
        reasons_for_bound = ("NONIGNORABLE_MISSINGNESS",)
    else:
        reasons_for_bound = ("LOW_POSITIVITY_OR_ESS",)
    try:
        if isinstance(data, RegimeM0Data):
            bound: PartialIdResult = compute_partial_identification_bounds(
                data,
                observed_rate=observed_n / eligible_n,
                total_n=eligible_n,
            )
        else:
            bound = compute_partial_identification_bounds(
                data,
                sensitivity_bounds=sensitivity_bounds,
                specificity_bounds=specificity_bounds,
                stratum_reason_shares=stratum_reason_shares,
                stratum_reason_risk_bounds=stratum_reason_risk_bounds,
            )
    except (TypeError, ValueError):
        return _result(
            "ABSTAIN",
            approved_regime=approved_regime,
            required_regime=required,
            diagnostics=diagnostics,
            reasons=("BOUND_INPUT_INVALID",),
            suppressed=suppressed,
            ledger_error=ledger_value,
        )
    if bound.solver_status != "optimal" and bound.solver_status != "closed_form":
        return _result(
            "ABSTAIN",
            approved_regime=approved_regime,
            required_regime=required,
            diagnostics=diagnostics,
            reasons=("BOUND_INFEASIBLE",),
            suppressed=suppressed,
            ledger_error=ledger_value,
            solver_status=bound.solver_status,
        )
    if bound.lower is None or bound.upper is None or bound.width is None:
        return _result(
            "ABSTAIN",
            approved_regime=approved_regime,
            required_regime=required,
            diagnostics=diagnostics,
            reasons=("BOUND_INFEASIBLE",),
            suppressed=suppressed,
            ledger_error=ledger_value,
            solver_status=bound.solver_status,
        )
    if bound.width > selected_thresholds.max_bound_width:
        return _result(
            "ABSTAIN",
            approved_regime=approved_regime,
            required_regime=required,
            diagnostics=diagnostics,
            reasons=("BOUND_TOO_WIDE",),
            suppressed=suppressed,
            ledger_error=ledger_value,
            solver_status=bound.solver_status,
        )
    return _result(
        "BOUND",
        approved_regime=approved_regime,
        required_regime=required,
        diagnostics=diagnostics,
        reasons=reasons_for_bound,
        ledger_error=ledger_value,
        bound=(bound.lower, bound.upper),
        solver_status=bound.solver_status,
    )


__all__ = ["GovernedInferenceResult", "InferenceMode", "run_governed_inference"]
