"""Authorization and disclosure gates for governed inference."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from datalife_analytics.governance_id import (
    GovernanceThresholds,
    RegimeM3Data,
    run_governed_inference,
)

_QUERY_TIME = datetime(2026, 2, 1, tzinfo=UTC)


def _inputs(n: int = 120) -> tuple[RegimeM3Data, pd.DataFrame]:
    rng = np.random.default_rng(93)
    features = rng.normal(size=(n, 1))
    observed = np.arange(n) % 4 != 0
    outcomes = (rng.random(n) < 1.0 / (1.0 + np.exp(-0.3 * features[:, 0]))).astype(float)
    losses = outcomes[observed]
    data = RegimeM3Data(
        observed_losses=losses,
        total_n=n,
        q=float(observed.mean()),
        a=float(losses.mean()),
        reason_names=("not_resulted",),
        tilde_p=np.array([float((~observed).mean())]),
        m_k=np.array([0.5]),
        delta_k=np.array([0.2]),
        H=features,
        R=observed,
    )
    frame = pd.DataFrame(
        {
            "subject_key": [f"syn-{index:016x}" for index in range(n)],
            "event_time": [datetime(2026, 1, 1, tzinfo=UTC)] * n,
            "value": [
                float(value) if seen else None
                for value, seen in zip(outcomes, observed, strict=True)
            ],
            "missing_reason": [None if seen else "not_resulted" for seen in observed],
            "feature": features[:, 0],
        }
    )
    return data, frame


def _run(data: RegimeM3Data, frame: pd.DataFrame, **kwargs):
    return run_governed_inference(
        data,
        slice_df=frame,
        covariate_cols=["feature"],
        query_time=_QUERY_TIME,
        **kwargs,
    )


def test_engine_requires_query_time_and_valid_governed_slice():
    data, frame = _inputs()
    missing_time = run_governed_inference(
        data,
        slice_df=frame,
        covariate_cols=["feature"],
        ignorability_assumed=True,
    )
    assert missing_time.mode == "ABSTAIN"
    assert missing_time.abstain_reasons == ("QUERY_TIME_MISSING",)

    frame.loc[0, "event_time"] = _QUERY_TIME
    invalid_slice = _run(data, frame, ignorability_assumed=True)
    assert invalid_slice.mode == "ABSTAIN"
    assert invalid_slice.abstain_reasons == ("QUERY_TIME_OUT_OF_BOUNDS",)


def test_engine_authorization_gate_precedes_estimation():
    data, frame = _inputs()
    result = _run(
        data,
        frame,
        ignorability_assumed=True,
        approved_regime="M0",
        required_regime="M3",
    )

    assert result.mode == "ABSTAIN"
    assert result.abstain_reasons == ("INSUFFICIENT_AUTHORIZATION",)
    assert result.point_estimate is None


def test_engine_rejects_data_above_approved_regime_even_if_required_level_is_low():
    data, frame = _inputs()
    result = _run(
        data,
        frame,
        approved_regime="M0",
        required_regime="M0",
        ignorability_assumed=True,
    )

    assert result.mode == "ABSTAIN"
    assert result.abstain_reasons == ("DATA_EXCEEDS_APPROVED_REGIME",)
    assert result.point_estimate is None
    assert result.bound_lower is None and result.bound_upper is None


def test_engine_rejects_regime_data_that_does_not_match_the_validated_slice():
    data, frame = _inputs()
    mismatched = replace(data, H=data.H + 1.0)
    result = _run(mismatched, frame, ignorability_assumed=True)

    assert result.mode == "ABSTAIN"
    assert result.abstain_reasons == ("REGIME_SLICE_MISMATCH",)


def test_engine_selects_correct_and_bound_modes():
    data, frame = _inputs()
    correct = _run(data, frame, ignorability_assumed=True, random_state=12)
    bound = _run(data, frame, ignorability_assumed=False)

    assert correct.mode == "CORRECT"
    assert correct.ci_lower is not None and correct.ci_upper is not None
    assert correct.audit_record["assumption"] == "conditional exchangeability (MAR)"
    assert bound.mode == "BOUND"
    assert bound.bound_lower is not None and bound.bound_upper is not None
    assert bound.abstain_reasons == ("NONIGNORABLE_MISSINGNESS",)


def test_engine_suppresses_small_cells_and_fails_closed_on_drift_and_ledger_error():
    data, frame = _inputs()
    labels = np.array(["common"] * (len(frame) - 3) + ["small"] * 3)
    small_cell = _run(
        data,
        frame,
        ignorability_assumed=True,
        subgroup_labels=labels,
        thresholds=GovernanceThresholds(min_cell_count=5),
    )
    assert small_cell.mode == "ABSTAIN"
    assert small_cell.abstain_reasons == ("SMALL_CELL_SUPPRESSION",)
    assert len(small_cell.suppressed_subgroups) == 1
    assert small_cell.diagnostics is not None
    assert small_cell.diagnostics.has_small_cell
    assert small_cell.diagnostics.min_subgroup_count is None
    assert small_cell.suppressed_subgroups == ("suppressed_subgroup_1",)
    assert all(
        len(label) < 30 and not all(c in "0123456789abcdef" for c in label)
        for label in small_cell.suppressed_subgroups
    )

    drifted = _run(
        data,
        frame,
        ignorability_assumed=True,
        historical_subgroup_labels=np.array(["prior"] * len(frame)),
    )
    assert drifted.mode == "ABSTAIN"
    assert "CUMULATIVE_DRIFT_THRESHOLD" in drifted.abstain_reasons

    ledger = _run(data, frame, ignorability_assumed=True, ledger_error=0.3)
    assert ledger.mode == "ABSTAIN"
    assert ledger.abstain_reasons == ("LEDGER_ERROR_THRESHOLD",)


def test_extreme_finite_covariates_fail_closed_without_nan_diagnostics():
    data, frame = _inputs()
    extreme_features = np.full_like(data.H, 1e308)
    extreme_data = replace(data, H=extreme_features)
    frame["feature"] = extreme_features[:, 0]

    result = _run(extreme_data, frame, ignorability_assumed=True)

    assert result.mode == "ABSTAIN"
    assert result.abstain_reasons == ("NON_FINITE_NUMERICS",)
    assert result.diagnostics is None
    assert result.point_estimate is None and result.bound_lower is None
