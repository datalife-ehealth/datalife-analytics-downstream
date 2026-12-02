"""Governed-slice validation and deterministic regime-adapter invariants."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from datalife_analytics.governance_id import (
    GovernedSliceError,
    build_regime_views,
    validate_governed_slice,
)


def _slice() -> pd.DataFrame:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    return pd.DataFrame(
        {
            "subject_key": [f"syn-{index:016x}" for index in range(1, 7)],
            "event_time": [start + timedelta(days=index) for index in range(6)],
            "value": [0.1, None, 0.8, None, 0.4, 0.7],
            "missing_reason": [None, "not_resulted", None, "not_resulted", None, None],
            "baseline_score": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        },
        index=[30, 4, 22, 1, 19, 8],
    )


def _views(frame: pd.DataFrame):
    return build_regime_views(
        frame,
        ["baseline_score"],
        reason_names=("not_resulted",),
        tilde_p=np.array([1.0 / 3.0]),
        m_k=np.array([0.5]),
        delta_k=np.array([0.1]),
        epsilon=0.05,
        query_time=datetime(2026, 2, 1, tzinfo=UTC),
    )


def test_adapter_preserves_dataframe_order_across_h_r_and_observed_losses():
    views = _views(_slice())

    np.testing.assert_array_equal(views.m3.H[:, 0], [10, 20, 30, 40, 50, 60])
    np.testing.assert_array_equal(views.m3.R, [True, False, True, False, True, True])
    np.testing.assert_array_equal(views.m3.observed_losses, [0.1, 0.8, 0.4, 0.7])
    assert len(views.m3.observed_losses) == int(views.m3.R.sum())
    assert views.m0.observed_losses.tolist() == views.m3.observed_losses.tolist()


def test_not_resulted_is_the_only_censoring_reason_and_is_derived_as_r_zero():
    views = _views(_slice())

    assert views.m3.R.tolist() == [True, False, True, False, True, True]
    assert views.m3.q == pytest.approx(4.0 / 6.0)
    assert views.m2.tilde_p.tolist() == pytest.approx([2.0 / 6.0])

    bad = _slice()
    bad.loc[4, "missing_reason"] = "capacity"
    with pytest.raises(GovernedSliceError, match="not_resulted"):
        validate_governed_slice(
            bad, ["baseline_score"], query_time=datetime(2026, 2, 1, tzinfo=UTC)
        )

    bad = _slice()
    bad.loc[30, "missing_reason"] = "not_resulted"
    with pytest.raises(GovernedSliceError, match="observed value"):
        validate_governed_slice(
            bad, ["baseline_score"], query_time=datetime(2026, 2, 1, tzinfo=UTC)
        )


def test_slice_contract_requires_query_time_for_temporal_validation():
    frame = _slice()

    with pytest.raises(TypeError):
        validate_governed_slice(frame, ["baseline_score"])  # type: ignore[call-arg]
    with pytest.raises(GovernedSliceError, match="query_time"):
        validate_governed_slice(frame, ["baseline_score"], query_time=None)


def test_slice_contract_preserves_nanosecond_ordering():
    frame = _slice()
    frame["event_time"] = frame["event_time"].astype(object)
    frame.loc[30, "event_time"] = "2026-02-01T00:00:00.000000100Z"
    validate_governed_slice(
        frame,
        ["baseline_score"],
        query_time="2026-02-01T00:00:00.000000900Z",
    )

    frame.loc[30, "event_time"] = "2026-02-01T00:00:00.000000900Z"
    with pytest.raises(GovernedSliceError, match="strictly before query_time"):
        validate_governed_slice(
            frame,
            ["baseline_score"],
            query_time="2026-02-01T00:00:00.000000900Z",
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("pii", "forbidden"),
        ("duplicate", "duplicate subject_key"),
        ("future", "strictly before query_time"),
        ("naive_time", "timezone-aware UTC"),
        ("extra_r", "columns do not match"),
    ],
)
def test_slice_contract_fails_closed(mutation: str, message: str):
    frame = _slice()
    query_time = datetime(2026, 2, 1, tzinfo=UTC)
    if mutation == "pii":
        frame["email"] = "not-in-slice"
    elif mutation == "duplicate":
        frame.loc[4, "subject_key"] = frame.loc[30, "subject_key"]
    elif mutation == "future":
        frame.loc[30, "event_time"] = query_time
    elif mutation == "naive_time":
        frame["event_time"] = frame["event_time"].astype(object)
        frame.loc[30, "event_time"] = datetime(2026, 1, 1)
    elif mutation == "extra_r":
        frame["R"] = True

    with pytest.raises(GovernedSliceError, match=message):
        validate_governed_slice(frame, ["baseline_score"], query_time=query_time)


def test_slice_contract_rejects_unknown_covariates_and_invalid_values():
    frame = _slice()
    with pytest.raises(GovernedSliceError, match="missing required columns or covariates"):
        validate_governed_slice(frame, ["unprovided"], query_time=datetime(2026, 2, 1, tzinfo=UTC))

    frame.loc[30, "value"] = 1.5
    with pytest.raises(GovernedSliceError, match=r"finite and in \[0, 1\]"):
        validate_governed_slice(
            frame, ["baseline_score"], query_time=datetime(2026, 2, 1, tzinfo=UTC)
        )


def test_adapter_rejects_tilde_p_when_reason_share_does_not_match_slice():
    with pytest.raises(GovernedSliceError, match="tilde_p"):
        build_regime_views(
            _slice(),
            ["baseline_score"],
            reason_names=("not_resulted",),
            tilde_p=np.array([0.2]),
            m_k=np.array([0.5]),
            delta_k=np.array([0.1]),
            epsilon=0.05,
            query_time=datetime(2026, 2, 1, tzinfo=UTC),
        )


def test_sensitivity_and_reason_inputs_are_required_explicitly():
    with pytest.raises(TypeError):
        build_regime_views(_slice(), ["baseline_score"])  # type: ignore[call-arg]
