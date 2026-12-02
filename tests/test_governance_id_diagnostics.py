"""Overlap, weighting, small-cell, and drift diagnostics tests."""

from __future__ import annotations

import numpy as np
import pytest

from datalife_analytics.governance_id import (
    GovernanceThresholds,
    RegimeM3Data,
    compute_identifiability_diagnostics,
)


def _m3() -> RegimeM3Data:
    observed = np.array([True, True, False, False])
    losses = np.array([0.2, 0.8])
    return RegimeM3Data(
        observed_losses=losses,
        total_n=4,
        q=0.5,
        a=0.5,
        reason_names=("not_resulted",),
        tilde_p=np.array([0.5]),
        m_k=np.array([0.5]),
        delta_k=np.array([0.1]),
        H=np.arange(4.0)[:, None],
        R=observed,
    )


def test_thresholds_defaults_are_frozen_and_customizable():
    thresholds = GovernanceThresholds(min_cell_count=4, max_ledger_error=0.1)

    assert thresholds.min_positivity == 0.05
    assert thresholds.min_ess_ratio == 0.25
    assert thresholds.min_cell_count == 4
    assert thresholds.max_ledger_error == 0.1
    with pytest.raises(AttributeError):
        thresholds.min_cell_count = 3  # type: ignore[misc]
    with pytest.raises(ValueError, match="min_positivity"):
        GovernanceThresholds(min_positivity=1.1)


def test_diagnostics_report_rates_weights_cells_and_distribution_drift():
    result = compute_identifiability_diagnostics(
        _m3(),
        propensity_scores=np.array([0.5, 0.5, 0.5, 0.5]),
        subgroup_labels=np.array(["a", "a", "b", "b"]),
        historical_subgroup_labels=np.array(["a", "b", "b", "b"]),
        min_cell_count=2,
    )

    assert result.n_eligible == 4
    assert result.n_observed == 2
    assert result.observed_rate == pytest.approx(0.5)
    assert result.missing_rate == pytest.approx(0.5)
    assert result.min_propensity == pytest.approx(0.5)
    assert result.effective_sample_size == pytest.approx(2.0)
    assert result.ess_ratio == pytest.approx(0.5)
    assert result.max_weight == pytest.approx(2.0)
    assert result.weight_p99 == pytest.approx(2.0)
    assert result.min_subgroup_count == 2
    assert not result.has_small_cell
    assert result.cumulative_drift == pytest.approx(0.25)


def test_diagnostics_validate_propensities_and_history():
    with pytest.raises(ValueError, match="propensity_scores"):
        compute_identifiability_diagnostics(_m3(), propensity_scores=np.zeros(4))
    with pytest.raises(ValueError, match="historical_subgroup_labels"):
        compute_identifiability_diagnostics(_m3(), historical_subgroup_labels=np.array(["a", "b"]))
