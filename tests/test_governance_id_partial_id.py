"""Closed-form and robust linear-program partial-identification tests."""

from __future__ import annotations

import numpy as np
import pytest

from datalife_analytics.governance_id import (
    PartialIdentificationError,
    RegimeM0Data,
    RegimeM1Data,
    RegimeM2Data,
    RegimeM3Data,
    compute_partial_identification_bounds,
)


def _m2() -> RegimeM2Data:
    return RegimeM2Data(
        observed_losses=np.full(6, 0.5),
        total_n=10,
        q=0.6,
        a=0.5,
        reason_names=("policy", "capacity"),
        tilde_p=np.array([0.2, 0.2]),
        m_k=np.array([0.25, 0.75]),
        delta_k=np.array([0.05, 0.05]),
    )


def test_m0_and_m1_use_manski_closed_form():
    m0 = compute_partial_identification_bounds(
        RegimeM0Data(observed_losses=np.array([0.0, 1.0])),
        observed_rate=0.5,
        total_n=4,
    )
    m1 = compute_partial_identification_bounds(
        RegimeM1Data(observed_losses=np.array([0.0, 1.0]), total_n=4, q=0.5, a=0.5)
    )

    assert (m0.lower, m0.upper, m0.width) == pytest.approx((0.25, 0.75, 0.5))
    assert (m1.lower, m1.upper, m1.width) == pytest.approx((0.25, 0.75, 0.5))
    assert m0.solver_status == m1.solver_status == "closed_form"
    with pytest.raises(PartialIdentificationError, match="observed_rate"):
        compute_partial_identification_bounds(RegimeM0Data(observed_losses=np.array([0.5])))


def test_empty_m0_observations_are_uninformative_only_at_zero_observed_rate():
    empty = RegimeM0Data(observed_losses=np.array([]))
    bounds = compute_partial_identification_bounds(empty, observed_rate=0.0)

    assert (bounds.lower, bounds.upper) == pytest.approx((0.0, 1.0))
    with pytest.raises(PartialIdentificationError, match="inconsistent"):
        compute_partial_identification_bounds(empty, observed_rate=0.5)
    with pytest.raises(PartialIdentificationError, match="total_n"):
        compute_partial_identification_bounds(empty, observed_rate=1.0, total_n=4)
    complete = compute_partial_identification_bounds(
        RegimeM0Data(observed_losses=np.array([0.0, 1.0])),
        observed_rate=1.0,
        total_n=2,
    )
    no_observations = compute_partial_identification_bounds(
        RegimeM1Data(observed_losses=np.array([]), total_n=4, q=0.0, a=0.0)
    )
    assert (complete.lower, complete.upper) == pytest.approx((0.5, 0.5))
    assert (no_observations.lower, no_observations.upper) == pytest.approx((0.0, 1.0))


def test_m2_lp_uses_reason_mass_and_clinical_risk_envelopes():
    result = compute_partial_identification_bounds(_m2())

    assert result.solver_status == "optimal"
    assert result.lower == pytest.approx(0.48)
    assert result.upper == pytest.approx(0.52)
    assert result.width == pytest.approx(0.04)
    assert result.is_informative


def test_m3_lp_respects_covariate_stratum_margins():
    base = _m2()
    data = RegimeM3Data(
        observed_losses=base.observed_losses,
        total_n=base.total_n,
        q=base.q,
        a=base.a,
        reason_names=base.reason_names,
        tilde_p=base.tilde_p,
        m_k=base.m_k,
        delta_k=base.delta_k,
        stratum_weights=np.array([0.5, 0.5]),
        stratum_obs_rates=np.array([0.8, 0.4]),
        stratum_obs_losses=np.array([0.5, 0.5]),
        H=np.arange(10.0)[:, None],
        R=np.array([True] * 6 + [False] * 4),
    )
    result = compute_partial_identification_bounds(
        data,
        stratum_reason_shares=np.array([[0.05, 0.05], [0.15, 0.15]]),
    )

    assert result.regime == "M3"
    assert result.solver_status == "optimal"
    assert result.lower == pytest.approx(0.48)
    assert result.upper == pytest.approx(0.52)


def test_m3_stratum_reason_risk_bounds_strictly_tighten_m2_interval():
    base = _m2()
    data = RegimeM3Data(
        observed_losses=base.observed_losses,
        total_n=base.total_n,
        q=base.q,
        a=base.a,
        reason_names=base.reason_names,
        tilde_p=base.tilde_p,
        m_k=base.m_k,
        delta_k=base.delta_k,
        stratum_weights=np.array([0.5, 0.5]),
        stratum_obs_rates=np.array([0.8, 0.4]),
        stratum_obs_losses=np.array([0.5, 0.5]),
        H=np.arange(10.0)[:, None],
        R=np.array([True] * 6 + [False] * 4),
    )
    global_result = compute_partial_identification_bounds(base)
    stratified_result = compute_partial_identification_bounds(
        data,
        stratum_reason_shares=np.array([[0.05, 0.05], [0.15, 0.15]]),
        stratum_reason_risk_bounds=np.array(
            [
                [[0.22, 0.28], [0.72, 0.78]],
                [[0.22, 0.28], [0.72, 0.78]],
            ]
        ),
    )

    assert stratified_result.lower is not None and stratified_result.upper is not None
    assert global_result.lower is not None and global_result.upper is not None
    assert global_result.lower < stratified_result.lower
    assert stratified_result.upper < global_result.upper


def test_misclassification_flow_bounds_cover_a_valid_noisy_label_process():
    data = RegimeM2Data(
        observed_losses=np.full(6, 0.5),
        total_n=10,
        q=0.6,
        a=0.5,
        reason_names=("policy", "capacity"),
        tilde_p=np.array([0.2, 0.2]),
        m_k=np.array([0.3, 0.7]),
        delta_k=np.array([0.1, 0.1]),
        epsilon=0.1,
        class_acc_lower=np.array([0.8, 0.8]),
    )
    result = compute_partial_identification_bounds(
        data,
        sensitivity_bounds=(0.8, 1.0),
        specificity_bounds=(0.8, 1.0),
    )

    assert result.solver_status == "optimal"
    assert result.misclassification_adjusted
    assert result.lower is not None and result.upper is not None
    assert result.lower <= 0.5 <= result.upper


def test_misclassification_flow_uses_true_to_logged_matrix_direction():
    # True shares (0.3, 0.1) and rows P(logged | true) yield logged shares (0.29, 0.11).
    data = RegimeM2Data(
        observed_losses=np.full(6, 0.5),
        total_n=10,
        q=0.6,
        a=0.5,
        reason_names=("policy", "capacity"),
        tilde_p=np.array([0.29, 0.11]),
        m_k=np.array([0.2, 0.8]),
        delta_k=np.array([0.0, 0.0]),
        epsilon=0.1,
    )
    result = compute_partial_identification_bounds(
        data,
        sensitivity_bounds=np.array([[0.9, 0.9], [0.8, 0.8]]),
        specificity_bounds=np.array([[0.8, 0.8], [0.9, 0.9]]),
    )

    assert result.solver_status == "optimal"
    assert result.lower == pytest.approx(0.44)
    assert result.upper == pytest.approx(0.44)


def test_m3_misclassification_flow_and_infeasible_direction_fail_closed():
    data = RegimeM3Data(
        observed_losses=np.full(6, 0.5),
        total_n=10,
        q=0.6,
        a=0.5,
        reason_names=("policy", "capacity"),
        tilde_p=np.array([0.29, 0.11]),
        m_k=np.array([0.2, 0.8]),
        delta_k=np.array([0.0, 0.0]),
        epsilon=0.1,
        stratum_weights=np.array([0.5, 0.5]),
        stratum_obs_rates=np.array([0.6, 0.6]),
        stratum_obs_losses=np.array([0.5, 0.5]),
        H=np.arange(10.0)[:, None],
        R=np.array([True] * 6 + [False] * 4),
    )
    reason_shares = np.array([[0.15, 0.05], [0.15, 0.05]])
    exact = compute_partial_identification_bounds(
        data,
        sensitivity_bounds=np.array([[0.9, 0.9], [0.8, 0.8]]),
        specificity_bounds=np.array([[0.8, 0.8], [0.9, 0.9]]),
        stratum_reason_shares=reason_shares,
    )
    impossible = compute_partial_identification_bounds(
        data,
        sensitivity_bounds=(1.0, 1.0),
        specificity_bounds=(1.0, 1.0),
        stratum_reason_shares=reason_shares,
    )

    assert exact.solver_status == "optimal"
    assert exact.lower == pytest.approx(0.44)
    assert exact.upper == pytest.approx(0.44)
    assert impossible.solver_status == "infeasible"
    assert impossible.lower is impossible.upper is impossible.width is None


def test_infeasible_misclassification_constraints_fail_closed():
    data = RegimeM2Data(
        observed_losses=np.full(6, 0.5),
        total_n=10,
        q=0.6,
        a=0.5,
        reason_names=("policy",),
        tilde_p=np.array([0.4]),
        m_k=np.array([0.5]),
        delta_k=np.array([0.2]),
    )
    result = compute_partial_identification_bounds(
        data,
        sensitivity_bounds=(0.0, 0.0),
        specificity_bounds=(0.0, 1.0),
    )

    assert result.solver_status == "infeasible"
    assert result.lower is result.upper is result.width is None
