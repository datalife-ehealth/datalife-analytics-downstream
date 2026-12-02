"""Cross-fitted AIPW behavior and numerical boundary checks."""

from __future__ import annotations

import numpy as np
import pytest

from datalife_analytics.governance_id import AIPWMeanResult, RegimeM3Data, compute_aipw_mean


def _m3(outcomes: np.ndarray, observed: np.ndarray, features: np.ndarray) -> RegimeM3Data:
    observed_losses = outcomes[observed]
    q = float(observed.mean())
    return RegimeM3Data(
        observed_losses=observed_losses,
        total_n=int(observed.size),
        q=q,
        a=float(observed_losses.mean()) if observed_losses.size else 0.0,
        reason_names=("not_resulted",),
        tilde_p=np.array([1.0 - q]),
        m_k=np.array([0.5]),
        delta_k=np.array([0.25]),
        H=features,
        R=observed,
    )


def test_complete_outcomes_reduce_to_sample_mean_and_its_standard_error():
    outcomes = np.array([0.1, 0.2, 0.4, 0.7])
    data = _m3(outcomes, np.ones(4, dtype=bool), np.arange(4.0)[:, None])

    result = compute_aipw_mean(data)

    assert result.estimate == pytest.approx(outcomes.mean())
    assert result.std_error == pytest.approx(outcomes.std(ddof=1) / np.sqrt(4))
    assert result.observed_rate == 1.0
    assert result.clipped_count == 0
    assert isinstance(result, AIPWMeanResult)
    with pytest.raises(AttributeError):
        result.estimate = 0.0  # type: ignore[misc]


def test_all_censored_outcomes_fail_closed():
    data = _m3(np.zeros(5), np.zeros(5, dtype=bool), np.arange(5.0)[:, None])

    with pytest.raises(ValueError, match="all outcomes are censored"):
        compute_aipw_mean(data)


def test_extreme_propensities_are_clipped_and_counted():
    features = np.linspace(-4.0, 4.0, 120)[:, None]
    observed = features[:, 0] > 0.0
    outcomes = np.clip(0.45 + 0.08 * features[:, 0], 0.0, 1.0)
    data = _m3(outcomes, observed, features)

    result = compute_aipw_mean(data, n_splits=5, random_state=19, clip_min=0.1, clip_max=0.9)

    assert result.clipped_count > 0
    assert result.n == 120
    assert result.observed_rate == 0.5


def test_cross_fitted_estimate_recovers_mean_under_covariate_dependent_observation():
    rng = np.random.default_rng(20261201)
    n = 30_000
    feature = rng.normal(size=n)
    features = feature[:, None]
    outcome_probability = 1.0 / (1.0 + np.exp(-(-0.25 + 0.55 * feature)))
    outcomes = rng.binomial(1, outcome_probability).astype(np.float64)
    observed_probability = 1.0 / (1.0 + np.exp(-(-0.45 + 0.85 * feature)))
    observed = rng.binomial(1, observed_probability).astype(bool)
    data = _m3(outcomes, observed, features)

    first = compute_aipw_mean(data, n_splits=5, random_state=73)
    second = compute_aipw_mean(data, n_splits=5, random_state=73)

    assert first == second
    assert abs(first.estimate - outcomes.mean()) < 0.02
    assert first.n == n
    assert first.observed_rate == pytest.approx(observed.mean())
