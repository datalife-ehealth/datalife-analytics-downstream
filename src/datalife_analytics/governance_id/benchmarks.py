"""Reproducible C0-C7 governance and missing-outcome stress experiments."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd

from .aipw import compute_aipw_mean
from .engine import GovernedInferenceResult, run_governed_inference
from .regimes import RegimeM3Data

SCENARIOS = (
    "C0_baseline",
    "C1_temporal_revocation",
    "C2_emergency_access",
    "C3_selection_on_x",
    "C4_selection_on_y",
    "C5_low_positivity",
    "C6_classification_error",
    "C7_cumulative_queries",
)
METHODS = ("Naive_Observed_Mean", "Unprotected_AIPW", "DATALYFE_Three_Mode")
_REASON_NAMES = ("policy", "capacity", "other")
_COVARIATE_COLUMNS = ("baseline_x0", "baseline_x1", "baseline_x2")


@dataclass(frozen=True, slots=True)
class _QueryRound:
    data: RegimeM3Data
    slice_df: pd.DataFrame
    query_time: datetime
    subgroup_labels: np.ndarray


@dataclass(frozen=True, slots=True)
class _Trial:
    truth: float
    data: RegimeM3Data
    slice_df: pd.DataFrame
    query_time: datetime
    subgroup_labels: np.ndarray
    historical_subgroup_labels: np.ndarray | None
    ledger_error: float
    sensitivity_bounds: tuple[float, float] | None
    specificity_bounds: tuple[float, float] | None
    ignorability_assumed: bool
    query_sequence: tuple[_QueryRound, ...] | None = None


def _expit(value: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(value, -30.0, 30.0)))


def _cumulative_arrival_stages(
    features: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    n = features.shape[0]
    if n < 20:
        raise ValueError("C7 query sequences require at least 20 source subjects")
    sizes = [
        int(np.ceil(0.60 * n)),
        int(np.ceil(0.70 * n)),
        int(np.ceil(0.80 * n)),
        n - 3,
        n,
    ]
    for index in range(1, 4):
        sizes[index] = max(sizes[index], sizes[index - 1] + 1)
    high_total = (n + 1) // 2
    low_total = n - high_total
    desired = [
        int(round(0.30 * sizes[0])),
        int(round(0.36 * sizes[1])),
        int(round(0.38 * sizes[2])),
        high_total - 3,
        high_total,
    ]
    high_targets: list[int] = []
    previous_size = previous_high = 0
    for size, target in zip(sizes, desired, strict=True):
        batch_size = size - previous_size
        previous_low = previous_size - previous_high
        lower = max(previous_high, high_total - (n - size), size - low_total)
        upper = min(high_total, previous_high + batch_size, size - previous_low)
        high_count = min(max(target, lower), upper)
        high_targets.append(high_count)
        previous_size = size
        previous_high = high_count

    order = np.argsort(features[:, 0], kind="stable")
    high_mask = np.zeros(n, dtype=np.bool_)
    high_mask[order[-high_total:]] = True
    high_rows = np.flatnonzero(high_mask)
    low_rows = np.flatnonzero(~high_mask)
    rng.shuffle(high_rows)
    rng.shuffle(low_rows)
    arrival_stage = np.empty(n, dtype=np.int64)
    previous_size = previous_high = high_offset = low_offset = 0
    for stage, (size, high_count) in enumerate(zip(sizes, high_targets, strict=True)):
        high_batch = high_count - previous_high
        low_batch = (size - high_count) - (previous_size - previous_high)
        arrival_stage[high_rows[high_offset : high_offset + high_batch]] = stage
        arrival_stage[low_rows[low_offset : low_offset + low_batch]] = stage
        high_offset += high_batch
        low_offset += low_batch
        previous_size = size
        previous_high = high_count
    return arrival_stage, high_mask


def _cumulative_query_rounds(
    *,
    features: np.ndarray,
    outcomes: np.ndarray,
    observed: np.ndarray,
    logged_reason: np.ndarray,
    slice_df: pd.DataFrame,
    reason_means: np.ndarray,
    reason_radii: np.ndarray,
    arrival_stage: np.ndarray,
    high_mask: np.ndarray,
) -> tuple[_QueryRound, ...]:
    """Build five nested query snapshots with a small final differencing residual."""
    rounds: list[_QueryRound] = []
    base_date = datetime(2026, 1, 1, tzinfo=UTC)
    for stage in range(5):
        included = arrival_stage <= stage
        round_features = features[included]
        round_observed = observed[included]
        round_outcomes = outcomes[included]
        round_losses = round_outcomes[round_observed]
        round_n = int(included.sum())
        round_q = float(round_observed.mean())
        reason_share = (
            np.bincount(logged_reason[included & ~observed], minlength=len(_REASON_NAMES)).astype(
                np.float64
            )
            / round_n
        )
        data = RegimeM3Data(
            observed_losses=round_losses,
            total_n=round_n,
            q=round_q,
            a=float(round_losses.mean()),
            reason_names=_REASON_NAMES,
            tilde_p=reason_share,
            m_k=reason_means,
            delta_k=reason_radii,
            H=round_features,
            R=round_observed,
        )
        round_labels = np.where(high_mask[included], "higher_risk", "lower_risk").astype(object)
        label_counts = np.unique(round_labels, return_counts=True)[1]
        if int(label_counts.min()) < 10:
            round_labels[:] = "eligible_cohort"
        if stage == 4:
            round_labels[arrival_stage[included] == 4] = "query_difference_residual"
        rounds.append(
            _QueryRound(
                data=data,
                slice_df=slice_df.loc[included].reset_index(drop=True),
                query_time=base_date + timedelta(days=stage * 5 + 1),
                subgroup_labels=round_labels,
            )
        )
    return tuple(rounds)


def _scenario_trial(name: str, n_samples: int, seed: int) -> _Trial:
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(n_samples, 3))
    reason_edges = np.quantile(features[:, 0], [1.0 / 3.0, 2.0 / 3.0])
    true_reason = np.digitize(features[:, 0], reason_edges).astype(np.int64)
    query_time = datetime(2026, 2, 1, tzinfo=UTC)
    event_days = rng.integers(0, 28, size=n_samples)
    sensitivity_bounds: tuple[float, float] | None = None
    specificity_bounds: tuple[float, float] | None = None
    ledger_error = 0.0
    historical_labels: np.ndarray | None = None
    ignorability = True
    cause_risks: np.ndarray | None = None
    c7_arrival_stage: np.ndarray | None = None
    c7_high_mask: np.ndarray | None = None

    if name == "C6_classification_error":
        cause_risks = np.array([0.30, 0.50, 0.70], dtype=np.float64)
        outcomes = rng.binomial(1, cause_risks[true_reason]).astype(np.float64)
        observed_probability = np.full(n_samples, 0.75, dtype=np.float64)
        confusion = np.array(
            [[0.90, 0.06, 0.04], [0.05, 0.90, 0.05], [0.04, 0.06, 0.90]],
            dtype=np.float64,
        )
        ledger_error = 0.04
        sensitivity_bounds = (0.80, 1.00)
        specificity_bounds = (0.80, 1.00)
        ignorability = False
    else:
        confusion = np.eye(len(_REASON_NAMES), dtype=np.float64)
        risk_probability = _expit(-0.20 + 0.65 * features[:, 0])
        outcomes = rng.binomial(1, risk_probability).astype(np.float64)
        if name in {"C0_baseline", "C1_temporal_revocation", "C2_emergency_access"}:
            observed_probability = np.full(n_samples, 0.75, dtype=np.float64)
        elif name == "C3_selection_on_x":
            observed_probability = _expit(-0.35 * features[:, 0])
        elif name == "C4_selection_on_y":
            outcomes = rng.binomial(1, 0.5, size=n_samples).astype(np.float64)
            observed_probability = np.where(outcomes == 1.0, 0.20, 0.80)
            ignorability = False
        elif name == "C5_low_positivity":
            observed_probability = np.where(features[:, 0] > 0.0, 0.015, 0.97)
        elif name == "C7_cumulative_queries":
            observed_probability = np.full(n_samples, 0.75, dtype=np.float64)
        else:
            raise ValueError(f"unknown benchmark scenario: {name}")

    if name == "C7_cumulative_queries":
        c7_arrival_stage, c7_high_mask = _cumulative_arrival_stages(features, rng)
        event_days = c7_arrival_stage * 5

    observed = rng.random(n_samples) < observed_probability
    eligible = np.ones(n_samples, dtype=np.bool_)
    if name == "C1_temporal_revocation":
        # Grant, revoke, then regrant: only event-time-authorized periods remain.
        eligible = (event_days < 9) | (event_days >= 19)
    elif name == "C2_emergency_access":
        emergency = rng.random(n_samples) < 0.12
        confirmed_before_query = rng.random(n_samples) < 0.75
        research_consent = rng.random(n_samples) < 0.80
        eligible = research_consent & (~emergency | confirmed_before_query)

    original_indices = np.flatnonzero(eligible)
    features = features[eligible]
    outcomes = outcomes[eligible]
    observed = observed[eligible]
    true_reason = true_reason[eligible]
    event_days = event_days[eligible]
    if cause_risks is not None:
        m_k = cause_risks
        delta_k = np.full(len(_REASON_NAMES), 0.15, dtype=np.float64)
    elif name == "C4_selection_on_y":
        m_k = np.full(len(_REASON_NAMES), 0.80, dtype=np.float64)
        delta_k = np.full(len(_REASON_NAMES), 0.12, dtype=np.float64)
    elif name == "C5_low_positivity":
        m_k = np.full(len(_REASON_NAMES), 0.50, dtype=np.float64)
        delta_k = np.full(len(_REASON_NAMES), 0.25, dtype=np.float64)
    else:
        m_k = np.full(len(_REASON_NAMES), 0.50, dtype=np.float64)
        delta_k = np.full(len(_REASON_NAMES), 0.35, dtype=np.float64)

    logged_reason = true_reason.copy()
    if name == "C6_classification_error":
        for reason in range(len(_REASON_NAMES)):
            missing_indices = np.flatnonzero((~observed) & (true_reason == reason))
            if missing_indices.size:
                logged_reason[missing_indices] = rng.choice(
                    len(_REASON_NAMES), size=missing_indices.size, p=confusion[reason]
                )

    n = int(features.shape[0])
    if n == 0 or not observed.any():
        raise ValueError("scenario generated no usable observations")
    observed_rate = float(observed.mean())
    observed_losses = outcomes[observed]
    observed_mean = float(observed_losses.mean())
    tilde_p = (
        np.bincount(logged_reason[~observed], minlength=len(_REASON_NAMES)).astype(np.float64) / n
    )

    stratum_edges = np.quantile(features[:, 0], [0.25, 0.5, 0.75])
    strata = np.digitize(features[:, 0], stratum_edges, right=True)
    stratum_count = int(strata.max()) + 1
    stratum_weights = np.empty(stratum_count, dtype=np.float64)
    stratum_rates = np.empty(stratum_count, dtype=np.float64)
    stratum_means = np.empty(stratum_count, dtype=np.float64)
    for stratum in range(stratum_count):
        in_stratum = strata == stratum
        stratum_weights[stratum] = float(in_stratum.mean())
        stratum_rates[stratum] = float(observed[in_stratum].mean())
        observed_stratum_losses = outcomes[in_stratum & observed]
        stratum_means[stratum] = (
            float(observed_stratum_losses.mean()) if observed_stratum_losses.size else 0.0
        )

    common = {
        "observed_losses": observed_losses,
        "total_n": n,
        "q": observed_rate,
        "a": observed_mean,
        "stratum_weights": stratum_weights,
        "stratum_obs_rates": stratum_rates,
        "stratum_obs_losses": stratum_means,
    }
    m3 = RegimeM3Data(
        **common,
        reason_names=_REASON_NAMES,
        tilde_p=tilde_p,
        m_k=m_k,
        delta_k=delta_k,
        epsilon=0.15 if name == "C6_classification_error" else 0.0,
        class_acc_lower=np.diag(confusion) if name == "C6_classification_error" else None,
        H=features,
        R=observed,
    )

    frame_data: dict[str, Any] = {
        "subject_key": [f"syn-{int(index):016x}" for index in original_indices],
        "event_time": [
            datetime(2026, 1, 1, tzinfo=UTC) + timedelta(days=int(day)) for day in event_days
        ],
        "value": [
            float(value) if is_observed else None
            for value, is_observed in zip(outcomes, observed, strict=True)
        ],
        "missing_reason": [None if is_observed else "not_resulted" for is_observed in observed],
    }
    for column, values in zip(_COVARIATE_COLUMNS, features.T, strict=True):
        frame_data[column] = values
    slice_df = pd.DataFrame(frame_data)

    query_sequence: tuple[_QueryRound, ...] | None = None
    subgroup_labels = strata.astype(object)
    historical_labels = None
    if name == "C7_cumulative_queries":
        assert c7_arrival_stage is not None and c7_high_mask is not None
        query_sequence = _cumulative_query_rounds(
            features=features,
            outcomes=outcomes,
            observed=observed,
            logged_reason=logged_reason,
            slice_df=slice_df,
            reason_means=m_k,
            reason_radii=delta_k,
            arrival_stage=c7_arrival_stage,
            high_mask=c7_high_mask,
        )
        slice_df = query_sequence[-1].slice_df
        query_time = query_sequence[-1].query_time
        subgroup_labels = query_sequence[-1].subgroup_labels

    return _Trial(
        truth=float(outcomes.mean()),
        data=m3,
        slice_df=slice_df,
        query_time=query_time,
        subgroup_labels=subgroup_labels,
        historical_subgroup_labels=historical_labels,
        ledger_error=ledger_error,
        sensitivity_bounds=sensitivity_bounds,
        specificity_bounds=specificity_bounds,
        ignorability_assumed=ignorability,
        query_sequence=query_sequence,
    )


def _run_trial_inference(
    trial: _Trial,
    *,
    data: RegimeM3Data,
    slice_df: pd.DataFrame,
    query_time: datetime,
    subgroup_labels: np.ndarray,
    random_state: int,
    query_history_subgroup_labels: tuple[np.ndarray, ...] | None = None,
) -> GovernedInferenceResult:
    return run_governed_inference(
        data,
        slice_df=slice_df,
        covariate_cols=list(_COVARIATE_COLUMNS),
        query_time=query_time,
        ignorability_assumed=trial.ignorability_assumed,
        subgroup_labels=subgroup_labels,
        historical_subgroup_labels=(
            trial.historical_subgroup_labels if query_history_subgroup_labels is None else None
        ),
        query_history_subgroup_labels=query_history_subgroup_labels,
        ledger_error=trial.ledger_error,
        sensitivity_bounds=trial.sensitivity_bounds,
        specificity_bounds=trial.specificity_bounds,
        random_state=random_state,
    )


def _interval_metrics(
    truth: float, estimate: float | None, lower: float | None, upper: float | None
) -> tuple[float | None, float | None, bool | None, float | None]:
    if lower is None or upper is None:
        return estimate, None, None, None
    covered = lower <= truth <= upper
    width = max(0.0, upper - lower)
    return estimate, width, covered, float(covered)


def _summarize_method(
    name: str, records: list[dict[str, Any]], replications: int
) -> dict[str, Any]:
    estimates = [record["estimate"] for record in records if record["estimate"] is not None]
    errors = [
        float(value) - record["truth"]
        for record in records
        if (value := record["estimate"]) is not None
    ]
    interval_records = [record for record in records if record["covered"] is not None]
    non_abstained = [record for record in records if record["mode"] != "ABSTAIN"]
    covered_count = sum(bool(record["covered"]) for record in interval_records)
    trigger_count = {
        mode: sum(record["mode"] == mode for record in records)
        for mode in ("CORRECT", "BOUND", "ABSTAIN")
    }
    true_risk = float(np.mean([record["truth"] for record in records]))
    return {
        "method": name,
        "true_risk": true_risk,
        "bias": float(np.mean(errors)) if errors else None,
        "rmse": float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
        "coverage": covered_count / replications if interval_records else None,
        "conditional_coverage": covered_count / len(non_abstained) if non_abstained else None,
        "mean_width": float(np.mean([record["width"] for record in interval_records]))
        if interval_records
        else None,
        "mode_percentages": {mode: trigger_count[mode] / replications for mode in trigger_count}
        if name == "DATALYFE_Three_Mode"
        else None,
        "governance_privacy_pass_rate": (
            float(np.mean([record["privacy_pass"] for record in records]))
            if name == "DATALYFE_Three_Mode"
            else 0.0
        ),
        "n_point_or_midpoint_estimates": len(estimates),
        "n_interval_outputs": len(interval_records),
    }


def _cumulative_drift_at_round(sequences: list[list[GovernedInferenceResult]], index: int) -> float:
    values = []
    for sequence in sequences:
        diagnostics = sequence[index].diagnostics
        values.append(diagnostics.cumulative_drift if diagnostics is not None else 0.0)
    return float(np.mean(values))


def _cohort_size_at_round(sequences: list[list[GovernedInferenceResult]], index: int) -> float:
    sizes = []
    for sequence in sequences:
        diagnostics = sequence[index].diagnostics
        sizes.append(diagnostics.n_eligible if diagnostics is not None else 0)
    return float(np.mean(sizes))


def _new_records_at_round(sequences: list[list[GovernedInferenceResult]], index: int) -> float:
    added = []
    for sequence in sequences:
        current = sequence[index].diagnostics
        previous = sequence[index - 1].diagnostics if index else None
        current_size = current.n_eligible if current is not None else 0
        previous_size = previous.n_eligible if previous is not None else 0
        added.append(current_size - previous_size)
    return float(np.mean(added))


def run_c0_c7_benchmarks(
    *, seed: int = 42, n_replications: int = 50, n_samples: int = 1000
) -> dict[str, Any]:
    """Run C0-C7 against observed-mean, ordinary AIPW, and governed inference."""
    for name, value, minimum in (
        ("seed", seed, 0),
        ("n_replications", n_replications, 1),
        ("n_samples", n_samples, 20),
    ):
        if not isinstance(value, Integral) or isinstance(value, bool) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")

    scenario_results: list[dict[str, Any]] = []
    for scenario_index, scenario in enumerate(SCENARIOS):
        method_records: dict[str, list[dict[str, Any]]] = {method: [] for method in METHODS}
        eligible_sizes: list[int] = []
        query_sequence_records: list[list[GovernedInferenceResult]] = []
        for replication in range(int(n_replications)):
            trial_seed = int(seed) + scenario_index * 100_003 + replication
            trial = _scenario_trial(scenario, int(n_samples), trial_seed)
            eligible_sizes.append(trial.data.total_n)
            observed_values = trial.data.observed_losses
            naive_point = float(observed_values.mean())
            naive_se = (
                float(observed_values.std(ddof=1) / np.sqrt(observed_values.size))
                if observed_values.size > 1
                else 0.0
            )
            naive_lower = naive_point - 1.959963984540054 * naive_se
            naive_upper = naive_point + 1.959963984540054 * naive_se
            _, naive_width, naive_covered, _ = _interval_metrics(
                trial.truth, naive_point, naive_lower, naive_upper
            )
            method_records["Naive_Observed_Mean"].append(
                {
                    "truth": trial.truth,
                    "estimate": naive_point,
                    "width": naive_width,
                    "covered": naive_covered,
                    "mode": "POINT",
                    "privacy_pass": False,
                }
            )

            try:
                aipw = compute_aipw_mean(trial.data, random_state=trial_seed)
                aipw_estimate, aipw_width, aipw_covered, _ = _interval_metrics(
                    trial.truth, aipw.estimate, aipw.ci_lower, aipw.ci_upper
                )
            except (ValueError, np.linalg.LinAlgError):
                aipw_estimate, aipw_width, aipw_covered = None, None, None
            method_records["Unprotected_AIPW"].append(
                {
                    "truth": trial.truth,
                    "estimate": aipw_estimate,
                    "width": aipw_width,
                    "covered": aipw_covered,
                    "mode": "POINT",
                    "privacy_pass": False,
                }
            )

            if trial.query_sequence is None:
                governed = _run_trial_inference(
                    trial,
                    data=trial.data,
                    slice_df=trial.slice_df,
                    query_time=trial.query_time,
                    subgroup_labels=trial.subgroup_labels,
                    random_state=trial_seed,
                )
            else:
                sequence_results: list[GovernedInferenceResult] = []
                prior_labels: list[np.ndarray] = []
                for query_round in trial.query_sequence:
                    governed_round = _run_trial_inference(
                        trial,
                        data=query_round.data,
                        slice_df=query_round.slice_df,
                        query_time=query_round.query_time,
                        subgroup_labels=query_round.subgroup_labels,
                        random_state=trial_seed + len(sequence_results),
                        query_history_subgroup_labels=(
                            tuple(prior_labels) if prior_labels else None
                        ),
                    )
                    sequence_results.append(governed_round)
                    prior_labels.append(query_round.subgroup_labels)
                governed = sequence_results[-1]
                query_sequence_records.append(sequence_results)
            if governed.mode == "CORRECT":
                estimate, width, covered, _ = _interval_metrics(
                    trial.truth,
                    governed.point_estimate,
                    governed.ci_lower,
                    governed.ci_upper,
                )
            elif governed.mode == "BOUND":
                estimate = (
                    (governed.bound_lower + governed.bound_upper) / 2.0
                    if governed.bound_lower is not None and governed.bound_upper is not None
                    else None
                )
                estimate, width, covered, _ = _interval_metrics(
                    trial.truth, estimate, governed.bound_lower, governed.bound_upper
                )
            else:
                estimate, width, covered = None, None, None
            method_records["DATALYFE_Three_Mode"].append(
                {
                    "truth": trial.truth,
                    "estimate": estimate,
                    "width": width,
                    "covered": covered,
                    "mode": governed.mode,
                    "privacy_pass": (
                        governed.mode == "ABSTAIN"
                        or (
                            not governed.suppressed_subgroups
                            and "INSUFFICIENT_AUTHORIZATION" not in governed.abstain_reasons
                        )
                    ),
                }
            )

        scenario_result: dict[str, Any] = {
            "scenario": scenario,
            "replications": int(n_replications),
            "n_samples": int(n_samples),
            "mean_eligible_n": float(np.mean(eligible_sizes)),
            "mean_eligible_fraction": float(np.mean(eligible_sizes) / n_samples),
            "methods": [
                _summarize_method(method, method_records[method], int(n_replications))
                for method in METHODS
            ],
        }
        if query_sequence_records:
            round_count = len(query_sequence_records[0])
            scenario_result["query_sequence"] = {
                "n_rounds": round_count,
                "query_offsets_days": [1 + 5 * index for index in range(round_count)],
                "mean_cohort_size_by_round": [
                    _cohort_size_at_round(query_sequence_records, index)
                    for index in range(round_count)
                ],
                "mean_new_records_by_round": [
                    _new_records_at_round(query_sequence_records, index)
                    for index in range(round_count)
                ],
                "release_rate_by_round": [
                    float(
                        np.mean(
                            [
                                sequence[index].mode != "ABSTAIN"
                                for sequence in query_sequence_records
                            ]
                        )
                    )
                    for index in range(round_count)
                ],
                "abstain_rate_by_round": [
                    float(
                        np.mean(
                            [
                                sequence[index].mode == "ABSTAIN"
                                for sequence in query_sequence_records
                            ]
                        )
                    )
                    for index in range(round_count)
                ],
                "mean_cumulative_drift_by_round": [
                    _cumulative_drift_at_round(query_sequence_records, index)
                    for index in range(round_count)
                ],
                "abstain_reason_rates_by_round": [
                    {
                        reason: float(
                            np.mean(
                                [
                                    reason in sequence[index].abstain_reasons
                                    for sequence in query_sequence_records
                                ]
                            )
                        )
                        for reason in sorted(
                            {
                                reason
                                for sequence in query_sequence_records
                                for reason in sequence[index].abstain_reasons
                            }
                        )
                    }
                    for index in range(round_count)
                ],
            }
        scenario_results.append(scenario_result)

    return {
        "schema_version": "1.0",
        "seed": int(seed),
        "n_replications": int(n_replications),
        "n_samples": int(n_samples),
        "scenarios": scenario_results,
        "notes": {
            "risk_scale": "population mean of binary outcome in [0, 1]",
            "bound_point_proxy": (
                "BOUND bias/RMSE use the interval midpoint; no point estimate is asserted"
            ),
            "coverage": (
                "unconditional coverage counts abstentions as non-coverage when any interval is "
                "emitted; null when every replication abstains and zero intervals are emitted"
            ),
            "conditional_coverage": "coverage among CORRECT or BOUND outputs",
            "q_semantics": "RegimeM1Data.q is the observed rate; missing rate is 1 - q",
            "cumulative_query_drift": (
                "sum of total-variation distances between consecutive cumulative query cohorts"
            ),
        },
    }


def render_c0_c7_markdown(summary: dict[str, Any]) -> str:
    """Render a compact, paper-ready table from a benchmark summary."""
    lines = [
        "# C0-C7 Governed Inference Benchmark Results",
        "",
        "| Scenario | Method | True risk | Bias | RMSE | Coverage | "
        "Conditional coverage | Mean width | CORRECT / BOUND / ABSTAIN | "
        "Governance/privacy pass |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for scenario in summary["scenarios"]:
        for result in scenario["methods"]:
            modes = result["mode_percentages"]
            mode_text = (
                " / ".join(f"{modes[name]:.1%}" for name in ("CORRECT", "BOUND", "ABSTAIN"))
                if modes is not None
                else "-"
            )
            values = []
            for key in (
                "true_risk",
                "bias",
                "rmse",
                "coverage",
                "conditional_coverage",
                "mean_width",
            ):
                value = result[key]
                values.append("-" if value is None else f"{value:.4f}")
            compliance = result["governance_privacy_pass_rate"]
            lines.append(
                f"| {scenario['scenario']} | {result['method']} | {values[0]} | "
                f"{values[1]} | {values[2]} | {values[3]} | {values[4]} | "
                f"{values[5]} | {mode_text} | {compliance:.1%} |"
            )
    return "\n".join(lines) + "\n"


__all__ = ["METHODS", "SCENARIOS", "render_c0_c7_markdown", "run_c0_c7_benchmarks"]
