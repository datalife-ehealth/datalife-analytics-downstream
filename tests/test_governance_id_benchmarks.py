"""Small deterministic runs of the C0-C7 benchmark pipeline."""

from __future__ import annotations

from datalife_analytics.governance_id.benchmarks import (
    METHODS,
    SCENARIOS,
    render_c0_c7_markdown,
    run_c0_c7_benchmarks,
)


def test_c0_c7_benchmarks_are_reproducible_and_exercise_each_mode():
    first = run_c0_c7_benchmarks(seed=17, n_replications=2, n_samples=100)
    second = run_c0_c7_benchmarks(seed=17, n_replications=2, n_samples=100)

    assert first == second
    assert tuple(item["scenario"] for item in first["scenarios"]) == SCENARIOS
    assert all(
        tuple(result["method"] for result in item["methods"]) == METHODS
        for item in first["scenarios"]
    )

    mode_by_scenario = {
        item["scenario"]: item["methods"][2]["mode_percentages"] for item in first["scenarios"]
    }
    for scenario in SCENARIOS[:4]:
        assert mode_by_scenario[scenario]["CORRECT"] == 1.0
    for scenario in SCENARIOS[4:7]:
        assert mode_by_scenario[scenario]["BOUND"] == 1.0
    assert mode_by_scenario["C7_cumulative_queries"]["ABSTAIN"] == 1.0
    c7_sequence = next(
        item for item in first["scenarios"] if item["scenario"] == "C7_cumulative_queries"
    )["query_sequence"]
    assert c7_sequence["n_rounds"] == 5
    assert c7_sequence["query_offsets_days"] == [1, 6, 11, 16, 21]
    assert c7_sequence["mean_new_records_by_round"][-1] == 3.0
    assert c7_sequence["release_rate_by_round"][:4] == [1.0, 1.0, 1.0, 1.0]
    assert c7_sequence["release_rate_by_round"][4] == 0.0
    assert c7_sequence["mean_cumulative_drift_by_round"][-1] > 0.2
    assert c7_sequence["abstain_reason_rates_by_round"][-1]["SMALL_CELL_SUPPRESSION"] == 1.0
    assert all(
        result["governance_privacy_pass_rate"] == 1.0
        for item in first["scenarios"]
        for result in item["methods"]
        if result["method"] == "DATALYFE_Three_Mode"
    )

    table = render_c0_c7_markdown(first)
    assert table.splitlines()[:3] == [
        "# C0-C7 Governed Inference Benchmark Results",
        "",
        "| Scenario | Method | True risk | Bias | RMSE | Coverage | "
        "Conditional coverage | Mean width | CORRECT / BOUND / ABSTAIN | "
        "Governance/privacy pass |",
    ]
    assert "| Scenario | Method | True risk |" in table
    assert "C6_classification_error" in table
    assert "CORRECT / BOUND / ABSTAIN" in table

    statistical = run_c0_c7_benchmarks(seed=42, n_replications=10, n_samples=300)
    by_scenario = {item["scenario"]: item for item in statistical["scenarios"]}
    c1_fraction = by_scenario["C1_temporal_revocation"]["mean_eligible_fraction"]
    c2_fraction = by_scenario["C2_emergency_access"]["mean_eligible_fraction"]
    assert 0.5 < c1_fraction < 0.8
    assert 0.5 < c2_fraction < 1.0

    c3 = {row["method"]: row for row in by_scenario["C3_selection_on_x"]["methods"]}
    assert abs(c3["DATALYFE_Three_Mode"]["bias"]) < abs(c3["Naive_Observed_Mean"]["bias"])
    c4 = {row["method"]: row for row in by_scenario["C4_selection_on_y"]["methods"]}
    assert c4["Unprotected_AIPW"]["coverage"] == 0.0
    assert c4["DATALYFE_Three_Mode"]["coverage"] == 1.0
    c6 = {row["method"]: row for row in by_scenario["C6_classification_error"]["methods"]}
    assert c6["DATALYFE_Three_Mode"]["coverage"] == 1.0
    c7 = by_scenario["C7_cumulative_queries"]["methods"][2]
    assert c7["coverage"] is None
    assert c7["conditional_coverage"] is None
    assert c7["n_interval_outputs"] == 0
    assert "null when every replication abstains" in statistical["notes"]["coverage"]
    c7_row = next(
        line
        for line in render_c0_c7_markdown(statistical).splitlines()
        if line.startswith("| C7_cumulative_queries | DATALYFE_Three_Mode |")
    )
    assert [value.strip() for value in c7_row.split("|")[6:9]] == ["-", "-", "-"]

    small_sequence = next(
        item
        for item in run_c0_c7_benchmarks(seed=21, n_replications=1, n_samples=20)["scenarios"]
        if item["scenario"] == "C7_cumulative_queries"
    )["query_sequence"]
    assert small_sequence["release_rate_by_round"][:4] == [1.0, 1.0, 1.0, 1.0]
    assert small_sequence["abstain_reason_rates_by_round"][-1]["SMALL_CELL_SUPPRESSION"] == 1.0
