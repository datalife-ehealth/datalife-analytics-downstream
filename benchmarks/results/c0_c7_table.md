# C0-C7 Governed Inference Benchmark Results

| Scenario | Method | True risk | Bias | RMSE | Coverage | Conditional coverage | Mean width | CORRECT / BOUND / ABSTAIN | Governance/privacy pass |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| C0_baseline | Naive_Observed_Mean | 0.4525 | -0.0001 | 0.0081 | 1.0000 | 1.0000 | 0.0713 | - | 0.0% |
| C0_baseline | Unprotected_AIPW | 0.4525 | 0.0001 | 0.0077 | 1.0000 | 1.0000 | 0.0707 | - | 0.0% |
| C0_baseline | DATALYFE_Three_Mode | 0.4525 | 0.0001 | 0.0077 | 1.0000 | 1.0000 | 0.0707 | 100.0% / 0.0% / 0.0% | 100.0% |
| C1_temporal_revocation | Naive_Observed_Mean | 0.4555 | -0.0012 | 0.0075 | 1.0000 | 1.0000 | 0.0891 | - | 0.0% |
| C1_temporal_revocation | Unprotected_AIPW | 0.4555 | -0.0016 | 0.0079 | 1.0000 | 1.0000 | 0.0885 | - | 0.0% |
| C1_temporal_revocation | DATALYFE_Three_Mode | 0.4555 | -0.0016 | 0.0079 | 1.0000 | 1.0000 | 0.0885 | 100.0% / 0.0% / 0.0% | 100.0% |
| C2_emergency_access | Naive_Observed_Mean | 0.4582 | 0.0005 | 0.0118 | 1.0000 | 1.0000 | 0.0810 | - | 0.0% |
| C2_emergency_access | Unprotected_AIPW | 0.4582 | -0.0000 | 0.0114 | 1.0000 | 1.0000 | 0.0804 | - | 0.0% |
| C2_emergency_access | DATALYFE_Three_Mode | 0.4582 | -0.0000 | 0.0114 | 1.0000 | 1.0000 | 0.0804 | 100.0% / 0.0% / 0.0% | 100.0% |
| C3_selection_on_x | Naive_Observed_Mean | 0.4553 | -0.0245 | 0.0309 | 0.8600 | 0.8600 | 0.0868 | - | 0.0% |
| C3_selection_on_x | Unprotected_AIPW | 0.4553 | 0.0012 | 0.0184 | 1.0000 | 1.0000 | 0.0875 | - | 0.0% |
| C3_selection_on_x | DATALYFE_Three_Mode | 0.4553 | 0.0012 | 0.0184 | 1.0000 | 1.0000 | 0.0875 | 100.0% / 0.0% / 0.0% | 100.0% |
| C4_selection_on_y | Naive_Observed_Mean | 0.5011 | -0.2996 | 0.2999 | 0.0000 | 0.0000 | 0.0703 | - | 0.0% |
| C4_selection_on_y | Unprotected_AIPW | 0.5011 | -0.2992 | 0.2996 | 0.0000 | 0.0000 | 0.0710 | - | 0.0% |
| C4_selection_on_y | DATALYFE_Three_Mode | 0.5011 | -0.0004 | 0.0098 | 1.0000 | 1.0000 | 0.1200 | 0.0% / 100.0% / 0.0% | 100.0% |
| C5_low_positivity | Naive_Observed_Mean | 0.4550 | -0.1165 | 0.1175 | 0.0000 | 0.0000 | 0.0837 | - | 0.0% |
| C5_low_positivity | Unprotected_AIPW | 0.4550 | -0.0111 | 0.0746 | 0.9200 | 0.9200 | 0.3500 | - | 0.0% |
| C5_low_positivity | DATALYFE_Three_Mode | 0.4550 | -0.0343 | 0.0357 | 1.0000 | 1.0000 | 0.2544 | 0.0% / 100.0% / 0.0% | 100.0% |
| C6_classification_error | Naive_Observed_Mean | 0.5023 | 0.0031 | 0.0105 | 1.0000 | 1.0000 | 0.0714 | - | 0.0% |
| C6_classification_error | Unprotected_AIPW | 0.5023 | 0.0028 | 0.0102 | 1.0000 | 1.0000 | 0.0708 | - | 0.0% |
| C6_classification_error | DATALYFE_Three_Mode | 0.5023 | 0.0015 | 0.0076 | 1.0000 | 1.0000 | 0.0922 | 0.0% / 100.0% / 0.0% | 100.0% |
| C7_cumulative_queries | Naive_Observed_Mean | 0.4560 | -0.0015 | 0.0076 | 1.0000 | 1.0000 | 0.0712 | - | 0.0% |
| C7_cumulative_queries | Unprotected_AIPW | 0.4560 | -0.0015 | 0.0069 | 1.0000 | 1.0000 | 0.0705 | - | 0.0% |
| C7_cumulative_queries | DATALYFE_Three_Mode | 0.4560 | - | - | - | - | - | 0.0% / 0.0% / 100.0% | 100.0% |
