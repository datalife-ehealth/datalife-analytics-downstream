"""Governance-aware identification contracts and synthetic data generation."""

from .adapter import RegimeViews, build_regime_views
from .aipw import AIPWMeanResult, compute_aipw_mean
from .dgp import CohortBundle, GovernanceDGPConfig, generate_governed_cohort
from .manski import ManskiBoundsResult, compute_manski_bounds
from .regimes import RegimeM0Data, RegimeM1Data, RegimeM2Data, RegimeM3Data
from .slice_contract import GovernedSliceError, validate_governed_slice

__all__ = [
    "AIPWMeanResult",
    "CohortBundle",
    "GovernedSliceError",
    "GovernanceDGPConfig",
    "ManskiBoundsResult",
    "RegimeM0Data",
    "RegimeM1Data",
    "RegimeM2Data",
    "RegimeM3Data",
    "RegimeViews",
    "build_regime_views",
    "compute_aipw_mean",
    "compute_manski_bounds",
    "generate_governed_cohort",
    "validate_governed_slice",
]
