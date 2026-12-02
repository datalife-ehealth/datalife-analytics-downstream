"""Governance-aware identification contracts and synthetic data generation."""

from .adapter import RegimeViews, build_regime_views
from .aipw import AIPWMeanResult, compute_aipw_mean
from .benchmarks import render_c0_c7_markdown, run_c0_c7_benchmarks
from .dgp import CohortBundle, GovernanceDGPConfig, generate_governed_cohort
from .diagnostics import (
    GovernanceThresholds,
    IdentifiabilityDiagnostics,
    NonFiniteNumericsError,
    compute_identifiability_diagnostics,
)
from .engine import GovernedInferenceResult, run_governed_inference
from .manski import ManskiBoundsResult, compute_manski_bounds
from .partial_id import (
    PartialIdentificationError,
    PartialIdResult,
    compute_partial_identification_bounds,
)
from .regimes import RegimeM0Data, RegimeM1Data, RegimeM2Data, RegimeM3Data
from .slice_contract import GovernedSliceError, validate_governed_slice

__all__ = [
    "AIPWMeanResult",
    "CohortBundle",
    "GovernedSliceError",
    "GovernanceDGPConfig",
    "GovernanceThresholds",
    "GovernedInferenceResult",
    "IdentifiabilityDiagnostics",
    "NonFiniteNumericsError",
    "ManskiBoundsResult",
    "PartialIdResult",
    "PartialIdentificationError",
    "RegimeM0Data",
    "RegimeM1Data",
    "RegimeM2Data",
    "RegimeM3Data",
    "RegimeViews",
    "build_regime_views",
    "compute_aipw_mean",
    "compute_identifiability_diagnostics",
    "compute_manski_bounds",
    "compute_partial_identification_bounds",
    "generate_governed_cohort",
    "render_c0_c7_markdown",
    "run_c0_c7_benchmarks",
    "run_governed_inference",
    "validate_governed_slice",
]
