"""Deterministic adapters from governed slices to typed regime inputs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from .regimes import RegimeM0Data, RegimeM1Data, RegimeM2Data, RegimeM3Data
from .slice_contract import GovernedSliceError, validate_governed_slice

FloatArray = NDArray[np.float64]


def _as_float_array(value: ArrayLike, name: str) -> FloatArray:
    try:
        return np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise GovernedSliceError(f"{name} must be a numeric array") from exc


@dataclass(frozen=True, slots=True)
class RegimeViews:
    """Validated nested regime inputs derived from one governed slice."""

    m0: RegimeM0Data
    m1: RegimeM1Data
    m2: RegimeM2Data
    m3: RegimeM3Data


def build_regime_views(
    slice_df: pd.DataFrame,
    covariate_cols: list[str] | tuple[str, ...],
    *,
    reason_names: tuple[str, ...],
    tilde_p: ArrayLike,
    m_k: ArrayLike,
    delta_k: ArrayLike,
    epsilon: float,
    class_acc_lower: ArrayLike | None = None,
    query_time: datetime | str | np.datetime64 | pd.Timestamp,
) -> RegimeViews:
    """Build M0-M3 inputs without reordering rows or inferring sensitivity values.

    ``reason_names``, ``tilde_p``, ``m_k``, ``delta_k``, and ``epsilon`` are
    explicit caller inputs. ``tilde_p`` must contain the observed share of each
    missing reason over the full slice. The typed regime classes validate the
    remaining ranges and consistency with the observed rate.
    """
    validate_governed_slice(slice_df, covariate_cols, query_time=query_time)
    covariates = tuple(covariate_cols)
    tilde_p_values = _as_float_array(tilde_p, "tilde_p")
    m_k_values = _as_float_array(m_k, "m_k")
    delta_k_values = _as_float_array(delta_k, "delta_k")
    class_accuracy = (
        _as_float_array(class_acc_lower, "class_acc_lower") if class_acc_lower is not None else None
    )

    try:
        numeric_covariates = slice_df.loc[:, list(covariates)].apply(pd.to_numeric, errors="raise")
        h = numeric_covariates.to_numpy(dtype=np.float64, na_value=np.nan)
    except (TypeError, ValueError) as exc:
        raise GovernedSliceError("covariates must be numeric for regime adaptation") from exc
    if h.ndim != 2 or h.shape[1] == 0 or not np.all(np.isfinite(h)):
        raise GovernedSliceError("covariates must be a finite non-empty matrix")

    values = pd.to_numeric(slice_df["value"], errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    observed = ~pd.isna(slice_df["value"]).to_numpy(dtype=np.bool_)
    observed_losses = values[observed]
    total_n = int(len(slice_df))
    q = float(observed.mean())
    a = float(observed_losses.mean()) if observed_losses.size else 0.0

    reason_names_values = tuple(reason_names)
    observed_reason_names = set(slice_df.loc[~observed, "missing_reason"].dropna().astype(str))
    if not observed_reason_names.issubset(set(reason_names_values)):
        raise GovernedSliceError("reason_names do not cover slice missing_reason values")
    expected_tilde_p = np.array(
        [
            float((slice_df["missing_reason"] == reason).sum()) / total_n
            for reason in reason_names_values
        ],
        dtype=np.float64,
    )
    if tilde_p_values.ndim != 1 or tilde_p_values.size != expected_tilde_p.size:
        raise GovernedSliceError("tilde_p must have one entry per reason_name")
    if not np.allclose(tilde_p_values, expected_tilde_p, rtol=1e-9, atol=1e-9):
        raise GovernedSliceError("tilde_p must match missing_reason shares over the full slice")

    m0 = RegimeM0Data(observed_losses=observed_losses)
    m1 = RegimeM1Data(
        observed_losses=observed_losses,
        total_n=total_n,
        q=q,
        a=a,
    )
    m2 = RegimeM2Data(
        observed_losses=observed_losses,
        total_n=total_n,
        q=q,
        a=a,
        reason_names=reason_names_values,
        tilde_p=tilde_p_values,
        m_k=m_k_values,
        delta_k=delta_k_values,
        epsilon=epsilon,
        class_acc_lower=class_accuracy,
    )
    m3 = RegimeM3Data(
        observed_losses=observed_losses,
        total_n=total_n,
        q=q,
        a=a,
        reason_names=reason_names_values,
        tilde_p=tilde_p_values,
        m_k=m_k_values,
        delta_k=delta_k_values,
        epsilon=epsilon,
        class_acc_lower=class_accuracy,
        H=h,
        R=observed,
    )
    return RegimeViews(m0=m0, m1=m1, m2=m2, m3=m3)


__all__ = ["RegimeViews", "build_regime_views"]
