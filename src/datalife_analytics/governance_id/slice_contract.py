"""Validation for versioned governed outcome slices."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from datalife_analytics.contract import forbidden_columns, load_contract

REQUIRED_COLUMNS = frozenset({"subject_key", "event_time", "value", "missing_reason"})
_RESERVED_COVARIATES = REQUIRED_COLUMNS | {"query_time", "R"}
_SUBJECT_KEY_PATTERNS = (
    re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"),
    re.compile(r"^syn-[0-9a-f]{16}$"),
    re.compile(r"^subj-[a-z0-9]{1,32}$"),
)


class GovernedSliceError(ValueError):
    """Raised when a governed slice does not satisfy its release contract."""


def _utc_instant(value: Any, field: str) -> pd.Timestamp:
    """Parse an aware UTC timestamp while preserving sub-microsecond precision."""
    if isinstance(value, str):
        text = value[:-1] + "+00:00" if value.endswith("Z") else value
        try:
            # Validate the ISO-8601 shape without using the resulting datetime for
            # comparison: datetime truncates fractional seconds beyond 6 digits.
            datetime.fromisoformat(text)
            timestamp = pd.Timestamp(text)
        except (TypeError, ValueError, OverflowError) as exc:
            raise GovernedSliceError(f"{field} must be an ISO UTC timestamp") from exc
    elif isinstance(value, np.datetime64):
        try:
            timestamp = pd.Timestamp(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise GovernedSliceError(f"{field} must be a timezone-aware UTC timestamp") from exc
    elif isinstance(value, datetime):
        try:
            timestamp = pd.Timestamp(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise GovernedSliceError(f"{field} must be a timezone-aware UTC timestamp") from exc
    else:
        raise GovernedSliceError(f"{field} must be a timezone-aware UTC timestamp")

    if pd.isna(timestamp) or timestamp.tzinfo is None:
        raise GovernedSliceError(f"{field} must be timezone-aware UTC")
    try:
        if timestamp.utcoffset() != timedelta(0):
            raise GovernedSliceError(f"{field} must be timezone-aware UTC")
        return timestamp.tz_convert(UTC)
    except (OverflowError, TypeError, ValueError) as exc:
        if isinstance(exc, GovernedSliceError):
            raise
        raise GovernedSliceError(f"{field} must be timezone-aware UTC") from exc


def _is_missing(value: Any) -> bool:
    """Return whether a scalar value is null without accepting array-like cells."""
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return isinstance(missing, (bool, np.bool_)) and bool(missing)


def validate_governed_slice(
    slice_df: pd.DataFrame,
    covariate_cols: list[str] | tuple[str, ...],
    *,
    query_time: datetime | str | np.datetime64 | pd.Timestamp,
) -> None:
    """Validate row shape, pseudonymous keys, UTC ordering, and censoring semantics.

    A row represents one eligible, scheduled outcome unit. A missing row is not a
    censored outcome; the only accepted censored row has ``value`` null and
    ``missing_reason == "not_resulted"``.
    """
    if not isinstance(slice_df, pd.DataFrame) or slice_df.empty:
        raise GovernedSliceError("slice must be a non-empty DataFrame")
    if not slice_df.columns.is_unique or any(
        not isinstance(column, str) for column in slice_df.columns
    ):
        raise GovernedSliceError("slice columns must be unique strings")

    covariates = tuple(covariate_cols)
    if len(set(covariates)) != len(covariates):
        raise GovernedSliceError("covariate columns must be unique")
    if any(not isinstance(column, str) or column in _RESERVED_COVARIATES for column in covariates):
        raise GovernedSliceError("covariate columns must be non-reserved field names")

    expected = REQUIRED_COLUMNS | set(covariates)
    columns = list(slice_df.columns)
    flagged = forbidden_columns(columns, load_contract())
    if flagged:
        raise GovernedSliceError("slice contains forbidden identifier-like columns")
    if not expected.issubset(slice_df.columns):
        raise GovernedSliceError("slice is missing required columns or covariates")
    if set(columns) != expected:
        raise GovernedSliceError("slice columns do not match the governed-slice schema")

    subject_keys = slice_df["subject_key"]
    for subject_key in subject_keys:
        if not isinstance(subject_key, str) or not any(
            pattern.fullmatch(subject_key) for pattern in _SUBJECT_KEY_PATTERNS
        ):
            raise GovernedSliceError("subject_key must use an accepted pseudonymous format")
    if subject_keys.duplicated().any():
        raise GovernedSliceError("slice contains duplicate subject_key values")

    query_instant = _utc_instant(query_time, "query_time")
    for event_value, outcome, missing_reason in zip(
        slice_df["event_time"], slice_df["value"], slice_df["missing_reason"], strict=True
    ):
        event_instant = _utc_instant(event_value, "event_time")
        if event_instant >= query_instant:
            raise GovernedSliceError("event_time must be strictly before query_time")

        value_missing = _is_missing(outcome)
        reason_missing = _is_missing(missing_reason)
        if value_missing:
            if reason_missing or missing_reason != "not_resulted":
                raise GovernedSliceError("null value requires missing_reason='not_resulted'")
            continue
        if not reason_missing:
            raise GovernedSliceError("observed value requires a null missing_reason")
        if isinstance(outcome, (bool, np.bool_)) or not isinstance(
            outcome, (int, float, np.integer, np.floating)
        ):
            raise GovernedSliceError("observed value must be numeric")
        numeric = float(outcome)
        if not np.isfinite(numeric) or not 0.0 <= numeric <= 1.0:
            raise GovernedSliceError("observed value must be finite and in [0, 1]")


__all__ = ["GovernedSliceError", "REQUIRED_COLUMNS", "validate_governed_slice"]
