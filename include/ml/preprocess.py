"""
PropVal Analytics — Starter Data Validation & Preprocessing Module
==================================================================
Provides schema validation, null checks, and the shared scikit-learn
preprocessing transformer so preprocessing always travels inside the
serialized model Pipeline.
"""

from __future__ import annotations

from typing import Tuple

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]
TARGET_COLUMN = "MedHouseVal"


def validate_dataframe(df: pd.DataFrame, require_target: bool = True) -> None:
    """Validate column schema, non-empty shape, null values, and numeric dtypes."""
    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    expected = FEATURE_COLUMNS + ([TARGET_COLUMN] if require_target else [])
    missing = [col for col in expected if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    null_counts = df[expected].isnull().sum()
    cols_with_nulls = null_counts[null_counts > 0].to_dict()
    if cols_with_nulls:
        raise ValueError(f"Null values detected in columns: {cols_with_nulls}")

    non_numeric = [
        col for col in expected if not pd.api.types.is_numeric_dtype(df[col])
    ]
    if non_numeric:
        raise ValueError(f"Non-numeric columns detected: {non_numeric}")

    # Domain-range checks: catch physically impossible or out-of-state records
    # before they silently degrade a retrained model.
    violations = find_range_violations(df)
    if violations:
        raise ValueError(f"Domain-range violations (column -> bad row count): {violations}")


# Realistic bounds for California census block groups. Each entry is
# (lower, upper, lower_inclusive). Upper bounds sit comfortably above the
# dataset maxima (e.g. AveOccup max ~1243) so only nonsense values trip them.
# The FastAPI schema (app/schemas.py) mirrors these numbers.
FEATURE_BOUNDS = {
    "MedInc": (0.0, 20.0, False),        # median income, tens of $k; must be > 0
    "HouseAge": (0.0, 100.0, True),      # median house age in years; >= 0
    "AveRooms": (0.0, 200.0, False),     # avg rooms per household; > 0
    "AveBedrms": (0.0, 50.0, False),     # avg bedrooms per household; > 0
    "Population": (0.0, 50_000.0, False),  # block-group population; > 0
    "AveOccup": (0.0, 2_000.0, False),   # avg occupants per household; > 0
    "Latitude": (32.0, 42.5, True),      # California's latitude span
    "Longitude": (-125.0, -114.0, True), # California's longitude span
}


def find_range_violations(df: pd.DataFrame) -> dict:
    """Return {column: n_bad_rows} for every feature outside FEATURE_BOUNDS."""
    report = {}
    for col, (low, high, low_inclusive) in FEATURE_BOUNDS.items():
        if col not in df.columns:
            continue
        values = df[col]
        too_low = values < low if low_inclusive else values <= low
        bad = int((too_low | (values > high)).sum())
        if bad:
            report[col] = bad
    return report


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Validate a labeled DataFrame and return ordered (X, y)."""
    validate_dataframe(df, require_target=True)
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


def build_preprocessor() -> Pipeline:
    """Return a reusable scikit-learn preprocessing pipeline for numeric features."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )