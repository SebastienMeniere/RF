"""Preprocessing utilities that adhere to the project preparation rules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_selection import VarianceThreshold


@dataclass
class DataPreparationReport:
    dropped_columns: List[str] = field(default_factory=list)
    dropped_row_count: int = 0
    scaling_applied: bool = False
    notes: List[str] = field(default_factory=list)


@dataclass
class FeatureMetadata:
    numeric_features: List[str] = field(default_factory=list)
    categorical_features: List[str] = field(default_factory=list)
    target_column: str = ""


def drop_sparse_columns(
    df: pd.DataFrame,
    threshold: float,
    exclude: Optional[Sequence[str]] = None,
) -> List[str]:
    """Drop columns whose missing data ratio exceeds the threshold."""
    exclude = set(exclude or [])
    missing_ratio = df.drop(columns=list(exclude), errors="ignore").isna().mean()
    to_drop = missing_ratio[missing_ratio > threshold].index.tolist()
    if to_drop:
        df.drop(columns=to_drop, inplace=True, errors="ignore")
    return to_drop


def drop_sparse_rows(
    df: pd.DataFrame,
    target_column: str,
    threshold: float,
) -> int:
    features_only = df.drop(columns=[target_column], errors="ignore")
    missing_ratio = features_only.isna().mean(axis=1)
    mask = missing_ratio > threshold
    dropped = int(mask.sum())
    if dropped:
        df.drop(index=df.index[mask], inplace=True)
    return dropped


def detect_extreme_numeric_ranges(
    df: pd.DataFrame,
    numeric_columns: Iterable[str],
    span_threshold: float = 1e4,
    ratio_threshold: float = 1e3,
) -> tuple[bool, Optional[str]]:
    """Determine whether numeric features require scaling and return rationale."""
    rationale: Optional[str] = None
    requires_scaling = False
    for column in numeric_columns:
        series = df[column].dropna()
        if series.empty:
            continue
        span = series.max() - series.min()
        if span > span_threshold:
            requires_scaling = True
            rationale = (
                f"Column '{column}' span {span:.2f} exceeds threshold {span_threshold}."
            )
            break
        min_abs = series.abs().replace(0, np.nan).min()
        max_abs = series.abs().max()
        if min_abs is not None and not np.isnan(min_abs) and min_abs > 0:
            ratio = max_abs / min_abs
            if ratio > ratio_threshold:
                requires_scaling = True
                rationale = (
                    f"Column '{column}' ratio {ratio:.2f} exceeds threshold {ratio_threshold}."
                )
                break
    return requires_scaling, rationale


def prepare_dataframe(
    df: pd.DataFrame,
    target_column: str,
    missing_threshold: float = 0.3,
) -> tuple[pd.DataFrame, pd.Series, DataPreparationReport, FeatureMetadata]:
    """Clean the dataframe and separate features/target along with metadata."""
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataframe.")

    working_df = df.copy()
    report = DataPreparationReport()

    dropped_columns = drop_sparse_columns(
        working_df,
        threshold=missing_threshold,
        exclude=[target_column],
    )
    report.dropped_columns.extend(dropped_columns)

    dropped_rows = drop_sparse_rows(
        working_df,
        target_column=target_column,
        threshold=missing_threshold,
    )
    report.dropped_row_count = dropped_rows

    y = working_df.pop(target_column)
    X = working_df

    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()

    scaling_required, rationale = detect_extreme_numeric_ranges(X, numeric_features)
    report.scaling_applied = scaling_required
    if rationale:
        report.notes.append(
            "StandardScaler enabled due to extreme numeric range: " + rationale
        )

    metadata = FeatureMetadata(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        target_column=target_column,
    )

    return X, y, report, metadata


def build_preprocessor(
    metadata: FeatureMetadata,
    scaling_enabled: bool,
) -> ColumnTransformer:
    """Construct the sklearn ColumnTransformer based on metadata."""
    transformers = []

    if metadata.numeric_features:
        numeric_steps: List[tuple[str, object]] = [
            ("imputer", SimpleImputer(strategy="median")),
        ]
        if scaling_enabled:
            numeric_steps.append(("scaler", StandardScaler()))
        numeric_pipeline = Pipeline(steps=numeric_steps)
        transformers.append(
            ("numeric", numeric_pipeline, metadata.numeric_features),
        )

    if metadata.categorical_features:
        categorical_steps: List[tuple[str, object]] = [
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent",
                    fill_value="missing",
                ),
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
        categorical_pipeline = Pipeline(steps=categorical_steps)
        transformers.append(
            ("categorical", categorical_pipeline, metadata.categorical_features),
        )

    if not transformers:
        raise ValueError("No features available after preprocessing filters.")

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )
    return preprocessor


def build_model_pipeline(
    preprocessor: ColumnTransformer,
    model: Optional[object] = None,
) -> Pipeline:
    """Compose a full sklearn Pipeline with variance filtering and optional model."""
    steps: List[tuple[str, object]] = [
        ("preprocessor", preprocessor),
        ("variance_filter", VarianceThreshold(threshold=0.0)),
    ]
    if model is not None:
        steps.append(("model", model))
    return Pipeline(steps=steps)
