"""High-level utilities to prepare data loaders and run experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from .pipeline import (
    DataPreparationReport,
    FeatureMetadata,
    build_model_pipeline,
    build_preprocessor,
    prepare_dataframe,
)


@dataclass
class DataBundle:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    preparation_report: DataPreparationReport
    metadata: FeatureMetadata

    def get_stratified_kfold(
        self,
        n_splits: int = 5,
        random_state: int = 42,
        shuffle: bool = True,
    ) -> StratifiedKFold:
        return StratifiedKFold(
            n_splits=n_splits,
            shuffle=shuffle,
            random_state=random_state,
        )


@dataclass
class ExperimentResult:
    pipeline: object
    cv_scores: np.ndarray
    test_accuracy: float
    test_f1_weighted: float
    preparation_report: DataPreparationReport


def prepare_data_bundle(
    df: pd.DataFrame,
    target_column: str,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
    missing_threshold: float = 0.3,
) -> DataBundle:
    """Prepare dataframe for model training with stratified splits."""
    X, y, report, metadata = prepare_dataframe(
        df,
        target_column=target_column,
        missing_threshold=missing_threshold,
    )

    stratify = y if y.nunique() > 1 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    return DataBundle(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        preparation_report=report,
        metadata=metadata,
    )


def build_random_forest_pipeline(
    bundle: DataBundle,
    *,
    random_state: int = 42,
    rf_kwargs: Optional[Dict[str, object]] = None,
) -> object:
    """Construct a sklearn Pipeline that ends with a RandomForestClassifier."""
    rf_kwargs = rf_kwargs or {}
    model = RandomForestClassifier(
        random_state=random_state,
        **rf_kwargs,
    )

    preprocessor = build_preprocessor(
        metadata=bundle.metadata,
        scaling_enabled=bundle.preparation_report.scaling_applied,
    )
    return build_model_pipeline(preprocessor, model=model)


def run_random_forest_experiment(
    bundle: DataBundle,
    *,
    random_state: int = 42,
    rf_kwargs: Optional[Dict[str, object]] = None,
    scoring: str = "accuracy",
) -> ExperimentResult:
    """Run cross-validation and evaluate on the hold-out test set."""
    pipeline = build_random_forest_pipeline(
        bundle,
        random_state=random_state,
        rf_kwargs=rf_kwargs,
    )

    cv = bundle.get_stratified_kfold(random_state=random_state)
    cv_scores = cross_val_score(
        pipeline,
        bundle.X_train,
        bundle.y_train,
        cv=cv,
        scoring=scoring,
    )

    pipeline.fit(bundle.X_train, bundle.y_train)
    predictions = pipeline.predict(bundle.X_test)
    test_accuracy = accuracy_score(bundle.y_test, predictions)
    test_f1_weighted = f1_score(bundle.y_test, predictions, average="weighted")

    return ExperimentResult(
        pipeline=pipeline,
        cv_scores=cv_scores,
        test_accuracy=test_accuracy,
        test_f1_weighted=test_f1_weighted,
        preparation_report=bundle.preparation_report,
    )
