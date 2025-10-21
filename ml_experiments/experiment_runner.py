"""Experiment runner for executing RandomForest sweeps defined via JSON configs."""

from __future__ import annotations

import argparse
import importlib
import itertools
import json
import pathlib
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold

from .pipeline import (
    DataPreparationReport,
    FeatureMetadata,
    build_model_pipeline,
    build_preprocessor,
    prepare_dataframe,
)


DEFAULT_OFFSETS = {
    "per_dataset_offset": 100_000,
    "per_repeat_offset": 10_000,
    "per_fold_offset": 1_000,
    "per_param_offset": 1,
}


@dataclass
class DatasetRunContext:
    name: str
    X: pd.DataFrame
    y: pd.Series
    report: DataPreparationReport
    metadata: FeatureMetadata


def load_config(path: pathlib.Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def ensure_results_dir(path: pathlib.Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def generate_param_grid(parameter_grid: Dict[str, Sequence[Any]]) -> List[Dict[str, Any]]:
    if not parameter_grid:
        return [{}]
    keys = sorted(parameter_grid.keys())
    combinations = list(itertools.product(*(parameter_grid[key] for key in keys)))
    return [dict(zip(keys, values)) for values in combinations]


def _call_loader(module_name: str, func_name: str) -> Any:
    module = importlib.import_module(module_name)
    loader_fn = getattr(module, func_name)
    try:
        return loader_fn(as_frame=True)
    except TypeError:
        return loader_fn()


def _normalize_dataframe_from_bunch(
    bundle: Any,
    target_column: str,
) -> pd.DataFrame:
    if hasattr(bundle, "frame") and bundle.frame is not None:
        df = bundle.frame.copy()
    else:
        data = getattr(bundle, "data")
        columns = getattr(bundle, "feature_names", None)
        if columns is None:
            columns = [f"feature_{idx}" for idx in range(data.shape[1])]
        df = pd.DataFrame(data, columns=columns)
        df[target_column] = getattr(bundle, "target")

    if target_column not in df.columns:
        df[target_column] = getattr(bundle, "target")
    else:
        df = df.rename(columns={target_column: target_column})

    return df


def load_dataset_from_spec(spec: Dict[str, Any]) -> pd.DataFrame:
    loader_cfg = spec.get("loader", {})
    loader_type = loader_cfg.get("type")
    target_column = spec.get("target", "target")

    if loader_type == "sklearn":
        module_name = loader_cfg["module"]
        function_name = loader_cfg["function"]
        bundle = _call_loader(module_name, function_name)
        df = _normalize_dataframe_from_bunch(bundle, target_column=target_column)
        return df
    elif loader_type == "csv":
        read_kwargs = loader_cfg.get("read_kwargs", {})
        path = pathlib.Path(loader_cfg["path"]).expanduser()
        if not path.is_absolute():
            path = pathlib.Path.cwd() / path
        path = path.resolve()
        df = pd.read_csv(path, **read_kwargs)
        return df
    elif loader_type == "excel":
        read_kwargs = loader_cfg.get("read_kwargs", {})
        path = pathlib.Path(loader_cfg["path"]).expanduser()
        if not path.is_absolute():
            path = pathlib.Path.cwd() / path
        path = path.resolve()
        df = pd.read_excel(path, **read_kwargs)
        return df
    else:
        raise ValueError(f"Unsupported loader type '{loader_type}' in dataset spec.")


def apply_target_top_k(
    series: pd.Series,
    top_k: int,
    other_label: str = "Other",
) -> pd.Series:
    if top_k <= 0:
        return series
    counts = series.value_counts(dropna=True)
    if counts.empty:
        return series
    top_categories = set(counts.nlargest(top_k).index)
    return series.where(series.isin(top_categories), other_label)


def prepare_dataset(
    dataset_spec: Dict[str, Any],
    missing_threshold: float,
) -> DatasetRunContext:
    raw_df = load_dataset_from_spec(dataset_spec)
    target_column = dataset_spec.get("target", "target")
    if target_column not in raw_df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found for dataset '{dataset_spec.get('name')}'."
        )

    raw_df = raw_df.dropna(subset=[target_column])

    top_k = dataset_spec.get("target_top_k")
    if top_k is not None:
        other_label = dataset_spec.get("target_other_label", "Other")
        raw_df[target_column] = apply_target_top_k(
            raw_df[target_column],
            top_k=int(top_k),
            other_label=str(other_label),
        )

    X, y, report, metadata = prepare_dataframe(
        raw_df,
        target_column=target_column,
        missing_threshold=missing_threshold,
    )
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    return DatasetRunContext(
        name=dataset_spec["name"],
        X=X,
        y=y,
        report=report,
        metadata=metadata,
    )


def derive_random_state(
    policy: Dict[str, Any],
    dataset_index: int,
    repeat_index: int,
    fold_index: int,
    param_index: int,
) -> int:
    seed = int(policy.get("base_seed", 0))
    dataset_offset = int(policy.get("per_dataset_offset", DEFAULT_OFFSETS["per_dataset_offset"]))
    repeat_offset = int(policy.get("per_repeat_offset", DEFAULT_OFFSETS["per_repeat_offset"]))
    fold_offset = int(policy.get("per_fold_offset", DEFAULT_OFFSETS["per_fold_offset"]))
    param_offset = int(policy.get("per_param_offset", DEFAULT_OFFSETS["per_param_offset"]))

    seed += dataset_offset * dataset_index
    seed += repeat_offset * repeat_index
    seed += fold_offset * fold_index
    seed += param_offset * param_index
    return seed


def build_rf_pipeline(
    context: DatasetRunContext,
    rf_params: Dict[str, Any],
) -> Any:
    model = RandomForestClassifier(**rf_params)
    base_preprocessor = build_preprocessor(
        metadata=context.metadata,
        scaling_enabled=context.report.scaling_applied,
    )
    pipeline = build_model_pipeline(preprocessor=base_preprocessor, model=model)
    return pipeline


def record_fold_metrics(
    dataset_name: str,
    repeat_index: int,
    fold_index: int,
    rf_params: Dict[str, Any],
    pipeline: Any,
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    y_train: pd.Series,
    y_val: pd.Series,
    val_predictions: np.ndarray,
    fit_time: float,
    predict_time: float,
    n_features: int,
    n_samples: int,
) -> Dict[str, Any]:
    train_score = pipeline.score(X_train, y_train)

    accuracy = accuracy_score(y_val, val_predictions)
    balanced_acc = balanced_accuracy_score(y_val, val_predictions)
    f1_macro_score = f1_score(y_val, val_predictions, average="macro")

    model_step = pipeline.named_steps.get("model")
    oob_score = getattr(model_step, "oob_score_", float("nan"))
    print(dataset_name, "completed another")
    row = {
        "dataset": dataset_name,
        "repeat": repeat_index,
        "fold": fold_index,
        "n_estimators": rf_params.get("n_estimators"),
        "max_depth": rf_params.get("max_depth"),
        "max_features": rf_params.get("max_features"),
        "bootstrap": rf_params.get("bootstrap"),
        "max_samples": rf_params.get("max_samples"),
        "criterion": rf_params.get("criterion"),
        "class_weight": rf_params.get("class_weight"),
        "random_state": rf_params.get("random_state"),
        "train_score": train_score,
        "val_accuracy": accuracy,
        "val_bal_acc": balanced_acc,
        "val_f1_macro": f1_macro_score,
        "oob_score": oob_score,
        "fit_time_s": fit_time,
        "predict_time_s": predict_time,
        "n_features": n_features,
        "n_samples": n_samples,
    }
    return row


def normalize_max_features(
    value: Any,
    n_features: int,
) -> Optional[Any]:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        if value < 1:
            return None
        return min(value, n_features)
    if isinstance(value, float):
        if value <= 0.0:
            return None
        return min(value, 1.0)
    return value


def normalize_parameter_grid_for_dataset(
    param_combinations: List[Dict[str, Any]],
    context: DatasetRunContext,
) -> List[Dict[str, Any]]:
    seen = set()
    normalized: List[Dict[str, Any]] = []

    for params in param_combinations:
        new_params = dict(params)
        if "max_features" in new_params:
            normalized_value = normalize_max_features(
                new_params["max_features"],
                n_features=context.X.shape[1],
            )
            if normalized_value is None:
                continue
            new_params["max_features"] = normalized_value

        key = tuple(sorted(new_params.items()))
        if key in seen:
            continue
        seen.add(key)
        normalized.append(new_params)
    return normalized


def run_experiment(config: Dict[str, Any], verbose: bool = True) -> None:
    datasets_spec = config.get("data", {}).get("datasets", [])
    if not datasets_spec:
        raise ValueError("No datasets specified in configuration.")

    missing_threshold = config.get("data", {}).get("missing_threshold", 0.3)
    parameter_grid = config.get("parameter_grid", {})
    param_combinations = generate_param_grid(parameter_grid)
    cv_config = config.get("cross_validation", {})
    n_splits = int(cv_config.get("n_splits", 5))
    n_repeats = int(cv_config.get("n_repeats", 1))
    cv_random_state = cv_config.get("random_state", None)
    cv = RepeatedStratifiedKFold(
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=cv_random_state,
    )
    random_state_policy = config.get("random_state_policy", {})
    model_defaults = config.get("model_defaults", {})

    output_cfg = config.get("output", {})
    results_dir = pathlib.Path(output_cfg.get("results_dir", "results"))
    filename_template = output_cfg.get("filename_template", "{dataset}.csv")
    ensure_results_dir(results_dir)

    for dataset_index, dataset_spec in enumerate(datasets_spec):
        dataset_model_defaults = dict(model_defaults)
        dataset_model_defaults.update(dataset_spec.get("model_overrides", {}))

        context = prepare_dataset(dataset_spec, missing_threshold=missing_threshold)
        n_samples = int(context.X.shape[0])
        n_features = int(context.X.shape[1])

        if verbose:
            print(f"Dataset '{context.name}': {n_samples} samples, {n_features} features.")
            if context.report.dropped_columns:
                print(f"  Dropped columns (>30% missing): {context.report.dropped_columns}")
            if context.report.dropped_row_count:
                print(f"  Dropped rows (>30% missing): {context.report.dropped_row_count}")
            print(f"  Scaling applied: {context.report.scaling_applied}")

        results: List[Dict[str, Any]] = []
        split_iterator = cv.split(context.X, context.y)
        splits: List[Tuple[np.ndarray, np.ndarray]] = list(split_iterator)
        total_splits = len(splits)

        dataset_param_combinations = normalize_parameter_grid_for_dataset(
            param_combinations,
            context,
        )

        for param_index, param_values in enumerate(dataset_param_combinations):
            rf_params = dict(dataset_model_defaults)
            rf_params.update(param_values)

            for split_idx, (train_indices, val_indices) in enumerate(splits):
                repeat_index = split_idx // n_splits
                fold_index = split_idx % n_splits
                seed = derive_random_state(
                    random_state_policy,
                    dataset_index=dataset_index,
                    repeat_index=repeat_index,
                    fold_index=fold_index,
                    param_index=param_index,
                )
                rf_params["random_state"] = seed

                pipeline = build_rf_pipeline(context, rf_params=rf_params)
                pipeline = clone(pipeline)

                X_train = context.X.iloc[train_indices]
                y_train = context.y.iloc[train_indices]
                X_val = context.X.iloc[val_indices]
                y_val = context.y.iloc[val_indices]

                fit_start = time.perf_counter()
                pipeline.fit(X_train, y_train)
                fit_time = time.perf_counter() - fit_start

                predict_start = time.perf_counter()
                val_predictions = pipeline.predict(X_val)
                predict_time = time.perf_counter() - predict_start

                row = record_fold_metrics(
                    dataset_name=context.name,
                    repeat_index=repeat_index,
                    fold_index=fold_index,
                    rf_params=rf_params,
                    pipeline=pipeline,
                    X_train=X_train,
                    X_val=X_val,
                    y_train=y_train,
                    y_val=y_val,
                    val_predictions=val_predictions,
                    fit_time=fit_time,
                    predict_time=predict_time,
                    n_features=n_features,
                    n_samples=n_samples,
                )
                results.append(row)

        results_df = pd.DataFrame(results)
        output_filename = filename_template.format(dataset=context.name)
        output_path = results_dir / output_filename
        results_df.to_csv(output_path, index=False)
        if verbose:
            print(f"  Saved {len(results_df)} rows to {output_path}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run RandomForest experiments from a JSON configuration.",
    )
    parser.add_argument(
        "config_path",
        type=pathlib.Path,
        help="Path to experiment configuration JSON file.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress output.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    config = load_config(args.config_path)
    run_experiment(config, verbose=(not args.quiet))


if __name__ == "__main__":
    main()
