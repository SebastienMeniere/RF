"""Example CLI for running RandomForest experiments on prepared datasets."""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Optional

from .data_loading import DATASET_REGISTRY, load_dataset
from .training import prepare_data_bundle, run_random_forest_experiment


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a RandomForest experiment with preprocessing pipeline.",
    )
    parser.add_argument(
        "dataset",
        choices=sorted(DATASET_REGISTRY.keys()),
        help="Dataset to load from the local datasets directory.",
    )
    parser.add_argument(
        "--target",
        type=str,
        default=None,
        help="Target column to predict. Defaults to the dataset's recommended target.",
    )
    parser.add_argument(
        "--datasets-dir",
        type=pathlib.Path,
        default=pathlib.Path("datasets"),
        help="Base path where datasets are stored.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Proportion of data reserved for the test split.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for splitting and model training.",
    )
    parser.add_argument(
        "--rf-config",
        type=str,
        default=None,
        help="JSON string with keyword arguments for RandomForestClassifier.",
    )
    return parser


def parse_rf_config(raw: Optional[str]) -> dict:
    if raw is None:
        return {}
    try:
        config = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON for --rf-config: {raw}") from exc
    if not isinstance(config, dict):
        raise ValueError("--rf-config must parse to a JSON object.")
    return config


def main(argv: Optional[list[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    df, default_target = load_dataset(args.dataset, base_dir=args.datasets_dir)
    target_column = args.target or default_target
    if target_column is None:
        raise ValueError(
            "Target column is required. Provide --target for this dataset."
        )

    bundle = prepare_data_bundle(
        df,
        target_column=target_column,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    result = run_random_forest_experiment(
        bundle,
        random_state=args.random_state,
        rf_kwargs=parse_rf_config(args.rf_config),
    )

    print("=== Preparation Report ===")
    print(f"Dropped columns (>30%% missing): {bundle.preparation_report.dropped_columns}")
    print(f"Dropped rows (>30%% missing): {bundle.preparation_report.dropped_row_count}")
    print(f"Scaling applied: {bundle.preparation_report.scaling_applied}")
    if bundle.preparation_report.notes:
        print("Notes:")
        for note in bundle.preparation_report.notes:
            print(f"  - {note}")

    print("\n=== Cross-validation ===")
    print(f"Scores ({len(result.cv_scores)} folds): {result.cv_scores}")
    print(f"Mean score: {result.cv_scores.mean():.4f} ± {result.cv_scores.std():.4f}")

    print("\n=== Test Metrics ===")
    print(f"Accuracy: {result.test_accuracy:.4f}")
    print(f"Weighted F1: {result.test_f1_weighted:.4f}")


if __name__ == "__main__":
    main()

