"""Simple dataset loading helpers for local CSV/XLSX files."""

from __future__ import annotations

import pathlib
from typing import Dict, Optional, Tuple

import pandas as pd


DATASET_REGISTRY: Dict[str, Dict[str, object]] = {
    "iris": {
        "relative_path": pathlib.Path("iris/iris.csv"),
        "default_target": "species",
        "reader": "csv",
    },
    "adult": {
        "relative_path": pathlib.Path("adult/adult.csv"),
        "default_target": "income",
        "reader": "csv",
    },
    "online_retail": {
        "relative_path": pathlib.Path("online_retail/online_retail.xlsx"),
        "default_target": None,
        "reader": "excel",
    },
}


def get_dataset_path(
    name: str,
    base_dir: pathlib.Path = pathlib.Path("datasets"),
) -> pathlib.Path:
    if name not in DATASET_REGISTRY:
        raise KeyError(f"Dataset '{name}' is not registered.")
    return (base_dir / DATASET_REGISTRY[name]["relative_path"]).resolve()


def load_dataset(
    name: str,
    base_dir: pathlib.Path = pathlib.Path("datasets"),
) -> Tuple[pd.DataFrame, Optional[str]]:
    """Load a dataset by name and return dataframe plus default target column."""
    spec = DATASET_REGISTRY.get(name)
    if spec is None:
        raise KeyError(f"Dataset '{name}' is not registered.")

    path = get_dataset_path(name, base_dir=base_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset '{name}' not found at {path}. Run the downloader first."
        )

    reader = spec["reader"]
    if reader == "csv":
        df = pd.read_csv(path)
    elif reader == "excel":
        df = pd.read_excel(path)
    else:
        raise ValueError(f"Unsupported reader '{reader}' for dataset '{name}'.")

    return df, spec["default_target"]

