"""Utilities for downloading benchmark datasets from the UCI repository."""

from __future__ import annotations

import argparse
import io
import pathlib
import textwrap
from typing import Dict, Iterable, Optional

import pandas as pd
import requests


UCI_BASE = "https://archive.ics.uci.edu/ml/machine-learning-databases"


class DatasetSpec:
    """Lightweight container describing how to download and persist a dataset."""

    def __init__(
        self,
        name: str,
        url: str,
        destination: pathlib.Path,
        output_filename: str,
        loader: str = "csv",
        column_names: Optional[Iterable[str]] = None,
        description: Optional[str] = None,
    ) -> None:
        self.name = name
        self.url = url
        self.destination = destination
        self.output_filename = output_filename
        self.loader = loader
        self.column_names = list(column_names) if column_names is not None else None
        self.description = description or ""

    @property
    def path(self) -> pathlib.Path:
        return self.destination / self.output_filename


def _get_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {"User-Agent": "codex-ml-experiments/1.0 (+https://openai.com/)"}
    )
    return session


def _iris_spec(base_dir: pathlib.Path) -> DatasetSpec:
    destination = base_dir / "iris"
    description = (
        "Classic Iris dataset, 150 samples across 3 species with 4 numeric features."
    )
    return DatasetSpec(
        name="iris",
        url=f"{UCI_BASE}/iris/iris.data",
        destination=destination,
        output_filename="iris.csv",
        loader="csv",
        column_names=[
            "sepal_length",
            "sepal_width",
            "petal_length",
            "petal_width",
            "species",
        ],
        description=description,
    )


def _adult_spec(base_dir: pathlib.Path) -> DatasetSpec:
    destination = base_dir / "adult"
    description = (
        "Adult dataset (Census Income). Combines train/test splits into a single CSV."
    )
    return DatasetSpec(
        name="adult",
        url=f"{UCI_BASE}/adult/",
        destination=destination,
        output_filename="adult.csv",
        loader="adult",
        description=description,
    )


def _online_retail_spec(base_dir: pathlib.Path) -> DatasetSpec:
    destination = base_dir / "online_retail"
    description = (
        "Online Retail dataset. Provided as the original Excel file from UCI."
    )
    return DatasetSpec(
        name="online_retail",
        url=f"{UCI_BASE}/00352/Online%20Retail.xlsx",
        destination=destination,
        output_filename="online_retail.xlsx",
        loader="binary",
        description=description,
    )


def get_dataset_specs(base_dir: pathlib.Path) -> Dict[str, DatasetSpec]:
    return {
        "iris": _iris_spec(base_dir),
        "adult": _adult_spec(base_dir),
        "online_retail": _online_retail_spec(base_dir),
    }


def ensure_destination(spec: DatasetSpec) -> None:
    spec.destination.mkdir(parents=True, exist_ok=True)


def download_csv(session: requests.Session, spec: DatasetSpec) -> pathlib.Path:
    response = session.get(spec.url, timeout=30)
    response.raise_for_status()

    csv_buffer = io.StringIO(response.text.strip())
    df = pd.read_csv(
        csv_buffer,
        header=None if spec.column_names else "infer",
        names=spec.column_names,
        skip_blank_lines=True,
    )
    df = df.dropna(how="all")
    df.to_csv(spec.path, index=False)
    return spec.path


def download_adult(session: requests.Session, spec: DatasetSpec) -> pathlib.Path:
    # Adult dataset stores train and test separately, with a trailing period in test labels.
    column_names = [
        "age",
        "workclass",
        "fnlwgt",
        "education",
        "education_num",
        "marital_status",
        "occupation",
        "relationship",
        "race",
        "sex",
        "capital_gain",
        "capital_loss",
        "hours_per_week",
        "native_country",
        "income",
    ]

    def fetch(path: str) -> pd.DataFrame:
        response = session.get(f"{spec.url}{path}", timeout=30)
        response.raise_for_status()
        raw = response.text.replace(" ", "")
        df = pd.read_csv(
            io.StringIO(raw),
            header=None,
            names=column_names,
            na_values="?",
            skip_blank_lines=True,
        )
        return df

    train_df = fetch("adult.data")
    test_df = fetch("adult.test")
    test_df["income"] = test_df["income"].str.replace(".", "", regex=False)
    full_df = pd.concat([train_df, test_df], ignore_index=True)
    full_df.to_csv(spec.path, index=False)
    return spec.path


def download_binary(session: requests.Session, spec: DatasetSpec) -> pathlib.Path:
    response = session.get(spec.url, timeout=60)
    response.raise_for_status()
    spec.path.write_bytes(response.content)
    return spec.path


DOWNLOADERS = {
    "csv": download_csv,
    "adult": download_adult,
    "binary": download_binary,
}


def download_dataset(spec: DatasetSpec) -> pathlib.Path:
    ensure_destination(spec)
    session = _get_session()
    downloader = DOWNLOADERS[spec.loader]
    return downloader(session, spec)


def download_all(
    base_dir: pathlib.Path,
    dataset_names: Optional[Iterable[str]] = None,
    verbose: bool = True,
) -> Dict[str, pathlib.Path]:
    specs = get_dataset_specs(base_dir)
    if dataset_names is None:
        dataset_names = specs.keys()

    results: Dict[str, pathlib.Path] = {}
    for name in dataset_names:
        spec = specs[name]
        path = download_dataset(spec)
        results[name] = path
        if verbose:
            print(f"Downloaded {name} to {path}")
    return results


def main(argv: Optional[Iterable[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Download UCI datasets into the local datasets directory.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent(
            """\
            Examples:
              python -m ml_experiments.data_download              # download all
              python -m ml_experiments.data_download --datasets iris adult
            """
        ),
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        choices=sorted(get_dataset_specs(pathlib.Path.cwd() / "datasets").keys()),
        help="Specific dataset names to download. Defaults to all known datasets.",
    )
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=pathlib.Path.cwd() / "datasets",
        help="Base directory where datasets will be stored.",
    )

    args = parser.parse_args(list(argv) if argv is not None else None)

    download_all(
        base_dir=args.output_dir,
        dataset_names=args.datasets,
    )


if __name__ == "__main__":
    main()
