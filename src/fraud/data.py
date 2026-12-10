"""Loading the Sparkov CSVs and splitting them by time."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

SPARKOV_FILES = ("fraudTrain.csv", "fraudTest.csv")


def load_transactions(path: str | Path) -> pd.DataFrame:
    """Load one CSV, or every Sparkov CSV in a folder, sorted by transaction time."""
    path = Path(path)
    if path.is_dir():
        files = [path / name for name in SPARKOV_FILES if (path / name).exists()]
        files = files or sorted(path.glob("*.csv"))
        if not files:
            raise FileNotFoundError(
                f"No CSV files in {path}. Run `make data` (Kaggle) or `make sample` (synthetic)."
            )
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    elif path.exists():
        df = pd.read_csv(path)
    else:
        raise FileNotFoundError(f"{path} does not exist")

    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"])
    return df.sort_values("trans_date_trans_time", kind="stable").reset_index(drop=True)


def time_split(
    df: pd.DataFrame, valid_frac: float = 0.15, test_frac: float = 0.15
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a time-sorted frame into train / validation / test, oldest to newest.

    A random split would leak the future into training. Splitting by time mimics
    production: train on the past, then score transactions that come later.
    """
    if not 0 < valid_frac < 1 or not 0 < test_frac < 1 or valid_frac + test_frac >= 1:
        raise ValueError("valid_frac and test_frac must be in (0, 1) and sum to less than 1")
    n = len(df)
    train_end = int(n * (1 - valid_frac - test_frac))
    valid_end = int(n * (1 - test_frac))
    return df.iloc[:train_end], df.iloc[train_end:valid_end], df.iloc[valid_end:]
