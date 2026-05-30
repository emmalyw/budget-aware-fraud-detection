"""
preprocessing.py
================

Turn the raw synthetic transaction frame into model-ready arrays.

The key methodological choice here is a *chronological* train/test split rather
than a random one. Fraud detection is a streaming problem: at prediction time
you only have the past. A random split leaks future information and inflates
performance, especially under concept drift.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from data_generator import (
    AMOUNT_COLUMN,
    FEATURE_COLUMNS,
    LABEL_COLUMN,
    TIME_COLUMN,
)


@dataclass
class SplitData:
    """Container for a chronological train/test split."""

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    amount_train: np.ndarray
    amount_test: np.ndarray
    block_train: np.ndarray
    block_test: np.ndarray
    feature_names: list[str]


def chronological_split(
    df: pd.DataFrame, train_blocks: int, scale: bool = True
) -> SplitData:
    """Split by time block: earliest blocks train, later blocks test.

    Parameters
    ----------
    df
        Output of ``data_generator.generate_transactions``.
    train_blocks
        Number of leading time blocks used for training. Remaining blocks
        become the test set.
    scale
        Whether to standardize features (fit on train only, to avoid leakage).

    Returns
    -------
    SplitData
    """
    train_mask = df[TIME_COLUMN] < train_blocks
    test_mask = ~train_mask

    X_train = df.loc[train_mask, FEATURE_COLUMNS].to_numpy(dtype=float)
    X_test = df.loc[test_mask, FEATURE_COLUMNS].to_numpy(dtype=float)

    if scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    return SplitData(
        X_train=X_train,
        X_test=X_test,
        y_train=df.loc[train_mask, LABEL_COLUMN].to_numpy(dtype=int),
        y_test=df.loc[test_mask, LABEL_COLUMN].to_numpy(dtype=int),
        amount_train=df.loc[train_mask, AMOUNT_COLUMN].to_numpy(dtype=float),
        amount_test=df.loc[test_mask, AMOUNT_COLUMN].to_numpy(dtype=float),
        block_train=df.loc[train_mask, TIME_COLUMN].to_numpy(dtype=int),
        block_test=df.loc[test_mask, TIME_COLUMN].to_numpy(dtype=int),
        feature_names=list(FEATURE_COLUMNS),
    )


if __name__ == "__main__":
    from data_generator import generate_transactions

    data = generate_transactions()
    split = chronological_split(data, train_blocks=4)
    print(f"Train: {len(split.y_train):,}  Test: {len(split.y_test):,}")
    print(f"Train fraud rate: {split.y_train.mean():.4%}")
    print(f"Test  fraud rate: {split.y_test.mean():.4%}")
