# -*- coding: utf-8 -*-
"""
Evaluation metrics and cross-validation strategies for time series forecasting.

Two CV strategies implemented:
  1. TimeSeriesSplit (sklearn)   — expanding window, earliest folds are small
  2. BlockedTimeSeriesSplit      — fixed-size blocks, balanced fold sizes,
                                   optional purge gap to prevent leakage
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, List, Callable, Iterator, Tuple
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def direction_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Percentage of days where the model correctly predicts direction (up/down)."""
    actual_dir = np.sign(np.diff(y_true))
    pred_dir   = np.sign(np.diff(y_pred))
    return float(np.mean(actual_dir == pred_dir) * 100)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, label: str) -> Dict:
    """Compute MAE, RMSE, MAPE, R², and Direction Accuracy."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + 1e-10))) * 100)
    r2   = r2_score(y_true, y_pred)
    da   = direction_accuracy(y_true, y_pred)
    return {
        "Model":    label,
        "MAE":      round(mae,  4),
        "RMSE":     round(rmse, 4),
        "MAPE (%)": round(mape, 6),
        "R2":       round(r2,   6),
        "DA (%)":   round(da,   2),
    }


class BlockedTimeSeriesSplit:
    """
    Blocked (non-expanding) cross-validation for time series.

    Unlike sklearn's TimeSeriesSplit which uses an *expanding* training window
    (so early folds have very little training data), this class divides the
    dataset into equal-sized blocks. Each fold trains on all blocks before the
    test block, with an optional *purge gap* to prevent look-ahead leakage.

    Example (n_splits=4, n=1000, purge_gap=5):
      Fold 1: train [0..249]     → test [255..499]
      Fold 2: train [0..499]     → test [505..749]
      Fold 3: train [0..749]     → test [755..999]
      (Fold 4 would exceed n — auto-capped)

    Args:
        n_splits:   Number of test folds
        purge_gap:  Days to exclude between train end and test start (prevents leakage)
    """

    def __init__(self, n_splits: int = 5, purge_gap: int = 0):
        self.n_splits  = n_splits
        self.purge_gap = purge_gap

    def split(
        self,
        X,
        y=None,
        groups=None,
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        n          = len(X)
        block_size = n // (self.n_splits + 1)

        for i in range(self.n_splits):
            train_end   = block_size * (i + 1)
            test_start  = train_end + self.purge_gap
            test_end    = min(test_start + block_size, n)

            if test_start >= n:
                break

            yield np.arange(0, train_end), np.arange(test_start, test_end)

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits


def _run_cv_fold(
    df: pd.DataFrame,
    feature_cols: List[str],
    target: str,
    model_factory: Callable,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    fold_label: str,
) -> Dict:
    train_fold = df.iloc[train_idx]
    test_fold  = df.iloc[test_idx]
    model      = model_factory(train_fold[feature_cols], train_fold[target])
    y_pred     = model.predict(test_fold[feature_cols])
    metrics    = evaluate(test_fold[target].values, y_pred, fold_label)
    metrics["Test_Start"] = str(test_fold["Date"].min().date())
    metrics["Test_End"]   = str(test_fold["Date"].max().date())
    metrics["N_Train"]    = len(train_fold)
    metrics["N_Test"]     = len(test_fold)
    return metrics


def walk_forward_validate(
    df: pd.DataFrame,
    feature_cols: List[str],
    target: str,
    model_factory: Callable,
    n_splits: int = 5,
    strategy: str = "expanding",
    purge_gap: int = 0,
) -> pd.DataFrame:
    """
    Time series cross-validation with selectable strategy.

    Args:
        df:             Feature-engineered DataFrame (must include 'Date' column)
        feature_cols:   Feature column names
        target:         Target column name
        model_factory:  Callable(X_train, y_train) → fitted model with .predict()
        n_splits:       Number of folds
        strategy:       'expanding'  → sklearn TimeSeriesSplit (growing train window)
                        'blocked'    → BlockedTimeSeriesSplit (fixed-size blocks)
        purge_gap:      Only used when strategy='blocked'. Days to remove at fold
                        boundary to prevent look-ahead leakage.

    Returns:
        DataFrame with per-fold metrics including MAPE, RMSE, DA, date ranges.
    """
    from sklearn.model_selection import TimeSeriesSplit

    if strategy == "blocked":
        splitter = BlockedTimeSeriesSplit(n_splits=n_splits, purge_gap=purge_gap)
    else:
        splitter = TimeSeriesSplit(n_splits=n_splits)

    results: List[Dict] = []
    for fold_i, (train_idx, test_idx) in enumerate(splitter.split(df)):
        label   = f"Fold_{fold_i + 1}"
        metrics = _run_cv_fold(df, feature_cols, target, model_factory,
                               train_idx, test_idx, label)
        results.append(metrics)

    return pd.DataFrame(results)
