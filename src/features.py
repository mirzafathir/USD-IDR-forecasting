# -*- coding: utf-8 -*-
"""Feature engineering functions for USD/IDR time series forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Tuple

from src.config import cfg


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index — momentum oscillator in [0, 100]."""
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / (loss + 1e-10)
    return 100.0 - (100.0 / (1.0 + rs))


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all feature engineering steps to a clean, sorted dataframe.

    Returns a new dataframe with NaN rows dropped (from lagging / rolling).
    Input must have columns: Date, USD_IDR, BI_Rate, Inflation, Gold_Price, Oil_Price.

    Note: USD_Return_Next (the supervised log-return target) is computed here via
    shift(-1) so the last row is also dropped by dropna(). This column is NOT in
    FEATURE_COLS — it is only used as the training target in train_fp.py.
    """
    fe = df.copy()

    # Lag features
    for lag in [1, 3, 5, 7, 14, 30]:
        fe[f"USD_IDR_Lag_{lag}"] = fe["USD_IDR"].shift(lag)

    # Rolling statistics (shift 1 to avoid look-ahead)
    for window in [7, 30]:
        fe[f"Rolling_Mean_{window}"] = fe["USD_IDR"].shift(1).rolling(window).mean()
        fe[f"Rolling_STD_{window}"]  = fe["USD_IDR"].shift(1).rolling(window).std()

    # Return features — informational and used as training features
    fe["Gold_Return"] = fe["Gold_Price"].pct_change() * 100
    fe["Oil_Return"]  = fe["Oil_Price"].pct_change()  * 100
    fe["USD_Return"]  = fe["USD_IDR"].pct_change()    * 100  # informational only

    # Multi-horizon momentum returns (STATIONARY — fixes tree extrapolation)
    for window in [5, 10, 20]:
        fe[f"Return_{window}d"] = fe["USD_IDR"].pct_change(window) * 100

    # Absolute 1-day change (explicit direction signal for XGBoost)
    fe["USD_IDR_Diff_1"] = fe["USD_IDR"].diff(1)

    # Realized short-term volatility (regime detection)
    fe["Volatility_10"] = (fe["USD_IDR"].pct_change() * 100).rolling(10).std()

    # Technical indicator
    fe["RSI_14"] = compute_rsi(fe["USD_IDR"], period=14)

    # Calendar / seasonality
    fe["DayOfWeek"]  = fe["Date"].dt.dayofweek
    fe["Month"]      = fe["Date"].dt.month
    fe["Quarter"]    = fe["Date"].dt.quarter
    fe["IsMonthEnd"] = fe["Date"].dt.is_month_end.astype(int)

    # Rate differential (carry-trade driver)
    fe["BI_Fed_Spread"] = fe["BI_Rate"] - cfg.US_FED_RATE

    # Supervised log-return target: log(price[t+1] / price[t])
    # Uses shift(-1) → last row becomes NaN → removed by dropna() below.
    # NOT included in FEATURE_COLS; only used as y in train_fp.py.
    fe["USD_Return_Next"] = np.log(fe["USD_IDR"].shift(-1) / fe["USD_IDR"])

    fe.dropna(inplace=True)
    fe.reset_index(drop=True, inplace=True)
    return fe


def make_sequences(
    data: np.ndarray,
    seq_len: int,
    target_col_idx: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create overlapping (X, y) pairs for LSTM training.

    y[i] is taken from data[seq_len + i, target_col_idx].
    Used when features and target are in the same scaled array.
    """
    X, y = [], []
    for i in range(seq_len, len(data)):
        X.append(data[i - seq_len: i])
        y.append(data[i, target_col_idx])
    return np.array(X), np.array(y)


def make_sequences_xy(
    X_data: np.ndarray,
    y_data: np.ndarray,
    seq_len: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create overlapping (X, y) pairs when features and target are separate arrays.

    X_data shape: (N, n_features) — scaled feature matrix
    y_data shape: (N,)            — target values (e.g. scaled log returns)
    y[i] corresponds to the label for the window ending at position seq_len + i.
    """
    X, y = [], []
    for i in range(seq_len, len(X_data)):
        X.append(X_data[i - seq_len: i])
        y.append(y_data[i])
    return np.array(X), np.array(y)
