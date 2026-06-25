# -*- coding: utf-8 -*-
"""
Recursive multi-step forecasting for USD/IDR models.

Both XGBoost and LSTM now predict LOG RETURNS (stationary target), then
back-transform each step: level[t+1] = level[t] * exp(predicted_return).

This eliminates the two key failure modes of the previous level-prediction approach:
  - XGBoost tree extrapolation cap (trees cannot predict above training max level)
  - LSTM MinMax distribution shift (test prices above training range → scaled > 1.0)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional


def predict_multistep_xgb(
    xgb_model,
    df_raw: pd.DataFrame,
    feature_cols: list,
    n_steps: int = 7,
    us_fed_rate: float = 5.25,
    macro_override: Optional[dict] = None,
    xgb_q10=None,
    xgb_q90=None,
) -> pd.DataFrame:
    """
    Recursive multi-step forecast using XGBoost (return-based).

    XGBoost predicts log(price[t+1]/price[t]). After each step:
      1. Back-transform: level[t+1] = level[t] * exp(return_pred)
      2. Append predicted row to history
      3. Rebuild ALL lag/rolling features from scratch
    """
    from src.features import build_features

    raw_cols = ["Date", "USD_IDR", "BI_Rate", "Inflation", "Gold_Price", "Oil_Price"]
    df_work  = df_raw[raw_cols].copy().sort_values("Date").reset_index(drop=True)

    last_known = df_work.iloc[-1]
    results: list[dict] = []

    for step in range(1, n_steps + 1):
        df_fe = build_features(df_work)
        if df_fe.empty:
            break

        avail      = [c for c in feature_cols if c in df_fe.columns]
        feat_row   = df_fe[avail].iloc[-1:]
        prev_level = float(df_work["USD_IDR"].iloc[-1])

        ret_pred   = float(xgb_model.predict(feat_row)[0])
        pred_level = prev_level * np.exp(ret_pred)

        ci_lo = prev_level * np.exp(float(xgb_q10.predict(feat_row)[0])) if xgb_q10 else pred_level * 0.98
        ci_hi = prev_level * np.exp(float(xgb_q90.predict(feat_row)[0])) if xgb_q90 else pred_level * 1.02

        next_date = df_work["Date"].iloc[-1] + pd.Timedelta(days=1)
        results.append({
            "Date":         next_date,
            "USD_IDR_Pred": round(pred_level, 2),
            "CI_Low":       round(ci_lo, 2),
            "CI_High":      round(ci_hi, 2),
            "Step":         step,
        })

        override = macro_override or {}
        new_row = pd.DataFrame([{
            "Date":       next_date,
            "USD_IDR":    pred_level,
            "BI_Rate":    override.get("bi_rate",    last_known["BI_Rate"]),
            "Inflation":  override.get("inflation",  last_known["Inflation"]),
            "Gold_Price": override.get("gold_price", last_known["Gold_Price"]),
            "Oil_Price":  override.get("oil_price",  last_known["Oil_Price"]),
        }])
        df_work = pd.concat([df_work, new_row], ignore_index=True)

    return pd.DataFrame(results)


def predict_multistep_lstm(
    lstm_model,
    df_fe: pd.DataFrame,
    feature_scaler,
    return_scaler,
    lstm_feature_cols: list,
    seq_len: int = 30,
    n_steps: int = 7,
    macro_override: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Recursive multi-step forecast using Bidirectional LSTM (return-based).

    LSTM predicts scaled log return → inverse_transform → compound to level.
    return_scaler is the StandardScaler fitted on training log returns.
    """
    target_col = "USD_IDR"
    target_idx = lstm_feature_cols.index(target_col)

    window     = df_fe[lstm_feature_cols].tail(seq_len).values.astype(float).copy()
    last_date  = df_fe["Date"].iloc[-1]
    prev_level = float(df_fe[target_col].iloc[-1])

    results: list[dict] = []

    for step in range(1, n_steps + 1):
        window_scaled = feature_scaler.transform(window)
        seq_input     = window_scaled.reshape(1, seq_len, len(lstm_feature_cols))
        ret_scaled    = lstm_model.predict(seq_input, verbose=0)

        ret_pred   = float(return_scaler.inverse_transform(ret_scaled)[0][0])
        pred_level = prev_level * np.exp(ret_pred)

        next_date = last_date + pd.Timedelta(days=step)
        results.append({"Date": next_date, "USD_IDR_Pred": round(pred_level, 2), "Step": step})

        next_row = window[-1].copy()
        next_row[target_idx] = pred_level

        if macro_override:
            col_map = {
                "bi_rate":    "BI_Rate",
                "inflation":  "Inflation",
                "gold_price": "Gold_Price",
                "oil_price":  "Oil_Price",
            }
            for key, val in macro_override.items():
                canonical = col_map.get(key, key)
                if canonical in lstm_feature_cols:
                    next_row[lstm_feature_cols.index(canonical)] = val

        window     = np.vstack([window[1:], next_row])
        prev_level = pred_level

    return pd.DataFrame(results)


def predict_step_test(
    xgb_model,
    df_fe: pd.DataFrame,
    feature_cols: list,
    train_end_idx: int,
    xgb_q10=None,
    xgb_q90=None,
) -> pd.DataFrame:
    """
    Recursive step-test on held-out test set (no teacher-forcing).

    Uses PREDICTED price as lag input for each subsequent step.
    XGBoost predicts log return → back-transform to level.
    """
    from src.features import build_features

    raw_cols     = ["Date", "USD_IDR", "BI_Rate", "Inflation", "Gold_Price", "Oil_Price"]
    df_train_raw = df_fe[raw_cols].iloc[:train_end_idx].copy()
    df_test_raw  = df_fe[raw_cols].iloc[train_end_idx:].copy()

    results: list[dict] = []
    df_rolling = df_train_raw.copy()

    for _, test_row in df_test_raw.iterrows():
        df_fe_roll = build_features(df_rolling)
        if df_fe_roll.empty:
            break

        avail      = [c for c in feature_cols if c in df_fe_roll.columns]
        feat_row   = df_fe_roll[avail].iloc[-1:]
        prev_level = float(df_rolling["USD_IDR"].iloc[-1])

        ret_pred   = float(xgb_model.predict(feat_row)[0])
        pred_level = prev_level * np.exp(ret_pred)

        ci_lo = prev_level * np.exp(float(xgb_q10.predict(feat_row)[0])) if xgb_q10 else pred_level * 0.98
        ci_hi = prev_level * np.exp(float(xgb_q90.predict(feat_row)[0])) if xgb_q90 else pred_level * 1.02

        actual = float(test_row["USD_IDR"])
        results.append({
            "Date":         test_row["Date"],
            "Actual":       actual,
            "USD_IDR_Pred": round(pred_level, 2),
            "CI_Low":       round(ci_lo, 2),
            "CI_High":      round(ci_hi, 2),
            "Error":        round(actual - pred_level, 2),
        })

        new_row            = test_row.copy()
        new_row["USD_IDR"] = pred_level
        df_rolling = pd.concat(
            [df_rolling, pd.DataFrame([new_row[raw_cols]])], ignore_index=True
        )

    return pd.DataFrame(results)
