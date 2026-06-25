# -*- coding: utf-8 -*-
"""Central configuration for USD/IDR forecasting pipeline."""

from dataclasses import dataclass, field
from typing import List


@dataclass
class Config:
    # Paths
    DATASET_PATH: str = "dataset_harian_final.csv"
    OUTPUT_DIR: str = "output"
    FIGURE_DIR: str = "figure"

    # Reproducibility
    RANDOM_SEED: int = 42

    # Data split ratios
    TRAIN_RATIO: float = 0.70
    VAL_RATIO: float = 0.15

    # LSTM sequence length (days)
    SEQ_LEN: int = 30

    # Macroeconomic constant used for spread feature
    US_FED_RATE: float = 5.25

    # Target variable (level)
    TARGET: str = "USD_IDR"

    # Supervised target for return-based training:
    # log(price[t+1] / price[t]) — stationary, bounded, no extrapolation issue
    TARGET_RETURN: str = "USD_Return_Next"

    # Feature columns fed to both XGBoost and LSTM
    FEATURE_COLS: List[str] = field(default_factory=lambda: [
        # Macro fundamentals
        "BI_Rate", "Inflation", "Gold_Price", "Oil_Price",
        # Rate differential (key driver of carry trade)
        "BI_Fed_Spread",
        # Lagged USD/IDR (primary autocorrelation signal)
        "USD_IDR_Lag_1", "USD_IDR_Lag_3", "USD_IDR_Lag_5",
        "USD_IDR_Lag_7", "USD_IDR_Lag_14", "USD_IDR_Lag_30",
        # Trend & volatility
        "Rolling_Mean_7", "Rolling_Mean_30",
        "Rolling_STD_7", "Rolling_STD_30",
        # Commodity momentum
        "Gold_Return", "Oil_Return",
        # Momentum oscillator
        "RSI_14",
        # Calendar seasonality
        "DayOfWeek", "Month", "Quarter", "IsMonthEnd",
        # Multi-horizon return momentum (stationary — fixes XGBoost extrapolation)
        "Return_5d", "Return_10d", "Return_20d",
        # Recent absolute change (explicit direction signal)
        "USD_IDR_Diff_1",
        # Realized volatility (regime indicator)
        "Volatility_10",
    ])


# Singleton used across the pipeline
cfg = Config()
