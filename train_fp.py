# -*- coding: utf-8 -*-
"""
USD/IDR Exchange Rate Forecasting — Training Pipeline
Production-grade script: XGBoost + LSTM + Ensemble meta-learner
Walk-Forward Validation, Quantile Regression, Residual Diagnostics

Usage:
  python train_fp.py            # full run (GridSearchCV — ~60-90 min)
  python train_fp.py --fast     # fast run (fixed params — ~15-20 min)
"""

import argparse
import os
import json
import time
import logging
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import joblib

# ── CLI args ───────────────────────────────────────────────────────────────
_parser = argparse.ArgumentParser(description="USD/IDR Forecasting Training Pipeline")
_parser.add_argument(
    "--fast", action="store_true",
    help="Skip GridSearchCV and use fixed best params (faster retraining, ~15-20 min)",
)
_args = _parser.parse_args()
FAST_MODE = _args.fast

from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
import xgboost as xgb

import tensorflow as tf

# Disable XLA JIT compilation — prevents first-epoch hang on Apple Silicon CPU
# (XLA JIT can take 5-15 min to compile on first batch; disabling it is faster for this model size)
tf.config.optimizer.set_jit(False)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Bidirectional, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import StandardScaler

from src.config import cfg
from src.features import build_features, make_sequences_xy
from src.evaluation import evaluate, walk_forward_validate, BlockedTimeSeriesSplit
from src.inference import predict_multistep_xgb, predict_step_test

# ── Logging ────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")

# ── Reproducibility ────────────────────────────────────────────────────────
np.random.seed(cfg.RANDOM_SEED)
tf.random.set_seed(cfg.RANDOM_SEED)

os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
os.makedirs(cfg.FIGURE_DIR, exist_ok=True)

logger.info(f"TensorFlow {tf.__version__} | XGBoost {xgb.__version__}")
logger.info(f"Output → {cfg.OUTPUT_DIR}/  |  Figures → {cfg.FIGURE_DIR}/")
logger.info(f"Mode: {'FAST (fixed params, no GridSearchCV)' if FAST_MODE else 'FULL (GridSearchCV enabled)'}")

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 1 — DATA LOADING & VALIDATION
# ══════════════════════════════════════════════════════════════════════════════
logger.info("=== PHASE 1: DATA LOADING & VALIDATION ===")

df = pd.read_csv(cfg.DATASET_PATH)
logger.info(f"Raw shape: {df.shape}")

# DV-01: Missing value report
missing_count = df.isnull().sum()
missing_pct   = (df.isnull().sum() / len(df) * 100).round(2)
missing_report = pd.DataFrame({
    "Column":          missing_count.index,
    "Missing_Count":   missing_count.values,
    "Missing_Percent": missing_pct.values,
})
missing_report.to_csv(f"{cfg.OUTPUT_DIR}/missing_value_report.csv", index=False)
logger.info(f"DV-01  missing values:\n{missing_report[missing_report['Missing_Count']>0].to_string(index=False)}")

# DV-02: Duplicate check
dup_date = df.duplicated(subset=["Date"]).sum()
dup_row  = df.duplicated().sum()
pd.DataFrame({"Check": ["Duplicate Dates", "Duplicate Rows"], "Count": [dup_date, dup_row]}).to_csv(
    f"{cfg.OUTPUT_DIR}/duplicate_report.csv", index=False
)
logger.info(f"DV-02  duplicate dates={dup_date}, duplicate rows={dup_row}")

# DV-03: Type coercion + sort + ffill / bfill
df = df.drop_duplicates(subset=["Date"]).drop_duplicates()
df["Date"]       = pd.to_datetime(df["Date"])
df["USD_IDR"]    = pd.to_numeric(df["USD_IDR"],    errors="coerce")
df["BI_Rate"]    = pd.to_numeric(df["BI_Rate"],    errors="coerce")
df["Inflation"]  = pd.to_numeric(df["Inflation"],  errors="coerce")
df["Gold_Price"] = pd.to_numeric(df["Gold_Price"], errors="coerce")
df["Oil_Price"]  = pd.to_numeric(df["Oil_Price"],  errors="coerce")
df = df.sort_values("Date").reset_index(drop=True)
df.ffill(inplace=True)
df.bfill(inplace=True)
df.to_csv(f"{cfg.OUTPUT_DIR}/validated_dataset.csv", index=False)
logger.info(f"DV-03  validated_dataset.csv — {len(df):,} rows")

df_clean = df.dropna().copy()
df_clean.to_csv(f"{cfg.OUTPUT_DIR}/dataset_harian_clean.csv", index=False)

pd.DataFrame({
    "Metric": ["Total Observations", "Total Features", "Start Date", "End Date"],
    "Value":  [len(df), df.shape[1], str(df["Date"].min().date()), str(df["Date"].max().date())],
}).to_csv(f"{cfg.OUTPUT_DIR}/dataset_summary.csv", index=False)

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 2 — EDA
# ══════════════════════════════════════════════════════════════════════════════
logger.info("=== PHASE 2: EDA ===")

ts_cols = ["USD_IDR", "BI_Rate", "Inflation", "Gold_Price", "Oil_Price"]
colors  = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0", "#F44336"]

fig, axes = plt.subplots(5, 1, figsize=(14, 18))
for ax, col, color in zip(axes, ts_cols, colors):
    ax.plot(df["Date"], df[col], color=color, linewidth=1.2)
    ax.set_title(col, fontsize=12, fontweight="bold")
    ax.set_xlabel("Date")
    ax.grid(True, alpha=0.3)
plt.suptitle("Time Series — All Variables", fontsize=14, fontweight="bold", y=1.005)
plt.tight_layout()
plt.savefig(f"{cfg.FIGURE_DIR}/time_series_all.png", dpi=150, bbox_inches="tight")
plt.close()

corr = df[ts_cols].corr(method="pearson")
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
            ax=ax, linewidths=0.5, square=True)
ax.set_title("Pearson Correlation Heatmap", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{cfg.FIGURE_DIR}/correlation_heatmap.png", dpi=150)
plt.close()

fig, axes = plt.subplots(2, 5, figsize=(22, 8))
for i, (col, color) in enumerate(zip(ts_cols, colors)):
    axes[0, i].hist(df[col].dropna(), bins=40, color=color, edgecolor="white", alpha=0.85)
    axes[0, i].set_title(f"{col}\nHistogram", fontsize=9, fontweight="bold")
    axes[0, i].grid(True, alpha=0.3)
    axes[1, i].boxplot(df[col].dropna(), patch_artist=True,
                       boxprops=dict(facecolor=color, alpha=0.6))
    axes[1, i].set_title(f"{col}\nBoxplot", fontsize=9, fontweight="bold")
    axes[1, i].grid(True, alpha=0.3)
plt.suptitle("Distribution Analysis", fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(f"{cfg.FIGURE_DIR}/distribution_analysis.png", dpi=150, bbox_inches="tight")
plt.close()
logger.info("EDA figures saved")

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 3 — FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════
logger.info("=== PHASE 3: FEATURE ENGINEERING ===")

fe = build_features(df)
fe.to_csv(f"{cfg.OUTPUT_DIR}/modeling_dataset.csv", index=False)
logger.info(f"Modeling dataset: {fe.shape}  columns={list(fe.columns)}")

# Confirm all requested features exist
FEATURE_COLS  = [c for c in cfg.FEATURE_COLS if c in fe.columns]
missing_feats = [c for c in cfg.FEATURE_COLS if c not in fe.columns]
if missing_feats:
    logger.warning(f"Features missing from dataset: {missing_feats}")
TARGET        = cfg.TARGET
TARGET_RETURN = cfg.TARGET_RETURN   # "USD_Return_Next" — log(price[t+1]/price[t])
logger.info(f"Using {len(FEATURE_COLS)} feature columns | target_return={TARGET_RETURN}")

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 4 — TRAIN / VAL / TEST SPLIT  (70 / 15 / 15, chronological)
# ══════════════════════════════════════════════════════════════════════════════
logger.info("=== PHASE 4: DATA SPLIT ===")

n       = len(fe)
n_train = int(n * cfg.TRAIN_RATIO)
n_val   = int(n * cfg.VAL_RATIO)

train_df = fe.iloc[:n_train].copy()
val_df   = fe.iloc[n_train: n_train + n_val].copy()
test_df  = fe.iloc[n_train + n_val:].copy()

for name, split in [("train", train_df), ("validation", val_df), ("test", test_df)]:
    split.to_csv(f"{cfg.OUTPUT_DIR}/{name}.csv", index=False)

logger.info(f"Train : {len(train_df):,} rows  {train_df['Date'].min().date()} → {train_df['Date'].max().date()}")
logger.info(f"Val   : {len(val_df):,} rows  {val_df['Date'].min().date()} → {val_df['Date'].max().date()}")
logger.info(f"Test  : {len(test_df):,} rows  {test_df['Date'].min().date()} → {test_df['Date'].max().date()}")

fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(train_df["Date"], train_df["USD_IDR"], color="#1565C0",
        label=f"Train ({len(train_df):,})", linewidth=1.2)
ax.plot(val_df["Date"],   val_df["USD_IDR"],   color="#FFA000",
        label=f"Validation ({len(val_df):,})", linewidth=1.2)
ax.plot(test_df["Date"],  test_df["USD_IDR"],  color="#C62828",
        label=f"Test ({len(test_df):,})", linewidth=1.2)
ax.set_title("Train / Validation / Test Split", fontsize=13, fontweight="bold")
ax.set_xlabel("Date"); ax.set_ylabel("USD/IDR")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{cfg.FIGURE_DIR}/data_split.png", dpi=150)
plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 5 — XGBOOST TRAINING
# ══════════════════════════════════════════════════════════════════════════════
logger.info("=== PHASE 5: XGBOOST TRAINING (target = log return) ===")

# ── Return-based targets (stationary — fixes tree extrapolation beyond training range) ──
X_train_xgb  = train_df[FEATURE_COLS]
y_train_ret  = train_df[TARGET_RETURN]      # log(price[t+1]/price[t])
X_val_xgb    = val_df[FEATURE_COLS]
y_val_ret    = val_df[TARGET_RETURN]
X_test_xgb   = test_df[FEATURE_COLS]
y_test_xgb   = test_df[TARGET]              # raw level (for back-transform evaluation)

# ── Recency sample weights: last-year rows get 5× importance ──────────────────
last_date  = train_df["Date"].max()
days_back  = (last_date - train_df["Date"]).dt.days
base_weight = np.ones(len(train_df))
base_weight[days_back <= 365] = 5.0

# ── Step 1: GridSearchCV on log-return target (or fixed params in --fast mode) ──
FAST_BEST_PARAMS = {
    "n_estimators":     400,
    "max_depth":        5,
    "learning_rate":    0.05,
    "subsample":        0.9,
    "colsample_bytree": 0.8,
    "reg_lambda":       1.0,
}

if FAST_MODE:
    logger.info("FAST MODE: skipping GridSearchCV → using fixed params")
    best_params    = FAST_BEST_PARAMS
    xgb_train_time = 0.0
else:
    param_grid = {
        "n_estimators":     [200, 400, 600],
        "max_depth":        [3, 5, 7],
        "learning_rate":    [0.01, 0.05, 0.1],
        "subsample":        [0.7, 0.9],
        "colsample_bytree": [0.6, 0.8],
        "reg_lambda":       [1.0, 5.0],
    }
    tscv = TimeSeriesSplit(n_splits=3)
    gs = GridSearchCV(
        estimator  = xgb.XGBRegressor(objective="reg:squarederror",
                                       random_state=cfg.RANDOM_SEED, n_jobs=-1),
        param_grid = param_grid,
        cv         = tscv,
        scoring    = "neg_root_mean_squared_error",
        n_jobs     = -1,
        verbose    = 1,
        refit      = True,
    )
    t0 = time.time()
    gs.fit(X_train_xgb, y_train_ret, sample_weight=base_weight)
    xgb_train_time = time.time() - t0
    best_params    = gs.best_params_

logger.info(f"XGBoost best params: {best_params}  |  time: {xgb_train_time:.1f}s")

# ── Step 2: Refit on train+val ────────────────────────────────────────────────
X_trainval  = pd.concat([X_train_xgb, X_val_xgb])
y_trainval_ret = pd.concat([y_train_ret, y_val_ret])

# Combined recency weights for trainval
days_back_tv = (pd.concat([train_df["Date"], val_df["Date"]]).max()
                - pd.concat([train_df["Date"], val_df["Date"]])).dt.days.values
sw_trainval  = np.where(days_back_tv <= 365, 5.0, 1.0)

xgb_model = xgb.XGBRegressor(
    **best_params,
    objective="reg:squarederror",
    random_state=cfg.RANDOM_SEED,
    n_jobs=-1,
)
xgb_model.fit(X_trainval, y_trainval_ret, sample_weight=sw_trainval)

with open(f"{cfg.OUTPUT_DIR}/best_xgboost_parameters.json", "w") as f:
    json.dump(best_params, f, indent=2)
joblib.dump(xgb_model, f"{cfg.OUTPUT_DIR}/xgboost_model.pkl")
logger.info("xgboost_model.pkl saved")

# ── Test set: predict return → back-transform to level ────────────────────────
# pred_return[i] = predicted log(price[i+1]/price[i])
# level_pred[i]  = actual_price[i] * exp(pred_return[i])    → predicts price[i+1]
# actual[i]      = test_df[TARGET].values[i+1]
t0 = time.time()
xgb_return_pred = xgb_model.predict(X_test_xgb)
xgb_infer_time  = (time.time() - t0) * 1000

# Back-transform (drop last row — no "next" level for it)
xgb_pred_test  = test_df[TARGET].values[:-1] * np.exp(xgb_return_pred[:-1])
y_test_xgb_lev = test_df[TARGET].values[1:]   # true next-day levels
test_dates_xgb = test_df["Date"].values[1:]

# ── Quantile models (same return target) ──────────────────────────────────────
logger.info("Training XGBoost quantile models (Q10, Q90)...")
for alpha, tag in [(0.10, "q10"), (0.90, "q90")]:
    qm = xgb.XGBRegressor(
        objective="reg:quantileerror",
        quantile_alpha=alpha,
        n_estimators=best_params.get("n_estimators", 400),
        max_depth=best_params.get("max_depth", 5),
        learning_rate=best_params.get("learning_rate", 0.05),
        subsample=best_params.get("subsample", 0.9),
        colsample_bytree=best_params.get("colsample_bytree", 0.8),
        random_state=cfg.RANDOM_SEED,
        n_jobs=-1,
    )
    qm.fit(X_trainval, y_trainval_ret, sample_weight=sw_trainval)
    joblib.dump(qm, f"{cfg.OUTPUT_DIR}/xgboost_{tag}.pkl")
    if alpha == 0.10:
        xgb_q10      = qm
        xgb_pred_q10 = test_df[TARGET].values[:-1] * np.exp(qm.predict(X_test_xgb)[:-1])
    else:
        xgb_q90      = qm
        xgb_pred_q90 = test_df[TARGET].values[:-1] * np.exp(qm.predict(X_test_xgb)[:-1])
logger.info("Quantile models saved")

# Feature importance plot
feat_imp = pd.Series(xgb_model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=True)
fig, ax = plt.subplots(figsize=(10, max(6, len(FEATURE_COLS) * 0.4)))
feat_imp.plot(kind="barh", ax=ax, color="#1976D2", edgecolor="white")
ax.set_title("Feature Importance — XGBoost", fontsize=14, fontweight="bold")
ax.set_xlabel("F Score (Gain)")
ax.grid(True, alpha=0.3, axis="x")
plt.tight_layout()
plt.savefig(f"{cfg.FIGURE_DIR}/feature_importance_xgboost.png", dpi=150)
plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 6 — LSTM TRAINING
# ══════════════════════════════════════════════════════════════════════════════
logger.info("=== PHASE 6: LSTM TRAINING (Bidirectional, target = log return) ===")

# ── Feature scaling (MinMaxScaler on price-level features) ────────────────────
lstm_feature_cols = FEATURE_COLS + [TARGET]   # 27 + 1 = 28 columns
feature_scaler    = MinMaxScaler()
train_scaled = feature_scaler.fit_transform(train_df[lstm_feature_cols])
val_scaled   = feature_scaler.transform(val_df[lstm_feature_cols])
test_scaled  = feature_scaler.transform(test_df[lstm_feature_cols])

# ── Return target scaling (StandardScaler — returns are ~normally distributed) ─
return_scaler = StandardScaler()
train_ret_scaled = return_scaler.fit_transform(
    train_df[[TARGET_RETURN]].values).flatten()
val_ret_scaled   = return_scaler.transform(
    val_df[[TARGET_RETURN]].values).flatten()
test_ret_scaled  = return_scaler.transform(
    test_df[[TARGET_RETURN]].values).flatten()

# Persist scalers
joblib.dump(feature_scaler, f"{cfg.OUTPUT_DIR}/feature_scaler.pkl")
joblib.dump(return_scaler,  f"{cfg.OUTPUT_DIR}/target_scaler.pkl")   # replaces old level scaler
logger.info("feature_scaler.pkl and target_scaler.pkl (return scaler) saved")

# ── Sequence creation: X from scaled features, y from scaled returns ──────────
SEQ_LEN = cfg.SEQ_LEN
X_train_lstm, y_train_lstm = make_sequences_xy(train_scaled, train_ret_scaled, SEQ_LEN)
X_val_lstm,   y_val_lstm   = make_sequences_xy(val_scaled,   val_ret_scaled,   SEQ_LEN)
X_test_lstm,  y_test_lstm  = make_sequences_xy(test_scaled,  test_ret_scaled,  SEQ_LEN)
logger.info(f"LSTM shapes — Train: {X_train_lstm.shape} | Val: {X_val_lstm.shape} | Test: {X_test_lstm.shape}")

# ── Bidirectional LSTM architecture ──────────────────────────────────────────
n_features = X_train_lstm.shape[2]
lstm_model = Sequential([
    Input(shape=(SEQ_LEN, n_features)),
    Bidirectional(LSTM(128, return_sequences=True)),
    BatchNormalization(),
    Dropout(0.3),
    Bidirectional(LSTM(64, return_sequences=False)),
    BatchNormalization(),
    Dropout(0.2),
    Dense(32, activation="relu"),
    Dense(1),
], name="BiLSTM_USD_IDR_Return")
lstm_model.compile(optimizer=Adam(learning_rate=5e-4), loss="huber")
lstm_model.summary()

class EpochLogger(tf.keras.callbacks.Callback):
    """Print timestamped line at epoch start — prevents silent hang on Apple Silicon."""
    def on_epoch_begin(self, epoch, logs=None):
        del logs
        print(f"\n[{time.strftime('%H:%M:%S')}] Epoch {epoch + 1}/200 starting...",
              flush=True)

_es_patience  = 10 if FAST_MODE else 15
_rlr_patience = 5  if FAST_MODE else 7
callbacks = [
    EpochLogger(),
    EarlyStopping(monitor="val_loss", patience=_es_patience, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=_rlr_patience, min_lr=1e-6, verbose=1),
    ModelCheckpoint(f"{cfg.OUTPUT_DIR}/lstm_model.keras", monitor="val_loss",
                    save_best_only=True, verbose=0),
]
t0 = time.time()
history = lstm_model.fit(
    X_train_lstm, y_train_lstm,
    validation_data = (X_val_lstm, y_val_lstm),
    epochs          = 200,
    batch_size      = 64,
    callbacks       = callbacks,
    verbose         = 1,
)
lstm_train_time = time.time() - t0
logger.info(f"LSTM training done in {lstm_train_time:.1f}s")

# ── Evaluate: predict return → back-transform to level ────────────────────────
# y_test_lstm[i]  = scaled return at position SEQ_LEN+i (return from day SEQ_LEN+i → SEQ_LEN+i+1)
# level_pred[i]   = test_df[TARGET].values[SEQ_LEN+i] * exp(return_pred[i])
# actual level[i] = test_df[TARGET].values[SEQ_LEN+i+1]
t0 = time.time()
lstm_return_scaled = lstm_model.predict(X_test_lstm)
lstm_infer_time    = (time.time() - t0) * 1000

lstm_return_pred   = return_scaler.inverse_transform(lstm_return_scaled).flatten()

# Drop last LSTM prediction: it would require test_df[TARGET].values[N_test]
# which is outside the test split — the next-day actual simply doesn't exist.
n_test_valid     = len(lstm_return_pred) - 1

prev_levels_lstm   = test_df[TARGET].values[SEQ_LEN: SEQ_LEN + n_test_valid]
next_levels_lstm   = test_df[TARGET].values[SEQ_LEN + 1: SEQ_LEN + 1 + n_test_valid]

lstm_pred_test     = prev_levels_lstm * np.exp(lstm_return_pred[:n_test_valid])
y_test_lstm_actual = next_levels_lstm

# ── Align XGBoost with LSTM window ────────────────────────────────────────────
xgb_pred_aligned   = xgb_pred_test[SEQ_LEN: SEQ_LEN + n_test_valid]
xgb_q10_aligned    = xgb_pred_q10[SEQ_LEN:  SEQ_LEN + n_test_valid]
xgb_q90_aligned    = xgb_pred_q90[SEQ_LEN:  SEQ_LEN + n_test_valid]
test_dates_aligned = test_df["Date"].values[SEQ_LEN + 1: SEQ_LEN + 1 + n_test_valid]

logger.info(f"Aligned test rows: {len(y_test_lstm_actual)}")

# Loss curve
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(history.history["loss"],     label="Train Loss", color="#1565C0", linewidth=1.5)
ax.plot(history.history["val_loss"], label="Val Loss",   color="#E53935", linewidth=1.5, linestyle="--")
ax.set_title("LSTM Training & Validation Loss", fontsize=14, fontweight="bold")
ax.set_xlabel("Epoch"); ax.set_ylabel("MSE Loss")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{cfg.FIGURE_DIR}/lstm_loss_curve.png", dpi=150)
plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 7 — ENSEMBLE META-LEARNER  (XGBoost + LSTM → Ridge)
# ══════════════════════════════════════════════════════════════════════════════
logger.info("=== PHASE 7: ENSEMBLE META-LEARNER ===")

# ── Val: XGBoost returns → level predictions ──────────────────────────────────
xgb_val_ret     = xgb_model.predict(X_val_xgb)
xgb_val_level   = val_df[TARGET].values[:-1] * np.exp(xgb_val_ret[:-1])  # aligned with next-day actuals

# ── Val: LSTM returns → level predictions ─────────────────────────────────────
lstm_val_scaled_  = lstm_model.predict(X_val_lstm)
lstm_val_ret      = return_scaler.inverse_transform(lstm_val_scaled_).flatten()

# Drop last LSTM val prediction (no "next" actual price inside val split)
n_val_valid       = len(lstm_val_ret) - 1
prev_lev_val      = val_df[TARGET].values[SEQ_LEN: SEQ_LEN + n_val_valid]
lstm_val_level    = prev_lev_val * np.exp(lstm_val_ret[:n_val_valid])

# Ground-truth next-day levels aligned with LSTM val window
y_val_lstm_true   = val_df[TARGET].values[SEQ_LEN + 1: SEQ_LEN + 1 + n_val_valid]

# Align XGBoost val to same window (xgb_val_level has N_val-1 elements)
xgb_val_aligned_  = xgb_val_level[SEQ_LEN: SEQ_LEN + n_val_valid]

# ── Ridge meta-learner on level predictions ───────────────────────────────────
meta_X_val  = np.column_stack([xgb_val_aligned_, lstm_val_level])
meta_model  = Ridge(alpha=0.1).fit(meta_X_val, y_val_lstm_true)
joblib.dump(meta_model, f"{cfg.OUTPUT_DIR}/ensemble_meta_model.pkl")

meta_X_test   = np.column_stack([xgb_pred_aligned, lstm_pred_test])
ensemble_pred = meta_model.predict(meta_X_test)
logger.info("Ensemble meta-learner trained and saved")

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 8 — EVALUATION
# ══════════════════════════════════════════════════════════════════════════════
logger.info("=== PHASE 8: EVALUATION ===")

res_xgb      = evaluate(y_test_lstm_actual,  xgb_pred_aligned, "XGBoost")
res_lstm     = evaluate(y_test_lstm_actual,   lstm_pred_test,   "LSTM")
res_ensemble = evaluate(y_test_lstm_actual,   ensemble_pred,    "Ensemble (XGB+LSTM)")

for res, tt, it in [
    (res_xgb,      xgb_train_time,  xgb_infer_time),
    (res_lstm,     lstm_train_time, lstm_infer_time),
    (res_ensemble, 0.0,             0.0),
]:
    res["Training_Time_s"]    = round(tt, 2)
    res["Inference_Time_ms"]  = round(it, 4)

eval_df = pd.DataFrame([res_xgb, res_lstm, res_ensemble])
eval_df.to_csv(f"{cfg.OUTPUT_DIR}/evaluation_results.csv", index=False)

comparison = pd.DataFrame([
    {"Metric": "MAE",                 "XGBoost": res_xgb["MAE"],        "LSTM": res_lstm["MAE"],        "Ensemble": res_ensemble["MAE"]},
    {"Metric": "RMSE",                "XGBoost": res_xgb["RMSE"],       "LSTM": res_lstm["RMSE"],       "Ensemble": res_ensemble["RMSE"]},
    {"Metric": "MAPE (%)",            "XGBoost": res_xgb["MAPE (%)"],   "LSTM": res_lstm["MAPE (%)"],   "Ensemble": res_ensemble["MAPE (%)"]},
    {"Metric": "R²",                  "XGBoost": res_xgb["R2"],         "LSTM": res_lstm["R2"],         "Ensemble": res_ensemble["R2"]},
    {"Metric": "DA (%)",              "XGBoost": res_xgb["DA (%)"],     "LSTM": res_lstm["DA (%)"],     "Ensemble": res_ensemble["DA (%)"]},
    {"Metric": "Training Time (s)",   "XGBoost": xgb_train_time,        "LSTM": lstm_train_time,        "Ensemble": 0},
    {"Metric": "Inference Time (ms)", "XGBoost": round(xgb_infer_time, 4), "LSTM": round(lstm_infer_time, 4), "Ensemble": 0},
])
comparison.to_csv(f"{cfg.OUTPUT_DIR}/comparison_table.csv", index=False)
logger.info(f"Evaluation results:\n{eval_df[['Model','MAE','RMSE','MAPE (%)','R2','DA (%)']].to_string(index=False)}")

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 9 — CROSS-VALIDATION STRATEGY COMPARISON
#
# Two strategies are compared side-by-side:
#   A) Expanding Window (TimeSeriesSplit) — sklearn default
#      Pro : simple, train grows over time
#      Con : early folds have very little training data
#   B) Blocked TimeSeriesSplit (fixed-size blocks, purge_gap=5)
#      Pro : each fold has similar train size → fairer comparison
#      Con : first fold cannot use all historical data
#
# Both use the same XGBoost factory (best_params from GridSearchCV).
# ══════════════════════════════════════════════════════════════════════════════
logger.info("=== PHASE 9A: WALK-FORWARD VALIDATION — EXPANDING WINDOW (TimeSeriesSplit) ===")

def xgb_factory(X_tr, y_tr):
    m = xgb.XGBRegressor(**best_params, objective="reg:squarederror",
                          random_state=cfg.RANDOM_SEED, n_jobs=-1)
    m.fit(X_tr, y_tr)
    return m

# Strategy A — Expanding window
wf_expanding = walk_forward_validate(
    fe, FEATURE_COLS, TARGET, xgb_factory,
    n_splits=5, strategy="expanding",
)
wf_expanding["CV_Strategy"] = "Expanding"
wf_expanding.to_csv(f"{cfg.OUTPUT_DIR}/walk_forward_results.csv", index=False)
logger.info(f"Expanding WF:\n{wf_expanding[['Model','MAPE (%)','DA (%)','N_Train','Test_Start','Test_End']].to_string(index=False)}")

logger.info("=== PHASE 9B: WALK-FORWARD VALIDATION — BLOCKED TimeSeriesSplit ===")

# Strategy B — Blocked (fixed block size, purge 5 rows to prevent leakage)
wf_blocked = walk_forward_validate(
    fe, FEATURE_COLS, TARGET, xgb_factory,
    n_splits=5, strategy="blocked", purge_gap=5,
)
wf_blocked["CV_Strategy"] = "Blocked"
wf_blocked.to_csv(f"{cfg.OUTPUT_DIR}/walk_forward_blocked_results.csv", index=False)
logger.info(f"Blocked WF:\n{wf_blocked[['Model','MAPE (%)','DA (%)','N_Train','Test_Start','Test_End']].to_string(index=False)}")

# Combined comparison table
wf_df = pd.concat([wf_expanding, wf_blocked], ignore_index=True)
wf_summary = wf_df.groupby("CV_Strategy")[["MAPE (%)", "RMSE", "DA (%)"]].agg(["mean", "std"]).round(4)
logger.info(f"CV Strategy Comparison (mean ± std):\n{wf_summary.to_string()}")

# CV Comparison chart
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, metric, ylabel in zip(axes, ["MAPE (%)", "RMSE", "DA (%)"], ["MAPE %", "IDR", "%"]):
    for strategy, color in [("Expanding", "#1976D2"), ("Blocked", "#E53935")]:
        subset = wf_df[wf_df["CV_Strategy"] == strategy]
        ax.plot(subset["Model"], subset[metric], marker="o", label=strategy,
                color=color, linewidth=1.5, markersize=6)
    ax.set_title(f"{metric} per Fold", fontsize=11, fontweight="bold")
    ax.set_ylabel(ylabel); ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3); ax.tick_params(axis="x", rotation=30)
plt.suptitle("CV Strategy: Expanding vs Blocked TimeSeriesSplit", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{cfg.FIGURE_DIR}/cv_strategy_comparison.png", dpi=150)
plt.close()
logger.info("cv_strategy_comparison.png saved")

# ── keep wf_df pointing to expanding for the rest of the script ───────────
wf_df = wf_expanding

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 9C — PREDICT STEP TEST (Recursive Evaluation on Test Set)
#
# Standard test evaluation uses "teacher forcing" — actual lag values from the
# dataset feed the next prediction.
# Here we simulate TRUE deployment: each prediction uses the PREVIOUS
# PREDICTION (not the actual value) as the next Lag_1 input.
# This gives a more honest performance estimate.
# ══════════════════════════════════════════════════════════════════════════════
logger.info("=== PHASE 9C: PREDICT STEP TEST — RECURSIVE EVALUATION ===")

RAW_COLS = ["Date", "USD_IDR", "BI_Rate", "Inflation", "Gold_Price", "Oil_Price"]

step_test_df = predict_step_test(
    xgb_model    = xgb_model,
    df_fe        = fe[RAW_COLS],         # pass raw columns so lags are rebuilt correctly
    feature_cols = FEATURE_COLS,
    train_end_idx = n_train + n_val,      # test starts here
    xgb_q10      = xgb_q10,
    xgb_q90      = xgb_q90,
)
step_test_df.to_csv(f"{cfg.OUTPUT_DIR}/predict_step_test_results.csv", index=False)
logger.info(f"Predict Step Test — {len(step_test_df)} rows saved")

if not step_test_df.empty:
    step_mae  = step_test_df["Error"].abs().mean()
    step_mape = (step_test_df["Error"].abs() / step_test_df["Actual"]).mean() * 100
    logger.info(f"Recursive MAE : {step_mae:.2f} IDR   (teacher-forcing MAE: {res_xgb['MAE']:.2f})")
    logger.info(f"Recursive MAPE: {step_mape:.4f}%   (teacher-forcing MAPE: {res_xgb['MAPE (%)']:.4f}%)")

    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    axes[0].fill_between(step_test_df["Date"], step_test_df["CI_Low"], step_test_df["CI_High"],
                         alpha=0.2, color="#F57C00", label="80% CI")
    axes[0].plot(step_test_df["Date"], step_test_df["Actual"],       label="Actual",              color="#1565C0", linewidth=1.5)
    axes[0].plot(step_test_df["Date"], step_test_df["USD_IDR_Pred"], label="Recursive Prediction", color="#F57C00", linewidth=1.2, linestyle="--")
    axes[0].set_title("XGBoost — Recursive Step-by-Step Test Prediction", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("USD/IDR"); axes[0].legend(fontsize=9); axes[0].grid(True, alpha=0.3)

    axes[1].bar(range(len(step_test_df)), step_test_df["Error"], color=np.where(step_test_df["Error"] > 0, "#E53935", "#1976D2"), alpha=0.7)
    axes[1].axhline(0, color="black", linewidth=1)
    axes[1].set_title("Prediction Error per Step (Actual − Predicted)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Test Step"); axes[1].set_ylabel("Error (IDR)")
    axes[1].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(f"{cfg.FIGURE_DIR}/predict_step_test.png", dpi=150)
    plt.close()
    logger.info("predict_step_test.png saved")

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 9D — MULTI-STEP FUTURE FORECAST  (next 14 days)
# ══════════════════════════════════════════════════════════════════════════════
logger.info("=== PHASE 9D: MULTI-STEP FUTURE FORECAST (14 days ahead) ===")

multistep_df = predict_multistep_xgb(
    xgb_model    = xgb_model,
    df_raw       = df[RAW_COLS],          # full raw dataset
    feature_cols = FEATURE_COLS,
    n_steps      = 14,
    us_fed_rate  = cfg.US_FED_RATE,
    xgb_q10      = xgb_q10,
    xgb_q90      = xgb_q90,
)
multistep_df.to_csv(f"{cfg.OUTPUT_DIR}/multistep_forecast_14d.csv", index=False)
logger.info(f"14-day forecast:\n{multistep_df[['Date','USD_IDR_Pred','CI_Low','CI_High']].to_string(index=False)}")

fig, ax = plt.subplots(figsize=(14, 5))
hist_tail = df.tail(60)
ax.plot(hist_tail["Date"], hist_tail["USD_IDR"],     label="Historical (last 60d)", color="#1565C0", linewidth=1.5)
ax.fill_between(multistep_df["Date"], multistep_df["CI_Low"], multistep_df["CI_High"],
                alpha=0.2, color="#F57C00", label="80% CI")
ax.plot(multistep_df["Date"], multistep_df["USD_IDR_Pred"], label="14-day Forecast",
        color="#F57C00", linewidth=2, marker="o", markersize=5)
ax.axvline(df["Date"].iloc[-1], color="#718096", linestyle="--", linewidth=1, alpha=0.7,
           label="Today")
ax.set_title("XGBoost — 14-Day Recursive Multi-Step Forecast", fontsize=13, fontweight="bold")
ax.set_xlabel("Date"); ax.set_ylabel("USD/IDR")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{cfg.FIGURE_DIR}/multistep_forecast.png", dpi=150)
plt.close()
logger.info("multistep_forecast.png saved")

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 10 — RESIDUAL DIAGNOSTICS
# ══════════════════════════════════════════════════════════════════════════════
logger.info("=== PHASE 10: RESIDUAL DIAGNOSTICS ===")

xgb_errors  = y_test_lstm_actual - xgb_pred_aligned
lstm_errors = y_test_lstm_actual  - lstm_pred_test
ens_errors  = y_test_lstm_actual  - ensemble_pred

try:
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    plot_acf(lstm_errors,  lags=40, ax=axes[0, 0], title="ACF — LSTM Residuals")
    plot_pacf(lstm_errors, lags=40, ax=axes[0, 1], title="PACF — LSTM Residuals", method="ywm")
    plot_acf(xgb_errors,   lags=40, ax=axes[1, 0], title="ACF — XGBoost Residuals")
    plot_pacf(xgb_errors,  lags=40, ax=axes[1, 1], title="PACF — XGBoost Residuals", method="ywm")
    plt.suptitle("Residual Diagnostics — ACF / PACF", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{cfg.FIGURE_DIR}/residual_diagnostics.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("residual_diagnostics.png saved")
except ImportError:
    logger.warning("statsmodels not installed — skipping ACF/PACF (pip install statsmodels)")

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 11 — VISUALIZATIONS
# ══════════════════════════════════════════════════════════════════════════════
logger.info("=== PHASE 11: VISUALIZATIONS ===")

# Actual vs Predicted — XGBoost with 80% CI
fig, ax = plt.subplots(figsize=(14, 5))
ax.fill_between(test_dates_aligned, xgb_q10_aligned, xgb_q90_aligned,
                alpha=0.2, color="#F57C00", label="80% CI")
ax.plot(test_dates_aligned, y_test_lstm_actual, label="Actual",            color="#1565C0", linewidth=1.5)
ax.plot(test_dates_aligned, xgb_pred_aligned,   label="XGBoost Predicted", color="#F57C00", linewidth=1.2, linestyle="--")
ax.set_title("Actual vs Predicted — XGBoost (80% CI)", fontsize=13, fontweight="bold")
ax.set_xlabel("Date"); ax.set_ylabel("USD/IDR")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{cfg.FIGURE_DIR}/actual_vs_pred_xgboost.png", dpi=150)
plt.close()

# Actual vs Predicted — LSTM
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(test_dates_aligned, y_test_lstm_actual, label="Actual",         color="#1565C0", linewidth=1.5)
ax.plot(test_dates_aligned, lstm_pred_test,     label="LSTM Predicted", color="#6A1B9A", linewidth=1.2, linestyle="--")
ax.set_title("Actual vs Predicted — LSTM", fontsize=13, fontweight="bold")
ax.set_xlabel("Date"); ax.set_ylabel("USD/IDR")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{cfg.FIGURE_DIR}/actual_vs_pred_lstm.png", dpi=150)
plt.close()

# Actual vs Predicted — Ensemble
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(test_dates_aligned, y_test_lstm_actual, label="Actual",             color="#1565C0", linewidth=1.5)
ax.plot(test_dates_aligned, ensemble_pred,      label="Ensemble Predicted", color="#00897B", linewidth=1.2, linestyle="--")
ax.set_title("Actual vs Predicted — Ensemble (XGBoost + LSTM)", fontsize=13, fontweight="bold")
ax.set_xlabel("Date"); ax.set_ylabel("USD/IDR")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{cfg.FIGURE_DIR}/actual_vs_pred_ensemble.png", dpi=150)
plt.close()

# Error distribution
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, errors, label, color in zip(
    axes,
    [xgb_errors, lstm_errors, ens_errors],
    ["XGBoost", "LSTM", "Ensemble"],
    ["#F57C00", "#6A1B9A", "#00897B"],
):
    ax.hist(errors, bins=50, color=color, edgecolor="white", alpha=0.85)
    ax.axvline(0, color="red", linewidth=1.5, linestyle="--")
    ax.set_title(f"Error Distribution — {label}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Prediction Error (IDR)"); ax.set_ylabel("Frequency")
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{cfg.FIGURE_DIR}/error_distribution.png", dpi=150)
plt.close()

# Walk-Forward chart
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
wf_labels = wf_df["Model"].tolist()
axes[0].bar(wf_labels, wf_df["MAPE (%)"], color="#1976D2", edgecolor="white", alpha=0.85)
axes[0].axhline(res_xgb["MAPE (%)"], color="red", linewidth=1.5, linestyle="--", label="Single-split MAPE")
axes[0].set_title("Walk-Forward MAPE per Fold", fontsize=12, fontweight="bold")
axes[0].set_ylabel("MAPE (%)"); axes[0].legend(); axes[0].grid(True, alpha=0.3, axis="y")
axes[1].bar(wf_labels, wf_df["DA (%)"], color="#43A047", edgecolor="white", alpha=0.85)
axes[1].set_title("Walk-Forward Direction Accuracy per Fold", fontsize=12, fontweight="bold")
axes[1].set_ylabel("DA (%)"); axes[1].set_ylim(0, 100); axes[1].grid(True, alpha=0.3, axis="y")
plt.suptitle("Walk-Forward Cross-Validation (XGBoost, 5 Folds)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{cfg.FIGURE_DIR}/walk_forward_validation.png", dpi=150)
plt.close()

# Summary Dashboard
fig = plt.figure(figsize=(20, 10))
gs_fig = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

ax1 = fig.add_subplot(gs_fig[0, 0])
x = np.arange(2); w = 0.25
ax1.bar(x - w,   [res_xgb["MAE"],      res_xgb["RMSE"]],      w, label="XGBoost",  color="#F57C00", alpha=0.85)
ax1.bar(x,       [res_lstm["MAE"],     res_lstm["RMSE"]],     w, label="LSTM",     color="#6A1B9A", alpha=0.85)
ax1.bar(x + w,   [res_ensemble["MAE"], res_ensemble["RMSE"]], w, label="Ensemble", color="#00897B", alpha=0.85)
ax1.set_xticks(x); ax1.set_xticklabels(["MAE", "RMSE"])
ax1.set_title("MAE & RMSE", fontsize=10, fontweight="bold")
ax1.legend(fontsize=7); ax1.grid(True, alpha=0.3, axis="y")

ax2 = fig.add_subplot(gs_fig[0, 1])
ax2.bar(["XGBoost", "LSTM", "Ensemble"],
        [res_xgb["R2"], res_lstm["R2"], res_ensemble["R2"]],
        color=["#F57C00", "#6A1B9A", "#00897B"], alpha=0.85)
ax2.set_title("R² Score", fontsize=10, fontweight="bold")
ax2.grid(True, alpha=0.3, axis="y")

ax3 = fig.add_subplot(gs_fig[0, 2])
ax3.bar(["XGBoost", "LSTM", "Ensemble"],
        [res_xgb["DA (%)"], res_lstm["DA (%)"], res_ensemble["DA (%)"]],
        color=["#F57C00", "#6A1B9A", "#00897B"], alpha=0.85)
ax3.set_title("Direction Accuracy (%)", fontsize=10, fontweight="bold")
ax3.set_ylim(0, 100); ax3.grid(True, alpha=0.3, axis="y")

ax4 = fig.add_subplot(gs_fig[1, :2])
ax4.plot(test_dates_aligned, y_test_lstm_actual, label="Actual",   color="#1565C0", linewidth=1.3)
ax4.plot(test_dates_aligned, xgb_pred_aligned,   label="XGBoost",  color="#F57C00", linewidth=1.0, linestyle="--")
ax4.plot(test_dates_aligned, lstm_pred_test,      label="LSTM",     color="#6A1B9A", linewidth=1.0, linestyle=":")
ax4.plot(test_dates_aligned, ensemble_pred,       label="Ensemble", color="#00897B", linewidth=1.0, linestyle="-.")
ax4.set_title("Test Set: Actual vs All Models", fontsize=10, fontweight="bold")
ax4.legend(fontsize=7); ax4.grid(True, alpha=0.3)

ax5 = fig.add_subplot(gs_fig[1, 2])
ax5.hist(xgb_errors,  bins=40, color="#F57C00", alpha=0.5, label="XGBoost")
ax5.hist(lstm_errors, bins=40, color="#6A1B9A", alpha=0.5, label="LSTM")
ax5.hist(ens_errors,  bins=40, color="#00897B", alpha=0.5, label="Ensemble")
ax5.axvline(0, color="red", linewidth=1.2, linestyle="--")
ax5.set_title("Error Distribution", fontsize=10, fontweight="bold")
ax5.legend(fontsize=7); ax5.grid(True, alpha=0.3)

plt.suptitle("USD/IDR Forecasting — Model Comparison Dashboard", fontsize=14, fontweight="bold")
plt.savefig(f"{cfg.FIGURE_DIR}/summary_dashboard.png", dpi=150, bbox_inches="tight")
plt.close()
logger.info("All visualizations saved")

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 12 — SAVE MODEL CONFIG  (required by app.py & api.py for inference)
# ══════════════════════════════════════════════════════════════════════════════
model_config = {
    "seq_len":           cfg.SEQ_LEN,
    "feature_cols":      FEATURE_COLS,
    "lstm_feature_cols": lstm_feature_cols,
    "target":            cfg.TARGET,
    "us_fed_rate":       cfg.US_FED_RATE,
}
with open(f"{cfg.OUTPUT_DIR}/model_config.json", "w") as f:
    json.dump(model_config, f, indent=2)
logger.info(f"model_config.json saved — {len(FEATURE_COLS)} features, seq_len={cfg.SEQ_LEN}")

# ══════════════════════════════════════════════════════════════════════════════
# DONE
# ══════════════════════════════════════════════════════════════════════════════
logger.info("=" * 60)
logger.info("ALL PHASES COMPLETE")
logger.info("=" * 60)
print(eval_df[["Model", "MAE", "RMSE", "MAPE (%)", "R2", "DA (%)"]].to_string(index=False))
