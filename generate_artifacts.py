# -*- coding: utf-8 -*-
"""
Generate remaining training artifacts from saved XGBoost model.

Run this when LSTM training is unavailable (macOS TF issue) to produce
all CSV outputs and figures needed by the Streamlit dashboard.

Usage:
  python generate_artifacts.py
"""

import os, json, logging, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import joblib

from src.config import cfg
from src.features import build_features
from src.evaluation import evaluate, walk_forward_validate, BlockedTimeSeriesSplit
from src.inference import predict_multistep_xgb, predict_step_test

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")

os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
os.makedirs(cfg.FIGURE_DIR, exist_ok=True)

# ── Load data & saved model ────────────────────────────────────────────────
logger.info("Loading dataset and saved XGBoost model...")
df = pd.read_csv(cfg.DATASET_PATH)
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)
df.ffill(inplace=True); df.bfill(inplace=True)

fe = build_features(df)
fe.to_csv(f"{cfg.OUTPUT_DIR}/modeling_dataset.csv", index=False)

FEATURE_COLS  = [c for c in cfg.FEATURE_COLS if c in fe.columns]
TARGET        = cfg.TARGET
TARGET_RETURN = cfg.TARGET_RETURN

n       = len(fe)
n_train = int(n * cfg.TRAIN_RATIO)
n_val   = int(n * cfg.VAL_RATIO)
train_df = fe.iloc[:n_train].copy()
val_df   = fe.iloc[n_train: n_train + n_val].copy()
test_df  = fe.iloc[n_train + n_val:].copy()

for name, split in [("train", train_df), ("validation", val_df), ("test", test_df)]:
    split.to_csv(f"{cfg.OUTPUT_DIR}/{name}.csv", index=False)
logger.info(f"Split: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")

xgb_model = joblib.load(f"{cfg.OUTPUT_DIR}/xgboost_model.pkl")
xgb_q10   = joblib.load(f"{cfg.OUTPUT_DIR}/xgboost_q10.pkl")
xgb_q90   = joblib.load(f"{cfg.OUTPUT_DIR}/xgboost_q90.pkl")
logger.info("XGBoost models loaded")

with open(f"{cfg.OUTPUT_DIR}/best_xgboost_parameters.json") as f:
    best_params = json.load(f)

# ── Evaluate XGBoost on test set ───────────────────────────────────────────
logger.info("Evaluating XGBoost on test set...")
X_test_xgb = test_df[FEATURE_COLS]

xgb_return_pred = xgb_model.predict(X_test_xgb)
xgb_pred_test   = test_df[TARGET].values[:-1] * np.exp(xgb_return_pred[:-1])
y_test_actual   = test_df[TARGET].values[1:]
test_dates      = test_df["Date"].values[1:]

xgb_pred_q10 = test_df[TARGET].values[:-1] * np.exp(xgb_q10.predict(X_test_xgb)[:-1])
xgb_pred_q90 = test_df[TARGET].values[:-1] * np.exp(xgb_q90.predict(X_test_xgb)[:-1])

res_xgb = evaluate(y_test_actual, xgb_pred_test, "XGBoost")
res_xgb["Training_Time_s"]   = 0.0
res_xgb["Inference_Time_ms"] = 0.0
logger.info(f"XGBoost Test: MAE={res_xgb['MAE']:.1f}  MAPE={res_xgb['MAPE (%)']:.4f}%  R²={res_xgb['R2']:.4f}  DA={res_xgb['DA (%)']}%")

eval_df = pd.DataFrame([res_xgb])
eval_df.to_csv(f"{cfg.OUTPUT_DIR}/evaluation_results.csv", index=False)

comparison = pd.DataFrame([
    {"Metric": "MAE",                 "XGBoost": res_xgb["MAE"]},
    {"Metric": "RMSE",                "XGBoost": res_xgb["RMSE"]},
    {"Metric": "MAPE (%)",            "XGBoost": res_xgb["MAPE (%)"]},
    {"Metric": "R²",                  "XGBoost": res_xgb["R2"]},
    {"Metric": "DA (%)",              "XGBoost": res_xgb["DA (%)"]},
])
comparison.to_csv(f"{cfg.OUTPUT_DIR}/comparison_table.csv", index=False)
logger.info("Evaluation CSVs saved")

# ── Walk-Forward Validation ────────────────────────────────────────────────
logger.info("Running Walk-Forward Validation (expanding + blocked)...")
import xgboost as xgb_lib

def xgb_factory(X_tr, y_tr):
    m = xgb_lib.XGBRegressor(**best_params, objective="reg:squarederror",
                              random_state=cfg.RANDOM_SEED, n_jobs=-1)
    m.fit(X_tr, y_tr)
    return m

wf_expanding = walk_forward_validate(fe, FEATURE_COLS, TARGET, xgb_factory, n_splits=5, strategy="expanding")
wf_expanding["CV_Strategy"] = "Expanding"
wf_expanding.to_csv(f"{cfg.OUTPUT_DIR}/walk_forward_results.csv", index=False)

wf_blocked = walk_forward_validate(fe, FEATURE_COLS, TARGET, xgb_factory, n_splits=5, strategy="blocked", purge_gap=5)
wf_blocked["CV_Strategy"] = "Blocked"
wf_blocked.to_csv(f"{cfg.OUTPUT_DIR}/walk_forward_blocked_results.csv", index=False)
logger.info("Walk-Forward CSVs saved")

# ── Predict Step Test ──────────────────────────────────────────────────────
logger.info("Running recursive step test...")
RAW_COLS = ["Date", "USD_IDR", "BI_Rate", "Inflation", "Gold_Price", "Oil_Price"]
step_test_df = predict_step_test(
    xgb_model=xgb_model, df_fe=fe[RAW_COLS],
    feature_cols=FEATURE_COLS, train_end_idx=n_train + n_val,
    xgb_q10=xgb_q10, xgb_q90=xgb_q90,
)
step_test_df.to_csv(f"{cfg.OUTPUT_DIR}/predict_step_test_results.csv", index=False)
if not step_test_df.empty:
    step_mape = (step_test_df["Error"].abs() / step_test_df["Actual"]).mean() * 100
    logger.info(f"Recursive MAPE: {step_mape:.4f}%  (teacher-forcing MAPE: {res_xgb['MAPE (%)']:.4f}%)")

# ── 14-Day Forecast ────────────────────────────────────────────────────────
logger.info("Generating 14-day forecast...")
multistep_df = predict_multistep_xgb(
    xgb_model=xgb_model, df_raw=df[RAW_COLS],
    feature_cols=FEATURE_COLS, n_steps=14,
    us_fed_rate=cfg.US_FED_RATE, xgb_q10=xgb_q10, xgb_q90=xgb_q90,
)
multistep_df.to_csv(f"{cfg.OUTPUT_DIR}/multistep_forecast_14d.csv", index=False)
logger.info("14-day forecast saved")

# ── Visualizations ─────────────────────────────────────────────────────────
logger.info("Generating figures...")

# Feature importance
feat_imp = pd.Series(xgb_model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=True)
fig, ax = plt.subplots(figsize=(10, max(6, len(FEATURE_COLS) * 0.4)))
feat_imp.plot(kind="barh", ax=ax, color="#1976D2", edgecolor="white")
ax.set_title("Feature Importance — XGBoost", fontsize=14, fontweight="bold")
ax.set_xlabel("F Score (Gain)"); ax.grid(True, alpha=0.3, axis="x")
plt.tight_layout()
plt.savefig(f"{cfg.FIGURE_DIR}/feature_importance_xgboost.png", dpi=150)
plt.close()

# Actual vs Predicted
xgb_errors = y_test_actual - xgb_pred_test
fig, ax = plt.subplots(figsize=(14, 5))
ax.fill_between(test_dates, xgb_pred_q10, xgb_pred_q90, alpha=0.2, color="#F57C00", label="80% CI")
ax.plot(test_dates, y_test_actual, label="Actual", color="#1565C0", linewidth=1.5)
ax.plot(test_dates, xgb_pred_test, label="XGBoost Predicted", color="#F57C00", linewidth=1.2, linestyle="--")
ax.set_title("Actual vs Predicted — XGBoost (80% CI)", fontsize=13, fontweight="bold")
ax.set_xlabel("Date"); ax.set_ylabel("USD/IDR"); ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig(f"{cfg.FIGURE_DIR}/actual_vs_pred_xgboost.png", dpi=150); plt.close()

# Error distribution
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(xgb_errors, bins=50, color="#F57C00", edgecolor="white", alpha=0.85)
ax.axvline(0, color="red", linewidth=1.5, linestyle="--")
ax.set_title("Error Distribution — XGBoost", fontsize=12, fontweight="bold")
ax.set_xlabel("Prediction Error (IDR)"); ax.set_ylabel("Frequency"); ax.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig(f"{cfg.FIGURE_DIR}/error_distribution.png", dpi=150); plt.close()

# Walk-forward chart
wf_df = wf_expanding
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
folds = wf_df["Model"].tolist()
axes[0].bar(folds, wf_df["MAPE (%)"], color="#1976D2", edgecolor="white", alpha=0.85)
axes[0].axhline(res_xgb["MAPE (%)"], color="red", linewidth=1.5, linestyle="--",
                label=f"Single-split: {res_xgb['MAPE (%)']:.4f}%")
axes[0].set_title("Walk-Forward MAPE per Fold", fontsize=12, fontweight="bold")
axes[0].set_ylabel("MAPE (%)"); axes[0].legend(); axes[0].grid(True, alpha=0.3, axis="y")
axes[1].bar(folds, wf_df["DA (%)"], color="#43A047", edgecolor="white", alpha=0.85)
axes[1].set_title("Walk-Forward Direction Accuracy per Fold", fontsize=12, fontweight="bold")
axes[1].set_ylabel("DA (%)"); axes[1].set_ylim(0, 100); axes[1].grid(True, alpha=0.3, axis="y")
plt.suptitle("Walk-Forward Cross-Validation (XGBoost, 5 Folds)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{cfg.FIGURE_DIR}/walk_forward_validation.png", dpi=150); plt.close()

# Multistep forecast chart
fig, ax = plt.subplots(figsize=(14, 5))
hist_tail = df.tail(60)
ax.plot(hist_tail["Date"], hist_tail["USD_IDR"], label="Historical (last 60d)", color="#1565C0", linewidth=1.5)
ax.fill_between(multistep_df["Date"], multistep_df["CI_Low"], multistep_df["CI_High"],
                alpha=0.2, color="#F57C00", label="80% CI")
ax.plot(multistep_df["Date"], multistep_df["USD_IDR_Pred"], label="14-day Forecast",
        color="#F57C00", linewidth=2, marker="o", markersize=5)
ax.axvline(df["Date"].iloc[-1], color="#718096", linestyle="--", linewidth=1, alpha=0.7, label="Today")
ax.set_title("XGBoost — 14-Day Recursive Multi-Step Forecast", fontsize=13, fontweight="bold")
ax.set_xlabel("Date"); ax.set_ylabel("USD/IDR"); ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig(f"{cfg.FIGURE_DIR}/multistep_forecast.png", dpi=150); plt.close()

# Summary Dashboard
fig = plt.figure(figsize=(20, 8))
gs_fig = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)
ax1 = fig.add_subplot(gs_fig[0, :2])
ax1.plot(test_dates, y_test_actual, label="Actual", color="#1565C0", linewidth=1.3)
ax1.plot(test_dates, xgb_pred_test, label="XGBoost", color="#F57C00", linewidth=1.0, linestyle="--")
ax1.fill_between(test_dates, xgb_pred_q10, xgb_pred_q90, alpha=0.15, color="#F57C00", label="80% CI")
ax1.set_title("Test Set: Actual vs XGBoost Prediction", fontsize=10, fontweight="bold")
ax1.legend(fontsize=7); ax1.grid(True, alpha=0.3)
ax2 = fig.add_subplot(gs_fig[0, 2])
metrics = ["MAE", "RMSE", "MAPE (%)"]
vals    = [res_xgb["MAE"], res_xgb["RMSE"], res_xgb["MAPE (%)"]]
ax2.bar(metrics, vals, color=["#F57C00", "#1565C0", "#43A047"], alpha=0.85)
ax2.set_title("Test Metrics", fontsize=10, fontweight="bold"); ax2.grid(True, alpha=0.3, axis="y")
for bar, v in zip(ax2.patches, vals):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{v:.2f}",
             ha="center", va="bottom", fontsize=8)
ax3 = fig.add_subplot(gs_fig[1, :2])
ax3.hist(xgb_errors, bins=50, color="#F57C00", edgecolor="white", alpha=0.85)
ax3.axvline(0, color="red", linewidth=1.5, linestyle="--")
ax3.set_title("Error Distribution", fontsize=10, fontweight="bold"); ax3.grid(True, alpha=0.3)
ax4 = fig.add_subplot(gs_fig[1, 2])
ax4.bar(folds, wf_df["DA (%)"], color="#43A047", alpha=0.85)
ax4.axhline(50, color="#718096", linewidth=1, linestyle=":", alpha=0.5, label="Random 50%")
ax4.set_title(f"DA per Fold  R²={res_xgb['R2']:.3f}", fontsize=10, fontweight="bold")
ax4.set_ylim(0, 100); ax4.legend(fontsize=7); ax4.grid(True, alpha=0.3, axis="y")
plt.suptitle("USD/IDR Forecasting — Model Dashboard (XGBoost)", fontsize=14, fontweight="bold")
plt.savefig(f"{cfg.FIGURE_DIR}/summary_dashboard.png", dpi=150, bbox_inches="tight")
plt.close()

logger.info("All figures saved")

# ── Residual Diagnostics ───────────────────────────────────────────────────
try:
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    plot_acf(xgb_errors,  lags=40, ax=axes[0], title="ACF — XGBoost Residuals")
    plot_pacf(xgb_errors, lags=40, ax=axes[1], title="PACF — XGBoost Residuals", method="ywm")
    plt.tight_layout()
    plt.savefig(f"{cfg.FIGURE_DIR}/residual_diagnostics.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Residual diagnostics saved")
except ImportError:
    logger.warning("statsmodels not available — skipping ACF/PACF")

# ── CV Strategy Comparison Chart ──────────────────────────────────────────
wf_all = pd.concat([wf_expanding, wf_blocked], ignore_index=True)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, metric, ylabel in zip(axes, ["MAPE (%)", "DA (%)"], ["MAPE %", "%"]):
    for strategy, color in [("Expanding", "#1976D2"), ("Blocked", "#E53935")]:
        subset = wf_all[wf_all["CV_Strategy"] == strategy]
        ax.plot(subset["Model"], subset[metric], marker="o", label=strategy,
                color=color, linewidth=1.5, markersize=6)
    ax.set_title(f"{metric} — Expanding vs Blocked", fontsize=11, fontweight="bold")
    ax.set_ylabel(ylabel); ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    ax.tick_params(axis="x", rotation=30)
plt.suptitle("CV Strategy: Expanding vs Blocked TimeSeriesSplit", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{cfg.FIGURE_DIR}/cv_strategy_comparison.png", dpi=150)
plt.close()

# ── model_config.json (final) ──────────────────────────────────────────────
lstm_feature_cols = FEATURE_COLS + [TARGET]
model_config = {
    "seq_len":           cfg.SEQ_LEN,
    "feature_cols":      FEATURE_COLS,
    "lstm_feature_cols": lstm_feature_cols,
    "target":            cfg.TARGET,
    "us_fed_rate":       cfg.US_FED_RATE,
}
with open(f"{cfg.OUTPUT_DIR}/model_config.json", "w") as f:
    json.dump(model_config, f, indent=2)

logger.info("=" * 60)
logger.info("ALL ARTIFACTS GENERATED")
logger.info(f"  XGBoost MAE  : {res_xgb['MAE']:.1f} IDR")
logger.info(f"  XGBoost MAPE : {res_xgb['MAPE (%)']:.4f}%")
logger.info(f"  XGBoost R²   : {res_xgb['R2']:.4f}")
logger.info(f"  Direction Acc: {res_xgb['DA (%)']}%")
logger.info("=" * 60)
print("\n" + eval_df[["Model", "MAE", "RMSE", "MAPE (%)", "R2", "DA (%)"]].to_string(index=False))
