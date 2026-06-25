# -*- coding: utf-8 -*-
"""
USD/IDR Forecasting — FastAPI Inference Endpoint
Endpoints:
  GET  /health            — liveness check
  GET  /model/info        — model config & feature list
  POST /predict           — single-step prediction (XGBoost + LSTM + Ensemble)
  POST /predict/batch     — batch prediction for multiple input rows
Run:
  uvicorn api:app --reload --port 8000
"""

from __future__ import annotations

import json
import os
from typing import List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ── App setup ──────────────────────────────────────────────────────────────
app = FastAPI(
    title="USD/IDR Forecasting API",
    description="Production inference endpoint for XGBoost + LSTM + Ensemble model",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Artifact paths ────────────────────────────────────────────────────────
OUTPUT_DIR = "output"


def _load(path: str):
    """Load a joblib artifact; raise clear error if missing."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Artifact not found: {path}. Run python train_fp.py first."
        )
    return joblib.load(path)


# ── Lazy-loaded model registry ────────────────────────────────────────────
_registry: dict = {}


def _get_registry() -> dict:
    """Load all artifacts once on first request (lazy init)."""
    global _registry
    if _registry:
        return _registry

    cfg_path = f"{OUTPUT_DIR}/model_config.json"
    if not os.path.exists(cfg_path):
        raise HTTPException(
            status_code=503,
            detail="Model artifacts missing. Run python train_fp.py first.",
        )

    with open(cfg_path) as f:
        model_cfg = json.load(f)

    _registry = {
        "model_cfg":      model_cfg,
        "xgb_model":      _load(f"{OUTPUT_DIR}/xgboost_model.pkl"),
        "xgb_q10":        _load(f"{OUTPUT_DIR}/xgboost_q10.pkl"),
        "xgb_q90":        _load(f"{OUTPUT_DIR}/xgboost_q90.pkl"),
        "feature_scaler": _load(f"{OUTPUT_DIR}/feature_scaler.pkl"),
        "target_scaler":  _load(f"{OUTPUT_DIR}/target_scaler.pkl"),
        "meta_model":     _load(f"{OUTPUT_DIR}/ensemble_meta_model.pkl"),
    }

    # LSTM is optional — TensorFlow may not be installed in minimal deployments
    try:
        import tensorflow as tf  # type: ignore
        _registry["lstm_model"] = tf.keras.models.load_model(
            f"{OUTPUT_DIR}/lstm_model.keras"
        )
    except Exception as e:
        _registry["lstm_model"] = None
        print(f"[WARN] LSTM not loaded: {e}")

    return _registry


# ── Request / Response models ─────────────────────────────────────────────
class PredictRequest(BaseModel):
    bi_rate:    float = Field(..., ge=0.0, le=20.0,   description="BI Rate (%)")
    inflation:  float = Field(..., ge=-5.0, le=20.0,  description="Month-to-month inflation (%)")
    gold_price: float = Field(..., ge=100.0, le=10000.0, description="Gold price (USD/oz)")
    oil_price:  float = Field(..., ge=5.0,  le=500.0,  description="WTI crude oil (USD/bbl)")
    # Lag features — provide from recent data for best accuracy
    usd_idr_lag1:  Optional[float] = Field(None, description="USD/IDR T-1 (yesterday)")
    usd_idr_lag3:  Optional[float] = Field(None, description="USD/IDR T-3")
    usd_idr_lag5:  Optional[float] = Field(None, description="USD/IDR T-5")
    usd_idr_lag7:  Optional[float] = Field(None, description="USD/IDR T-7")
    usd_idr_lag14: Optional[float] = Field(None, description="USD/IDR T-14")
    usd_idr_lag30: Optional[float] = Field(None, description="USD/IDR T-30")
    rolling_mean_7:  Optional[float] = Field(None, description="7-day rolling mean USD/IDR")
    rolling_mean_30: Optional[float] = Field(None, description="30-day rolling mean USD/IDR")
    rolling_std_7:   Optional[float] = Field(None, description="7-day rolling std USD/IDR")
    rolling_std_30:  Optional[float] = Field(None, description="30-day rolling std USD/IDR")
    gold_return:  Optional[float] = Field(None, description="Gold daily return (%)")
    oil_return:   Optional[float] = Field(None, description="Oil daily return (%)")
    rsi_14:       Optional[float] = Field(None, description="RSI(14) of USD/IDR")
    day_of_week:  Optional[int]   = Field(None, ge=0, le=6, description="0=Mon, 6=Sun")
    month:        Optional[int]   = Field(None, ge=1, le=12)
    quarter:      Optional[int]   = Field(None, ge=1, le=4)
    is_month_end: Optional[int]   = Field(None, ge=0, le=1)


class PredictResponse(BaseModel):
    xgb_prediction:      float
    lstm_prediction:     Optional[float]
    ensemble_prediction: Optional[float]
    confidence_interval: dict   # {"q10": ..., "q90": ..., "level": "80%"}
    recommended:         float  # best available: ensemble > lstm > xgb
    model_used:          str
    feature_count:       int


class BatchPredictRequest(BaseModel):
    rows: List[PredictRequest]


class BatchPredictResponse(BaseModel):
    predictions: List[PredictResponse]
    count: int


class ForecastRequest(BaseModel):
    n_steps:      int   = Field(7, ge=1, le=30, description="Horizon forecast (1–30 hari)")
    bi_rate:      float = Field(5.75, ge=0.0,  le=20.0)
    inflation:    float = Field(2.5,  ge=-5.0, le=20.0)
    gold_price:   float = Field(2300.0, ge=100.0, le=10000.0)
    oil_price:    float = Field(80.0,  ge=5.0,  le=500.0)


class ForecastStep(BaseModel):
    step:         int
    date:         str
    predicted:    float
    ci_low:       float
    ci_high:      float


class ForecastResponse(BaseModel):
    n_steps:      int
    forecast:     List[ForecastStep]
    last_known:   float
    model_used:   str = "xgboost_recursive"


class MetricsResponse(BaseModel):
    model:        str
    mae:          float
    rmse:         float
    mape_pct:     float
    r2:           float
    da_pct:       float


# ── Helper ────────────────────────────────────────────────────────────────
_LAG_DEFAULTS = {
    # If lag features are not provided, use a neutral 16,000 baseline.
    # Callers should always pass real values for accurate predictions.
    "USD_IDR_Lag_1": 16000.0, "USD_IDR_Lag_3": 16000.0,
    "USD_IDR_Lag_5": 16000.0, "USD_IDR_Lag_7": 16000.0,
    "USD_IDR_Lag_14": 16000.0, "USD_IDR_Lag_30": 16000.0,
    "Rolling_Mean_7": 16000.0, "Rolling_Mean_30": 16000.0,
    "Rolling_STD_7": 100.0, "Rolling_STD_30": 200.0,
    "Gold_Return": 0.0, "Oil_Return": 0.0,
    "RSI_14": 50.0,
    "DayOfWeek": 0, "Month": 6, "Quarter": 2, "IsMonthEnd": 0,
}


def _build_feature_row(req: PredictRequest, reg: dict) -> pd.DataFrame:
    """Convert a PredictRequest to a feature-aligned DataFrame row."""
    us_fed_rate = reg["model_cfg"].get("us_fed_rate", 5.25)
    feature_cols = reg["model_cfg"]["feature_cols"]

    row = dict(_LAG_DEFAULTS)

    # User-provided overrides
    row.update({
        "BI_Rate":      req.bi_rate,
        "Inflation":    req.inflation,
        "Gold_Price":   req.gold_price,
        "Oil_Price":    req.oil_price,
        "BI_Fed_Spread": req.bi_rate - us_fed_rate,
    })
    optional_map = {
        "USD_IDR_Lag_1":  req.usd_idr_lag1,
        "USD_IDR_Lag_3":  req.usd_idr_lag3,
        "USD_IDR_Lag_5":  req.usd_idr_lag5,
        "USD_IDR_Lag_7":  req.usd_idr_lag7,
        "USD_IDR_Lag_14": req.usd_idr_lag14,
        "USD_IDR_Lag_30": req.usd_idr_lag30,
        "Rolling_Mean_7":  req.rolling_mean_7,
        "Rolling_Mean_30": req.rolling_mean_30,
        "Rolling_STD_7":   req.rolling_std_7,
        "Rolling_STD_30":  req.rolling_std_30,
        "Gold_Return":  req.gold_return,
        "Oil_Return":   req.oil_return,
        "RSI_14":       req.rsi_14,
        "DayOfWeek":    req.day_of_week,
        "Month":        req.month,
        "Quarter":      req.quarter,
        "IsMonthEnd":   req.is_month_end,
    }
    for col, val in optional_map.items():
        if val is not None:
            row[col] = val

    return pd.DataFrame([row])[feature_cols]


def _run_inference(req: PredictRequest, reg: dict) -> PredictResponse:
    feat_row = _build_feature_row(req, reg)

    # XGBoost
    xgb_pred = float(reg["xgb_model"].predict(feat_row)[0])
    xgb_q10  = float(reg["xgb_q10"].predict(feat_row)[0])
    xgb_q90  = float(reg["xgb_q90"].predict(feat_row)[0])

    # LSTM
    lstm_pred = None
    lstm_model = reg.get("lstm_model")
    if lstm_model is not None:
        try:
            feat_scaler   = reg["feature_scaler"]
            target_scaler = reg["target_scaler"]
            lstm_cols     = reg["model_cfg"]["lstm_feature_cols"]
            seq_len       = reg["model_cfg"]["seq_len"]

            # Build a dummy sequence: repeat the current feature row seq_len times.
            # Callers with access to historical data should use the /predict/sequence
            # endpoint (future work) for fully accurate LSTM inference.
            target_col = reg["model_cfg"]["target"]
            lag1 = req.usd_idr_lag1 or 16000.0
            full_row = feat_row.copy()
            full_row[target_col] = lag1
            full_row = full_row[lstm_cols]

            seq_array  = np.tile(full_row.values, (seq_len, 1))
            seq_scaled = feat_scaler.transform(seq_array)
            seq_input  = seq_scaled.reshape(1, seq_len, len(lstm_cols))
            pred_scaled = lstm_model.predict(seq_input, verbose=0)
            lstm_pred   = float(target_scaler.inverse_transform(pred_scaled)[0][0])
        except Exception as e:
            lstm_pred = None

    # Ensemble
    ensemble_pred = None
    if lstm_pred is not None:
        meta = reg.get("meta_model")
        if meta is not None:
            ensemble_pred = float(meta.predict([[xgb_pred, lstm_pred]])[0])

    recommended = ensemble_pred if ensemble_pred else (lstm_pred if lstm_pred else xgb_pred)
    model_used  = "ensemble" if ensemble_pred else ("lstm" if lstm_pred else "xgboost")

    return PredictResponse(
        xgb_prediction=round(xgb_pred, 2),
        lstm_prediction=round(lstm_pred, 2) if lstm_pred else None,
        ensemble_prediction=round(ensemble_pred, 2) if ensemble_pred else None,
        confidence_interval={"q10": round(xgb_q10, 2), "q90": round(xgb_q90, 2), "level": "80%"},
        recommended=round(recommended, 2),
        model_used=model_used,
        feature_count=len(reg["model_cfg"]["feature_cols"]),
    )


# ── Routes ────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "artifacts_dir": OUTPUT_DIR,
            "artifacts_exist": os.path.exists(f"{OUTPUT_DIR}/model_config.json")}


@app.get("/model/info")
def model_info():
    reg = _get_registry()
    cfg = reg["model_cfg"]
    return {
        "feature_count":      len(cfg["feature_cols"]),
        "feature_cols":       cfg["feature_cols"],
        "lstm_feature_cols":  cfg["lstm_feature_cols"],
        "seq_len":            cfg["seq_len"],
        "target":             cfg["target"],
        "us_fed_rate":        cfg.get("us_fed_rate", 5.25),
        "lstm_available":     reg.get("lstm_model") is not None,
        "ensemble_available": reg.get("meta_model") is not None,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    """Single-step USD/IDR prediction from macro inputs."""
    reg = _get_registry()
    return _run_inference(req, reg)


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(batch: BatchPredictRequest):
    """Batch prediction for multiple input scenarios."""
    if len(batch.rows) > 100:
        raise HTTPException(status_code=400, detail="Batch size capped at 100 rows.")
    reg = _get_registry()
    preds = [_run_inference(row, reg) for row in batch.rows]
    return BatchPredictResponse(predictions=preds, count=len(preds))


@app.post("/forecast/multistep", response_model=ForecastResponse)
def forecast_multistep(req: ForecastRequest):
    """
    Recursive multi-step forecast (up to 30 days ahead).

    Uses XGBoost with recursive back-transform from log returns.
    Each step's predicted level feeds into the next step's lag features.
    Dataset must be available at dataset_harian_final.csv.
    """
    dataset_path = "dataset_harian_final.csv"
    if not os.path.exists(dataset_path):
        raise HTTPException(status_code=503, detail="Dataset not found: dataset_harian_final.csv")

    reg = _get_registry()

    try:
        from src.inference import predict_multistep_xgb

        df_raw = pd.read_csv(dataset_path)
        df_raw["Date"] = pd.to_datetime(df_raw["Date"])
        raw_cols = ["Date", "USD_IDR", "BI_Rate", "Inflation", "Gold_Price", "Oil_Price"]

        macro_override = {
            "bi_rate":    req.bi_rate,
            "inflation":  req.inflation,
            "gold_price": req.gold_price,
            "oil_price":  req.oil_price,
        }

        fcast_df = predict_multistep_xgb(
            xgb_model    = reg["xgb_model"],
            df_raw       = df_raw[raw_cols],
            feature_cols = reg["model_cfg"]["feature_cols"],
            n_steps      = req.n_steps,
            us_fed_rate  = reg["model_cfg"].get("us_fed_rate", 5.25),
            macro_override = macro_override,
            xgb_q10      = reg.get("xgb_q10"),
            xgb_q90      = reg.get("xgb_q90"),
        )

        last_known = float(df_raw["USD_IDR"].iloc[-1])
        steps = [
            ForecastStep(
                step      = int(row["Step"]),
                date      = str(row["Date"].date()),
                predicted = float(row["USD_IDR_Pred"]),
                ci_low    = float(row.get("CI_Low", row["USD_IDR_Pred"] * 0.98)),
                ci_high   = float(row.get("CI_High", row["USD_IDR_Pred"] * 1.02)),
            )
            for _, row in fcast_df.iterrows()
        ]
        return ForecastResponse(n_steps=req.n_steps, forecast=steps, last_known=last_known)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Forecast error: {e}")


@app.get("/metrics", response_model=List[MetricsResponse])
def get_metrics():
    """
    Return test-set evaluation metrics for all trained models.
    Reads from output/evaluation_results.csv generated by train_fp.py.
    """
    eval_path = f"{OUTPUT_DIR}/evaluation_results.csv"
    if not os.path.exists(eval_path):
        raise HTTPException(status_code=503,
                            detail="Metrics not available. Run python train_fp.py first.")
    df = pd.read_csv(eval_path)
    result = []
    for _, row in df.iterrows():
        result.append(MetricsResponse(
            model    = str(row["Model"]),
            mae      = float(row["MAE"]),
            rmse     = float(row["RMSE"]),
            mape_pct = float(row["MAPE (%)"]),
            r2       = float(row["R2"]),
            da_pct   = float(row.get("DA (%)", 0.0)),
        ))
    return result


@app.get("/")
def root():
    return {
        "service": "USD/IDR Forecasting API",
        "version": "3.0.0",
        "endpoints": {
            "GET  /health":              "Liveness check",
            "GET  /model/info":          "Model config & feature list",
            "GET  /metrics":             "Test-set evaluation metrics",
            "POST /predict":             "Single-step prediction",
            "POST /predict/batch":       "Batch prediction",
            "POST /forecast/multistep":  "Recursive n-step forecast (up to 30 days)",
            "GET  /docs":                "Swagger UI",
            "GET  /redoc":               "ReDoc documentation",
        },
    }


# ── Dev entrypoint ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
