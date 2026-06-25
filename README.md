---
title: USD/IDR Exchange Rate Forecasting Dashboard
emoji: 📈
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: true
license: mit
---

<div align="center">

# 📈 USD/IDR Exchange Rate Forecasting

**Final Project Big Data — Semester 6, Teknik Komputer ITS**

Pipeline peramalan kurs dolar Amerika Serikat terhadap Rupiah Indonesia,
dibangun dengan XGBoost + Bidirectional LSTM + Ensemble meta-learner.

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.2-FF6600?style=flat-square)](https://xgboost.ai)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![License MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

| 📉 MAE | 📊 MAPE | 📈 R² | ⚡ Inference |
|--------|---------|-------|------------|
| **37.9 IDR** | **0.224%** | **0.984** | **< 1ms** |

</div>

---

## Tentang Proyek

Proyek ini membangun sistem forecasting kurs USD/IDR secara **end-to-end**, mulai dari pengambilan data, feature engineering, pelatihan model, evaluasi, hingga deployment sebagai dashboard interaktif dan REST API.

**Pendekatan utama:**
- Target variabel adalah **log-return** (bukan harga langsung) — menghindari masalah ekstrapolasi pada tree-based model
- Forecast dilakukan secara **rekursif**: `harga[t+1] = harga[t] × exp(return_prediksi)`
- Model utama **XGBoost** dilengkapi **quantile regression** (Q10/Q90) sebagai confidence interval
- Validasi menggunakan **walk-forward** dengan dua strategi: expanding window dan blocked dengan purge gap

---

## Hasil Model

![Actual vs Predicted](figure/actual_vs_pred_xgboost.png)

| Model | MAE (IDR) | MAPE | R² | RMSE |
|-------|-----------|------|----|------|
| XGBoost *(dipakai)* | **37.9** | **0.224%** | **0.984** | 51.4 |
| Naive Baseline | ~280 | ~1.6% | ~0.0 | ~395 |

![Walk-Forward Validation](figure/walk_forward_validation.png)
![Feature Importance](figure/feature_importance_xgboost.png)

---

## Arsitektur Pipeline

```
Data Harian (CSV / yfinance)
         │
         ▼
  Feature Engineering          27 fitur: lag harga, rolling stats,
  (src/features.py)            RSI, BI-Fed spread, komoditas, kalender
         │
    ┌────┴────────────────────┐
    ▼                         ▼
 XGBoost                  BiLSTM (opsional)
 + Q10/Q90                2-layer BiLSTM
 quantile                 Huber loss
    │                         │
    └──────────┬──────────────┘
               ▼
        Ridge Ensemble         Meta-learner stacking
               │
               ▼
   Rekursif Multi-Step Forecast
   + Confidence Interval (Q10–Q90)
```

---

## Struktur Direktori

```
.
├── app.py                    # Dashboard Streamlit (v3.0)
├── api.py                    # REST API FastAPI (v3.0)
├── train_fp.py               # Training pipeline lengkap
├── generate_artifacts.py     # Generate output tanpa training ulang (~10 detik)
├── upload_to_hf.py           # Upload ke Hugging Face Hub
├── requirements.txt          # Dependensi Python
├── Makefile                  # Shortcut perintah
├── docker-compose.yml        # Docker multi-service
├── Dockerfile                # Container untuk HF Spaces
│
├── src/
│   ├── config.py             # Konfigurasi global
│   ├── features.py           # Feature engineering
│   ├── evaluation.py         # Metrik evaluasi + walk-forward CV
│   └── inference.py          # Fungsi forecast multi-step
│
├── output/                   # Hasil model & evaluasi
│   ├── xgboost_model.pkl     # ← TIDAK di-commit (terlalu besar)
│   ├── model_config.json     # Konfigurasi fitur ✅
│   ├── evaluation_results.csv
│   └── multistep_forecast_14d.csv
│
├── figure/                   # 16 visualisasi PNG
│   ├── summary_dashboard.png
│   ├── actual_vs_pred_xgboost.png
│   └── ...
│
└── dataset_harian_final.csv  # Dataset utama (97KB)
```

> **Catatan:** File `.pkl` (model terlatih) tidak disertakan karena melebihi batas 100MB GitHub.
> Untuk regenerasi: jalankan `python train_fp.py --fast`

---

## Cara Menjalankan

### 1. Clone & Setup Environment

```bash
git clone https://github.com/mirzafathir/usd-idr-forecasting.git
cd usd-idr-forecasting

python3.11 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Generate Artifacts (tanpa training ulang)

```bash
python generate_artifacts.py
# Membuat semua CSV + PNG di output/ dan figure/ dalam ~10 detik
```

> Atau training ulang penuh (~15–20 menit):
> ```bash
> python train_fp.py --fast
> ```

### 3. Jalankan Dashboard

```bash
streamlit run app.py
# Buka: http://localhost:8501
```

### 4. Jalankan REST API

```bash
uvicorn api:app --reload --port 8000
# Swagger docs: http://localhost:8000/docs
```

### 5. Docker (opsional)

```bash
docker-compose up --build -d
# Dashboard  → http://localhost:8501
# API        → http://localhost:8000
```

---

## Fitur Dashboard

| Halaman | Konten |
|---------|--------|
| 🏠 **Overview** | Metrik performa, grafik time-series interaktif, live USD/IDR |
| 📊 **EDA** | Distribusi data, korelasi, dekomposisi tren |
| 🤖 **Model & Evaluasi** | Perbandingan model, analisis SHAP, diagnostik residual |
| 🔮 **Prediksi Interaktif** | Forecast 1–30 hari ke depan dengan confidence interval |
| 📉 **Walk-Forward Validation** | Expanding window vs blocked CV |
| 💡 **Rekomendasi** | Roadmap pengembangan & deployment status |

---

## REST API

```bash
# Status
GET  /

# Forecast multi-step
POST /forecast/multistep
Body: {"n_steps": 14}

# Metrik evaluasi
GET  /metrics
```

---

## Fitur yang Digunakan (27 variabel)

| Kategori | Fitur |
|----------|-------|
| Lag harga | `USD_IDR_Lag_1/3/5/7/14/30` |
| Rolling stats | `Rolling_Mean/STD_7/30` |
| Momentum | `Return_5d/10d/20d`, `Volatility_10`, `USD_IDR_Diff_1` |
| Teknikal | `RSI_14` |
| Makroekonomi | `BI_Rate`, `Inflation`, `BI_Fed_Spread` |
| Komoditas | `Gold_Price`, `Oil_Price`, `Gold_Return`, `Oil_Return` |
| Kalender | `DayOfWeek`, `Month`, `Quarter`, `IsMonthEnd` |

---

## Tech Stack

| Lapisan | Teknologi |
|---------|-----------|
| Data | pandas, numpy, yfinance |
| Model | XGBoost, scikit-learn, statsmodels |
| Explainability | SHAP TreeExplainer |
| Visualisasi | Plotly, Matplotlib, Seaborn |
| Dashboard | Streamlit |
| API | FastAPI + Pydantic |
| Deployment | Docker, GitHub Actions, Hugging Face Spaces |

---

## Lisensi

MIT License — bebas digunakan untuk keperluan pembelajaran dan penelitian.

---

<div align="center">
<sub>Mirza Fathir R. · Teknik Komputer ITS · Final Project Big Data 2025/2026</sub>
</div>
