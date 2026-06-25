# -*- coding: utf-8 -*-
"""
USD/IDR Forecasting Dashboard — Streamlit App  v2.0
Pages: Overview | EDA | Model & Evaluasi | Prediksi Interaktif |
       Walk-Forward Validation | Rekomendasi Upgrade
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import streamlit as st

warnings.filterwarnings("ignore")

# ── Optional: Plotly (interactive charts) ──────────────────────────────────
try:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

# ── Optional: yfinance (live market data) ──────────────────────────────────
try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False

# ── Optional: SHAP (model explainability) ──────────────────────────────────
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="USD/IDR Forecasting Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .stApp { background-color: #0f1117; color: #e2e8f0; }
  [data-testid="stSidebar"] { background-color: #161b27; border-right: 1px solid #2d3748; }
  .metric-card {
    background: linear-gradient(135deg, #1a2035 0%, #1e2847 100%);
    border: 1px solid #2d3748; border-radius: 10px;
    padding: 18px 22px; margin-bottom: 10px;
  }
  .metric-label { font-size: 0.75rem; color: #718096; text-transform: uppercase; letter-spacing: 0.05em; }
  .metric-value { font-size: 1.7rem; font-weight: 700; color: #e2e8f0; font-family: 'Courier New', monospace; }
  .metric-delta-good { font-size: 0.8rem; color: #48bb78; }
  .metric-delta-bad  { font-size: 0.8rem; color: #fc8181; }
  .section-title {
    font-size: 1.1rem; font-weight: 600; color: #90cdf4;
    border-left: 3px solid #3182ce; padding-left: 10px; margin: 20px 0 12px 0;
  }
  .badge {
    display: inline-block; padding: 3px 10px; border-radius: 12px;
    font-size: 0.72rem; font-weight: 600; text-transform: uppercase;
  }
  .badge-blue   { background: #2b4c7e; color: #90cdf4; }
  .badge-green  { background: #276749; color: #9ae6b4; }
  .badge-orange { background: #7b341e; color: #fbd38d; }
  .badge-teal   { background: #1d4044; color: #81e6d9; }
  .divider { border-top: 1px solid #2d3748; margin: 16px 0; }
  .info-box {
    background: #1a2a4a; border-left: 4px solid #3182ce;
    padding: 12px 16px; border-radius: 0 8px 8px 0;
    font-size: 0.88rem; color: #bee3f8; margin-bottom: 12px;
  }
  .warn-box {
    background: #2d2006; border-left: 4px solid #d69e2e;
    padding: 12px 16px; border-radius: 0 8px 8px 0;
    font-size: 0.88rem; color: #fefcbf; margin-bottom: 12px;
  }
  .success-box {
    background: #1a3a2a; border-left: 4px solid #38a169;
    padding: 12px 16px; border-radius: 0 8px 8px 0;
    font-size: 0.88rem; color: #9ae6b4; margin-bottom: 12px;
  }
  #MainMenu { visibility: hidden; }
  footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Color palette ──────────────────────────────────────────────────────────
COLORS = {
    "actual":   "#4299e1",
    "xgb":      "#f6ad55",
    "lstm":     "#b794f4",
    "ensemble": "#4fd1c5",
    "train":    "#4299e1",
    "val":      "#fbd38d",
    "test":     "#fc8181",
}

# ── Helpers ────────────────────────────────────────────────────────────────
def dark_fig(w=12, h=4, nrows=1, ncols=1, **kwargs):
    fig, ax = plt.subplots(nrows, ncols, figsize=(w, h), **kwargs)
    fig.patch.set_facecolor("#0f1117")
    axes = ax if hasattr(ax, "__iter__") else [ax]
    for a in np.ravel(axes):
        a.set_facecolor("#161b27")
        a.tick_params(colors="#a0aec0")
        a.xaxis.label.set_color("#a0aec0")
        a.yaxis.label.set_color("#a0aec0")
        a.title.set_color("#e2e8f0")
        for spine in a.spines.values():
            spine.set_edgecolor("#2d3748")
    return fig, ax


def file_or_upload(path: str, label: str, key: str, type_: list = ["csv"]):
    """Return a file path string if it exists locally, else show a file uploader."""
    if os.path.exists(path):
        return path
    return st.file_uploader(label, type=type_, key=key)


@st.cache_data(ttl=300, show_spinner=False)
def fetch_live_rate() -> dict | None:
    """Fetch live USD/IDR from Yahoo Finance (5-min cache)."""
    if not YFINANCE_AVAILABLE:
        return None
    try:
        ticker = yf.Ticker("USDIDR=X")
        hist   = ticker.history(period="5d", interval="1d")
        if hist.empty:
            return None
        latest = hist.iloc[-1]
        prev   = hist.iloc[-2] if len(hist) >= 2 else latest
        return {
            "rate":   round(float(latest["Close"]), 2),
            "prev":   round(float(prev["Close"]), 2),
            "change": round(float(latest["Close"]) - float(prev["Close"]), 2),
            "pct":    round((float(latest["Close"]) - float(prev["Close"])) / float(prev["Close"]) * 100, 3),
            "date":   str(hist.index[-1].date()),
            "high":   round(float(latest["High"]), 2),
            "low":    round(float(latest["Low"]),  2),
        }
    except Exception:
        return None


def plotly_dark_layout(fig: "go.Figure", title: str = "") -> "go.Figure":
    """Apply consistent dark theme to all Plotly figures."""
    fig.update_layout(
        title=dict(text=title, font=dict(color="#e2e8f0", size=14)),
        paper_bgcolor="#0f1117",
        plot_bgcolor="#161b27",
        font=dict(color="#a0aec0"),
        xaxis=dict(gridcolor="#2d3748", linecolor="#2d3748", zerolinecolor="#2d3748"),
        yaxis=dict(gridcolor="#2d3748", linecolor="#2d3748", zerolinecolor="#2d3748"),
        legend=dict(bgcolor="#161b27", bordercolor="#2d3748", font=dict(color="#a0aec0")),
        margin=dict(l=50, r=20, t=50, b=40),
    )
    return fig


# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📈 USD/IDR Forecast")
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    page = st.radio(
        "Navigasi",
        ["🏠  Overview", "📊  EDA", "🤖  Model & Evaluasi",
         "🔮  Prediksi Interaktif", "📉  Walk-Forward Validation",
         "💡  Rekomendasi Upgrade"],
        label_visibility="collapsed",
    )
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # Live rate ticker in sidebar
    _live = fetch_live_rate()
    if _live:
        _arrow = "▲" if _live["change"] > 0 else "▼"
        _color = "#fc8181" if _live["change"] > 0 else "#68d391"
        st.markdown(f"""
        <div style="background:#1a2035;border:1px solid #2d3748;border-radius:8px;padding:10px 12px;">
          <div style="font-size:0.7rem;color:#718096;text-transform:uppercase;letter-spacing:0.05em;">Live USD/IDR</div>
          <div style="font-size:1.4rem;font-weight:700;color:#e2e8f0;font-family:'Courier New';">
            {_live['rate']:,.0f}
          </div>
          <div style="font-size:0.78rem;color:{_color};">{_arrow} {abs(_live['change']):,.0f} ({abs(_live['pct']):.2f}%)</div>
          <div style="font-size:0.68rem;color:#4a5568;margin-top:3px;">{_live['date']} · Yahoo Finance</div>
        </div>""", unsafe_allow_html=True)
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # Deployment status
    _models_ok = os.path.exists("output/xgboost_model.pkl")
    _api_ready = os.path.exists("api.py")
    _docker_ok = os.path.exists("docker-compose.yml")
    st.markdown(f"""
    <div style="font-size:0.72rem;color:#718096;margin-bottom:4px;">DEPLOYMENT STATUS</div>
    <div style="font-size:0.78rem;">
      {"✅" if _models_ok else "⏳"} Model Artifacts<br>
      {"✅" if _api_ready else "❌"} FastAPI (/predict)<br>
      {"✅" if _docker_ok else "❌"} Docker Compose<br>
      {"✅" if PLOTLY_AVAILABLE else "⚠️"} Plotly Charts<br>
      {"✅" if YFINANCE_AVAILABLE else "⚠️"} Live Data
    </div>""", unsafe_allow_html=True)
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.caption("v3.0 • USD/IDR Forecasting")

page = page.split("  ")[-1]

# ── Data loading (cached) ──────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_csv(file) -> pd.DataFrame:
    df = pd.read_csv(file)
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
    return df


@st.cache_resource(show_spinner=False)
def load_models():
    """Load trained models and scalers. Returns None values if files are missing."""
    cfg_path    = "output/model_config.json"
    xgb_path    = "output/xgboost_model.pkl"
    lstm_path   = "output/lstm_model.keras"
    fscal_path  = "output/feature_scaler.pkl"
    tscal_path  = "output/target_scaler.pkl"
    ens_path    = "output/ensemble_meta_model.pkl"
    q10_path    = "output/xgboost_q10.pkl"
    q90_path    = "output/xgboost_q90.pkl"

    model_cfg = xgb_model = lstm_model = feature_scaler = target_scaler = None
    meta_model = xgb_q10 = xgb_q90 = None

    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            model_cfg = json.load(f)

    if os.path.exists(xgb_path):
        xgb_model = joblib.load(xgb_path)

    if os.path.exists(lstm_path):
        try:
            import tensorflow as tf  # type: ignore
            lstm_model = tf.keras.models.load_model(lstm_path)
        except Exception as e:
            st.warning(f"Could not load LSTM model: {e}")

    if os.path.exists(fscal_path):
        feature_scaler = joblib.load(fscal_path)
    if os.path.exists(tscal_path):
        target_scaler  = joblib.load(tscal_path)
    if os.path.exists(ens_path):
        meta_model = joblib.load(ens_path)
    if os.path.exists(q10_path):
        xgb_q10 = joblib.load(q10_path)
    if os.path.exists(q90_path):
        xgb_q90 = joblib.load(q90_path)

    return model_cfg, xgb_model, lstm_model, feature_scaler, target_scaler, meta_model, xgb_q10, xgb_q90


@st.cache_data(show_spinner=False)
def build_fe_cached(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Apply feature engineering pipeline (same as training)."""
    from src.features import build_features
    return build_features(df_raw)


# ── Resolve data files ─────────────────────────────────────────────────────
df_main  = load_csv(file_or_upload("dataset_harian_final.csv", "Upload dataset CSV", "ds")) if file_or_upload("dataset_harian_final.csv", "Upload dataset CSV", "ds") is not None else None
df_train = load_csv("output/train.csv")      if os.path.exists("output/train.csv")      else None
df_val   = load_csv("output/validation.csv") if os.path.exists("output/validation.csv") else None
df_test  = load_csv("output/test.csv")       if os.path.exists("output/test.csv")       else None
df_eval  = load_csv("output/evaluation_results.csv") if os.path.exists("output/evaluation_results.csv") else None
df_comp  = load_csv("output/comparison_table.csv")   if os.path.exists("output/comparison_table.csv")   else None
df_wf         = load_csv("output/walk_forward_results.csv")         if os.path.exists("output/walk_forward_results.csv")         else None
df_wf_blocked = load_csv("output/walk_forward_blocked_results.csv") if os.path.exists("output/walk_forward_blocked_results.csv") else None
df_step_test  = load_csv("output/predict_step_test_results.csv")    if os.path.exists("output/predict_step_test_results.csv")    else None
df_multistep  = load_csv("output/multistep_forecast_14d.csv")       if os.path.exists("output/multistep_forecast_14d.csv")       else None

model_cfg, xgb_model, lstm_model, feature_scaler, target_scaler, meta_model, xgb_q10, xgb_q90 = load_models()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "Overview":
    st.markdown("# 📈 USD/IDR Exchange Rate Forecasting")
    st.markdown("**Prediksi kurs harian USD/IDR menggunakan XGBoost, LSTM, dan Ensemble meta-learner**")
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    col1, col2 = st.columns([3, 2])
    with col1:
        st.markdown('<div class="section-title">Arsitektur Pipeline</div>', unsafe_allow_html=True)
        steps = [
            ("1", "Data Scraping",        "Jisdor · BI Rate · Inflasi · Gold · Oil → CSV harian",                         "badge-blue"),
            ("2", "Preprocessing",         "Forward-fill · dedup · type coercion · sort",                                  "badge-blue"),
            ("3", "Feature Engineering",   "Lag 1/3/5/7/14/30 · Rolling Mean/STD · RSI · Kalender · BI-Fed Spread",       "badge-green"),
            ("4", "Model Training",        "XGBoost (GridSearch) + LSTM (EarlyStopping) + Ensemble meta-learner (Ridge)", "badge-orange"),
            ("5", "Evaluasi",              "MAE · RMSE · MAPE · R² · Direction Accuracy · Walk-Forward CV · ACF/PACF",    "badge-orange"),
        ]
        for num, title, desc, badge in steps:
            st.markdown(f"""
            <div class="metric-card" style="display:flex;gap:14px;align-items:flex-start;">
              <span class="badge {badge}">{num}</span>
              <div>
                <div style="font-weight:600;color:#e2e8f0;margin-bottom:3px;">{title}</div>
                <div style="font-size:0.82rem;color:#718096;">{desc}</div>
              </div>
            </div>""", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="section-title">Fitur Dataset</div>', unsafe_allow_html=True)
        for feat, desc in {
            "USD_IDR":    "Kurs harian Bank Indonesia (JISDOR)",
            "BI_Rate":    "Suku bunga acuan BI 7-Day Repo",
            "Inflation":  "Inflasi month-to-month BPS",
            "Gold_Price": "Harga emas spot internasional (USD/oz)",
            "Oil_Price":  "Minyak mentah WTI (USD/bbl)",
        }.items():
            st.markdown(f"""
            <div style="padding:8px 0;border-bottom:1px solid #2d3748;">
              <span style="color:#90cdf4;font-family:'Courier New';font-size:0.88rem;">{feat}</span>
              <div style="color:#718096;font-size:0.78rem;">{desc}</div>
            </div>""", unsafe_allow_html=True)

        if model_cfg:
            st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
            st.markdown(f"""
            <div class="success-box">
              ✅ <b>Model terlatih terdeteksi</b><br>
              {len(model_cfg['feature_cols'])} features · SEQ_LEN={model_cfg['seq_len']}
            </div>""", unsafe_allow_html=True)

    if df_main is not None:
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

        # Live data row
        live = fetch_live_rate()
        last_hist = df_main["USD_IDR"].iloc[-1]
        c1, c2, c3, c4, c5 = st.columns(5)
        for col, lbl, val, sub in [
            (c1, "Total Baris",    f"{len(df_main):,}",              "hari trading"),
            (c2, "Mulai Dataset",  str(df_main["Date"].min().date()), ""),
            (c3, "Akhir Dataset",  str(df_main["Date"].max().date()), ""),
            (c4, "USD/IDR Terakhir", f"Rp {last_hist:,.0f}", "dataset"),
        ]:
            with col:
                st.markdown(f"""
                <div class="metric-card">
                  <div class="metric-label">{lbl}</div>
                  <div class="metric-value">{val}</div>
                  <div style="color:#718096;font-size:0.78rem;">{sub}</div>
                </div>""", unsafe_allow_html=True)
        with c5:
            if live:
                arrow  = "▲" if live["change"] > 0 else "▼"
                dcolor = "#fc8181" if live["change"] > 0 else "#68d391"
                st.markdown(f"""
                <div class="metric-card">
                  <div class="metric-label">Live USD/IDR</div>
                  <div class="metric-value">Rp {live['rate']:,.0f}</div>
                  <div style="color:{dcolor};font-size:0.78rem;">{arrow} {abs(live['change']):,.0f} ({abs(live['pct']):.2f}%)</div>
                  <div style="color:#4a5568;font-size:0.68rem;">{live['date']} · Yahoo Finance</div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="metric-card">
                  <div class="metric-label">Live USD/IDR</div>
                  <div class="metric-value" style="font-size:0.9rem;color:#718096;">—</div>
                  <div style="color:#4a5568;font-size:0.68rem;">Install yfinance untuk live data</div>
                </div>""", unsafe_allow_html=True)

        # Interactive Plotly time series
        if PLOTLY_AVAILABLE:
            fig_ov = go.Figure()
            fig_ov.add_trace(go.Scatter(
                x=df_main["Date"], y=df_main["USD_IDR"],
                name="USD/IDR", line=dict(color=COLORS["actual"], width=1.5),
                fill="tozeroy", fillcolor="rgba(66,153,225,0.06)",
                hovertemplate="<b>%{x|%d %b %Y}</b><br>USD/IDR: Rp %{y:,.0f}<extra></extra>",
            ))
            if live:
                fig_ov.add_hline(y=live["rate"], line_dash="dash",
                                 line_color="#68d391", line_width=1,
                                 annotation_text=f"Live: {live['rate']:,.0f}",
                                 annotation_font_color="#68d391")
            plotly_dark_layout(fig_ov, "USD/IDR — Seluruh Periode Data (Jan 2020 – Jun 2026)")
            fig_ov.update_layout(height=280)
            st.plotly_chart(fig_ov, use_container_width=True)
        else:
            fig, ax = dark_fig(14, 3)
            ax.plot(df_main["Date"], df_main["USD_IDR"], color=COLORS["actual"], linewidth=1.2)
            ax.fill_between(df_main["Date"], df_main["USD_IDR"], df_main["USD_IDR"].min(),
                            alpha=0.12, color=COLORS["actual"])
            ax.set_title("USD/IDR — Seluruh Periode Data", fontsize=11, pad=10)
            ax.set_ylabel("IDR"); ax.grid(True, alpha=0.15, linestyle="--")
            plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: EDA
# ══════════════════════════════════════════════════════════════════════════════
elif page == "EDA":
    st.markdown("# 📊 Exploratory Data Analysis")
    if df_main is None:
        st.markdown('<div class="warn-box">⬆️ Letakkan dataset_harian_final.csv di folder project.</div>', unsafe_allow_html=True)
        st.stop()

    ts_cols    = ["USD_IDR", "BI_Rate", "Inflation", "Gold_Price", "Oil_Price"]
    ts_labels  = {"USD_IDR": "USD/IDR (Rp)", "BI_Rate": "BI Rate (%)",
                  "Inflation": "Inflasi M-to-M (%)", "Gold_Price": "Gold (USD/oz)", "Oil_Price": "Oil (USD/bbl)"}
    chart_cols = ["#4299e1", "#68d391", "#fbd38d", "#d6bcfa", "#fc8181"]

    tab1, tab2, tab3, tab4 = st.tabs(["📈 Time Series", "🔥 Korelasi", "📦 Distribusi", "📋 Statistik"])

    with tab1:
        col_a, col_b = st.columns(2)
        d_min, d_max = df_main["Date"].min().date(), df_main["Date"].max().date()
        with col_a: start_f = st.date_input("Dari",    value=d_min, min_value=d_min, max_value=d_max)
        with col_b: end_f   = st.date_input("Sampai",  value=d_max, min_value=d_min, max_value=d_max)
        mask = (df_main["Date"].dt.date >= start_f) & (df_main["Date"].dt.date <= end_f)
        df_f = df_main[mask]
        sel  = st.multiselect("Pilih variabel:", ts_cols, default=ts_cols)
        if sel:
            fig, axes = plt.subplots(len(sel), 1, figsize=(13, 2.8 * len(sel)), sharex=True)
            if len(sel) == 1: axes = [axes]
            fig.patch.set_facecolor("#0f1117")
            for ax, col, c in zip(axes, sel, [chart_cols[ts_cols.index(s)] for s in sel]):
                ax.set_facecolor("#161b27")
                ax.plot(df_f["Date"], df_f[col], color=c, linewidth=1.1)
                ax.fill_between(df_f["Date"], df_f[col], df_f[col].min(), alpha=0.08, color=c)
                ax.set_ylabel(ts_labels[col], fontsize=9, color="#a0aec0")
                ax.grid(True, alpha=0.12, linestyle="--")
                for sp in ax.spines.values(): sp.set_edgecolor("#2d3748")
                ax.tick_params(colors="#718096", labelsize=8)
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True); plt.close()

    with tab2:
        corr = df_main[ts_cols].corr(method="pearson")
        fig, ax = dark_fig(8, 6)
        sns.heatmap(corr, annot=True, fmt=".2f", cmap=sns.diverging_palette(220, 20, as_cmap=True),
                    center=0, ax=ax, linewidths=0.5, square=True,
                    annot_kws={"size": 10, "color": "#e2e8f0"}, cbar_kws={"shrink": 0.8})
        ax.set_title("Pearson Correlation", fontsize=12)
        ax.tick_params(colors="#a0aec0")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True); plt.close()

        fig, axes = plt.subplots(1, 4, figsize=(14, 4))
        fig.patch.set_facecolor("#0f1117")
        for ax, xc, c in zip(axes, ["BI_Rate", "Gold_Price", "Oil_Price", "Inflation"], chart_cols[1:]):
            ax.set_facecolor("#161b27")
            ax.scatter(df_main[xc], df_main["USD_IDR"], alpha=0.25, s=4, color=c)
            ax.set_xlabel(xc, fontsize=8, color="#a0aec0")
            ax.set_ylabel("USD_IDR" if ax == axes[0] else "", fontsize=8, color="#a0aec0")
            ax.tick_params(colors="#718096", labelsize=7)
            for sp in ax.spines.values(): sp.set_edgecolor("#2d3748")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True); plt.close()

    with tab3:
        fig, axes = plt.subplots(2, 5, figsize=(16, 7))
        fig.patch.set_facecolor("#0f1117")
        for i, (col, c) in enumerate(zip(ts_cols, chart_cols)):
            for row in [0, 1]:
                axes[row, i].set_facecolor("#161b27")
                for sp in axes[row, i].spines.values(): sp.set_edgecolor("#2d3748")
                axes[row, i].tick_params(colors="#718096", labelsize=7)
            axes[0, i].hist(df_main[col].dropna(), bins=40, color=c, edgecolor="#161b27", alpha=0.85)
            axes[0, i].set_title(f"{col}\nHistogram", fontsize=8, color="#e2e8f0")
            axes[0, i].grid(True, alpha=0.12, linestyle="--")
            axes[1, i].boxplot(df_main[col].dropna(), patch_artist=True,
                                boxprops=dict(facecolor=c, alpha=0.6),
                                medianprops=dict(color="white"),
                                whiskerprops=dict(color="#718096"),
                                capprops=dict(color="#718096"),
                                flierprops=dict(marker="o", color=c, alpha=0.3, markersize=2))
            axes[1, i].set_title(f"{col}\nBoxplot", fontsize=8, color="#e2e8f0")
            axes[1, i].grid(True, alpha=0.12, linestyle="--")
        plt.suptitle("Distribusi Semua Variabel", fontsize=11, color="#e2e8f0", y=1.01)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True); plt.close()

    with tab4:
        st.dataframe(df_main[ts_cols].describe().T.round(4)
                     .style.background_gradient(cmap="Blues", axis=1), use_container_width=True)
        missing = df_main.isnull().sum().rename("Missing").to_frame()
        missing["Pct (%)"] = (missing["Missing"] / len(df_main) * 100).round(2)
        st.markdown('<div class="section-title">Missing Value Report</div>', unsafe_allow_html=True)
        st.dataframe(missing, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: MODEL & EVALUASI
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Model & Evaluasi":
    st.markdown("# 🤖 Model & Evaluasi")

    if df_eval is not None and df_comp is not None:
        st.markdown('<div class="section-title">Performa Model — Test Set</div>', unsafe_allow_html=True)

        model_colors = {"XGBoost": "badge-orange", "LSTM": "badge-blue", "Ensemble (XGB+LSTM)": "badge-teal"}
        cols_kpi = st.columns(len(df_eval))
        for col, (_, row) in zip(cols_kpi, df_eval.iterrows()):
            badge = model_colors.get(row["Model"], "badge-blue")
            with col:
                st.markdown(f"""
                <div class="metric-card">
                  <div style="margin-bottom:8px;"><span class="badge {badge}">{row['Model']}</span></div>
                  <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;">
                    <div><div class="metric-label">MAE</div><div class="metric-value" style="font-size:1.2rem;">{row['MAE']:,.1f}</div></div>
                    <div><div class="metric-label">RMSE</div><div class="metric-value" style="font-size:1.2rem;">{row['RMSE']:,.1f}</div></div>
                    <div><div class="metric-label">MAPE (%)</div><div class="metric-value" style="font-size:1.2rem;">{row['MAPE (%)']:.3f}</div></div>
                    <div><div class="metric-label">R²</div><div class="metric-value" style="font-size:1.2rem;">{row['R2']:.3f}</div></div>
                    {"<div><div class='metric-label'>DA (%)</div><div class='metric-value' style='font-size:1.2rem;'>" + f"{row['DA (%)']:.1f}" + "</div></div>" if 'DA (%)' in row else ""}
                  </div>
                </div>""", unsafe_allow_html=True)

        st.markdown('<div class="section-title">Tabel Perbandingan</div>', unsafe_allow_html=True)
        st.dataframe(df_comp.set_index("Metric").style.highlight_min(axis=1, color="#276749"),
                     use_container_width=True)

        st.markdown('<div class="section-title">Visualisasi Metrik</div>', unsafe_allow_html=True)
        model_names = df_eval["Model"].tolist()
        bar_colors  = ["#f6ad55", "#b794f4", "#4fd1c5"][:len(model_names)]

        if PLOTLY_AVAILABLE:
            fig_met = make_subplots(
                rows=1, cols=4,
                subplot_titles=["MAE (IDR)", "RMSE (IDR)", "MAPE (%)", "R²"],
            )
            for col_idx, metric in enumerate(["MAE", "RMSE", "MAPE (%)", "R2"], start=1):
                vals = [df_eval[df_eval["Model"] == m][metric].values[0] for m in model_names]
                fig_met.add_trace(
                    go.Bar(x=model_names, y=vals, marker_color=bar_colors,
                           showlegend=False,
                           hovertemplate=f"<b>%{{x}}</b><br>{metric}: %{{y:.4f}}<extra></extra>"),
                    row=1, col=col_idx,
                )
            plotly_dark_layout(fig_met, "")
            fig_met.update_layout(height=320)
            st.plotly_chart(fig_met, use_container_width=True)
        else:
            fig, axes = dark_fig(15, 4, 1, 4)
            for ax, metric, ylabel in zip(
                np.ravel(axes), ["MAE", "RMSE", "MAPE (%)", "R2"], ["IDR", "IDR", "%", "Score"],
            ):
                vals = [df_eval[df_eval["Model"] == m][metric].values[0] for m in model_names]
                ax.bar(model_names, vals, color=bar_colors, alpha=0.85, edgecolor="#0f1117")
                ax.set_title(metric, fontsize=10); ax.set_ylabel(ylabel, fontsize=8)
                ax.grid(True, alpha=0.15, axis="y"); ax.tick_params(axis="x", labelsize=7, rotation=10)
            plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()

        # SHAP Feature Importance (if available and model loaded)
        if SHAP_AVAILABLE and xgb_model is not None and df_test is not None and model_cfg:
            with st.expander("🔍 SHAP Feature Importance (XGBoost Explainability)", expanded=False):
                st.markdown("""<div class="info-box">
                  <b>SHAP</b> (SHapley Additive exPlanations) mengukur kontribusi setiap fitur terhadap prediksi secara individual.
                  Berbeda dengan feature importance standar, SHAP menunjukkan <em>arah</em> pengaruh (positif/negatif).
                </div>""", unsafe_allow_html=True)
                try:
                    feat_cols = model_cfg["feature_cols"]
                    sample    = df_test[feat_cols].sample(min(200, len(df_test)), random_state=42) if df_test is not None else None
                    if sample is not None:
                        with st.spinner("Menghitung SHAP values..."):
                            explainer   = shap.TreeExplainer(xgb_model)
                            shap_values = explainer.shap_values(sample)
                        shap_df = pd.DataFrame({
                            "Feature":      feat_cols,
                            "Mean |SHAP|":  np.abs(shap_values).mean(axis=0),
                        }).sort_values("Mean |SHAP|", ascending=False).head(15)
                        if PLOTLY_AVAILABLE:
                            fig_shap = go.Figure(go.Bar(
                                x=shap_df["Mean |SHAP|"], y=shap_df["Feature"],
                                orientation="h", marker_color="#4299e1",
                                hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.6f}<extra></extra>",
                            ))
                            plotly_dark_layout(fig_shap, "Top 15 SHAP Feature Importance (XGBoost)")
                            fig_shap.update_layout(height=400, yaxis=dict(autorange="reversed"))
                            st.plotly_chart(fig_shap, use_container_width=True)
                        else:
                            st.dataframe(shap_df, use_container_width=True)
                except Exception as e:
                    st.warning(f"SHAP computation error: {e}")

    else:
        st.markdown('<div class="warn-box">⚠️ Jalankan train_fp.py terlebih dahulu untuk menghasilkan output/evaluation_results.csv</div>', unsafe_allow_html=True)

    if df_train is not None and df_val is not None and df_test is not None:
        st.markdown('<div class="section-title">Data Split — Train / Val / Test</div>', unsafe_allow_html=True)
        fig, ax = dark_fig(14, 3.5)
        ax.plot(df_train["Date"], df_train["USD_IDR"], color=COLORS["train"],
                label=f"Train ({len(df_train):,})", linewidth=1.2)
        ax.plot(df_val["Date"],   df_val["USD_IDR"],   color=COLORS["val"],
                label=f"Val ({len(df_val):,})", linewidth=1.2)
        ax.plot(df_test["Date"],  df_test["USD_IDR"],  color=COLORS["test"],
                label=f"Test ({len(df_test):,})", linewidth=1.2)
        ax.set_title("Train / Validation / Test Split", fontsize=11)
        ax.set_ylabel("USD/IDR"); ax.legend(fontsize=9); ax.grid(True, alpha=0.15, linestyle="--")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True); plt.close()

    st.markdown('<div class="section-title">Ringkasan Arsitektur</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        n_feats = len(model_cfg["feature_cols"]) if model_cfg else "—"
        st.markdown(f"""<div class="metric-card">
          <span class="badge badge-orange">XGBoost</span>
          <div style="font-size:0.82rem;color:#a0aec0;line-height:1.8;margin-top:8px;">
            • GridSearchCV + TimeSeriesSplit (k=3)<br>
            • Refitted on Train+Val untuk model final<br>
            • Quantile Q10/Q90 untuk 80% CI<br>
            • {n_feats} feature columns
          </div></div>""", unsafe_allow_html=True)
    with c2:
        seq = model_cfg["seq_len"] if model_cfg else 30
        st.markdown(f"""<div class="metric-card">
          <span class="badge badge-blue">BiLSTM</span>
          <div style="font-size:0.82rem;color:#a0aec0;line-height:1.8;margin-top:8px;">
            • Sequence length: {seq} hari<br>
            • Bidirectional(LSTM(128)) + BatchNorm + Dropout(0.3)<br>
            • Bidirectional(LSTM(64)) + BatchNorm + Dropout(0.2)<br>
            • Dense(32, relu) → Dense(1)<br>
            • Target: log-return (stationary) + StandardScaler<br>
            • EarlyStopping patience=15, Adam(5e-4), Huber loss
          </div></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown("""<div class="metric-card">
          <span class="badge badge-teal">Ensemble</span>
          <div style="font-size:0.82rem;color:#a0aec0;line-height:1.8;margin-top:8px;">
            • Meta-learner: Ridge Regression<br>
            • Input: XGBoost pred + LSTM pred<br>
            • Trained on validation set<br>
            • Biasanya ↓ MAPE 5–15% vs. single model
          </div></div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: PREDIKSI INTERAKTIF
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Prediksi Interaktif":
    st.markdown("# 🔮 Prediksi Interaktif")

    models_ready = all([xgb_model, model_cfg])
    lstm_ready   = all([lstm_model, feature_scaler, target_scaler, model_cfg])

    if not models_ready:
        st.markdown("""<div class="warn-box">
          ⚠️ Model belum tersedia. Jalankan <code>python train_fp.py</code> terlebih dahulu
          untuk melatih model dan menyimpan artifacts ke folder <code>output/</code>.
        </div>""", unsafe_allow_html=True)
        st.stop()

    if df_main is None:
        st.markdown('<div class="warn-box">⬆️ Letakkan dataset_harian_final.csv di folder project.</div>', unsafe_allow_html=True)
        st.stop()

    st.markdown(f"""<div class="{'success-box' if lstm_ready else 'info-box'}">
      {'✅ XGBoost + LSTM + Ensemble siap — prediksi menggunakan model yang sebenarnya.' if lstm_ready
       else '⚡ Menggunakan XGBoost saja (LSTM scaler tidak ditemukan). Jalankan ulang train_fp.py untuk prediksi ensemble.'}
    </div>""", unsafe_allow_html=True)

    # Build feature-engineered dataset (cached)
    df_fe = build_fe_cached(df_main)
    last  = df_main.sort_values("Date").iloc[-1]
    us_fed_rate = model_cfg.get("us_fed_rate", 5.25)

    st.markdown('<div class="section-title">Input Nilai Makroekonomi</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        bi_rate   = st.slider("BI Rate (%)",       1.0, 15.0,  float(last["BI_Rate"]),    0.25)
        inflation = st.slider("Inflasi (%)",        -2.0, 5.0,  float(last["Inflation"]),  0.1)
    with c2:
        gold_price = st.slider("Gold Price (USD/oz)", 500.0, 4000.0, float(last["Gold_Price"]), 10.0)
        oil_price  = st.slider("Oil Price (USD/bbl)", 10.0,  200.0,  float(last["Oil_Price"]),  1.0)
    with c3:
        pred_date = df_main["Date"].max() + pd.Timedelta(days=1)
        st.markdown(f"""<div class="metric-card" style="text-align:center;">
          <div class="metric-label">Tanggal Prediksi</div>
          <div class="metric-value" style="font-size:1.3rem;">{pred_date.date()}</div>
          <div style="color:#718096;font-size:0.78rem;">T+1 dari data terakhir</div>
        </div>""", unsafe_allow_html=True)

    # ── Prepare feature row from last known state ─────────────────────────
    feat_cols  = model_cfg["feature_cols"]
    last_fe    = df_fe[feat_cols].iloc[-1:].copy()

    # Override with user inputs
    for col, val in [
        ("BI_Rate",      bi_rate),
        ("Inflation",    inflation),
        ("Gold_Price",   gold_price),
        ("Oil_Price",    oil_price),
        ("BI_Fed_Spread", bi_rate - us_fed_rate),
        ("Month",        pred_date.month),
        ("Quarter",      pred_date.quarter),
        ("DayOfWeek",    pred_date.dayofweek),
        ("IsMonthEnd",   int(pred_date.is_month_end)),
    ]:
        if col in last_fe.columns:
            last_fe[col] = val

    # ── XGBoost prediction ────────────────────────────────────────────────
    xgb_pred = float(xgb_model.predict(last_fe)[0])
    xgb_ci_lo = float(xgb_q10.predict(last_fe)[0]) if xgb_q10 else xgb_pred * 0.99
    xgb_ci_hi = float(xgb_q90.predict(last_fe)[0]) if xgb_q90 else xgb_pred * 1.01

    # ── LSTM prediction ───────────────────────────────────────────────────
    lstm_pred = None
    if lstm_ready:
        try:
            lstm_cols   = model_cfg["lstm_feature_cols"]
            seq_len     = model_cfg["seq_len"]
            last_seq    = df_fe[lstm_cols].tail(seq_len).copy()

            # Override last row with user inputs
            for col, val in [
                ("BI_Rate",       bi_rate),
                ("Inflation",     inflation),
                ("Gold_Price",    gold_price),
                ("Oil_Price",     oil_price),
                ("BI_Fed_Spread", bi_rate - us_fed_rate),
            ]:
                if col in last_seq.columns:
                    last_seq.iloc[-1, last_seq.columns.get_loc(col)] = val

            if len(last_seq) == seq_len:
                seq_scaled  = feature_scaler.transform(last_seq)
                seq_input   = seq_scaled.reshape(1, seq_len, len(lstm_cols))
                pred_scaled = lstm_model.predict(seq_input, verbose=0)
                lstm_pred   = float(target_scaler.inverse_transform(pred_scaled)[0][0])
        except Exception as e:
            st.warning(f"LSTM inference error: {e}")

    # ── Ensemble prediction ───────────────────────────────────────────────
    ensemble_pred = None
    if lstm_pred is not None and meta_model is not None:
        ensemble_pred = float(meta_model.predict([[xgb_pred, lstm_pred]])[0])

    final_pred = ensemble_pred if ensemble_pred is not None else (
        lstm_pred if lstm_pred is not None else xgb_pred
    )
    delta     = final_pred - float(last["USD_IDR"])
    delta_pct = delta / float(last["USD_IDR"]) * 100

    # ── Result cards ──────────────────────────────────────────────────────
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Hasil Prediksi</div>', unsafe_allow_html=True)

    r1, r2, r3, r4 = st.columns(4)
    with r1:
        label = "Ensemble" if ensemble_pred else ("LSTM" if lstm_pred else "XGBoost")
        st.markdown(f"""<div class="metric-card" style="text-align:center;">
          <div class="metric-label">Prediksi ({label})</div>
          <div class="metric-value" style="font-size:2rem;">Rp {final_pred:,.0f}</div>
          <div class="{'metric-delta-bad' if delta>0 else 'metric-delta-good'}">
            {'▲' if delta>0 else '▼'} {abs(delta):,.0f} ({abs(delta_pct):.2f}%) vs kemarin
          </div></div>""", unsafe_allow_html=True)
    with r2:
        st.markdown(f"""<div class="metric-card" style="text-align:center;">
          <div class="metric-label">80% Confidence Interval</div>
          <div class="metric-value" style="font-size:1.3rem;">Rp {xgb_ci_lo:,.0f}</div>
          <div style="color:#718096;font-size:0.78rem;">batas bawah Q10</div>
          <div class="metric-value" style="font-size:1.3rem;margin-top:4px;">Rp {xgb_ci_hi:,.0f}</div>
          <div style="color:#718096;font-size:0.78rem;">batas atas Q90</div>
        </div>""", unsafe_allow_html=True)
    with r3:
        st.markdown(f"""<div class="metric-card" style="text-align:center;">
          <div class="metric-label">USD/IDR Terakhir</div>
          <div class="metric-value" style="font-size:2rem;">Rp {last['USD_IDR']:,.0f}</div>
          <div style="color:#718096;font-size:0.78rem;">{df_main['Date'].max().date()}</div>
        </div>""", unsafe_allow_html=True)
    with r4:
        sig     = "RUPIAH MELEMAH ⚠️" if delta > 0 else "RUPIAH MENGUAT ✅"
        sig_col = "#fc8181" if delta > 0 else "#68d391"
        st.markdown(f"""<div class="metric-card" style="text-align:center;">
          <div class="metric-label">Sinyal</div>
          <div style="font-size:1.1rem;font-weight:700;color:{sig_col};margin-top:10px;">{sig}</div>
          <div style="font-size:0.78rem;color:#718096;margin-top:6px;">Berdasarkan parameter di atas</div>
        </div>""", unsafe_allow_html=True)

    if lstm_pred or xgb_pred:
        st.markdown('<div class="section-title">Perbandingan Prediksi per Model</div>', unsafe_allow_html=True)
        model_preds = {"XGBoost": xgb_pred}
        if lstm_pred:      model_preds["LSTM"] = lstm_pred
        if ensemble_pred:  model_preds["Ensemble"] = ensemble_pred

        fig, ax = dark_fig(10, 3)
        bars = ax.bar(list(model_preds.keys()), list(model_preds.values()),
                      color=[COLORS["xgb"], COLORS["lstm"], COLORS["ensemble"]][:len(model_preds)],
                      alpha=0.85, edgecolor="#0f1117")
        ax.axhline(float(last["USD_IDR"]), color="#fc8181", linewidth=1.5,
                   linestyle="--", label=f"Terakhir: {last['USD_IDR']:,.0f}")
        ax.set_title("Prediksi USD/IDR per Model", fontsize=11)
        ax.set_ylabel("IDR"); ax.legend(fontsize=9); ax.grid(True, alpha=0.15, axis="y")
        for bar, val in zip(bars, model_preds.values()):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                    f"Rp {val:,.0f}", ha="center", va="bottom", fontsize=9, color="#e2e8f0")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True); plt.close()

    # ── BI Rate Sensitivity chart ─────────────────────────────────────────
    st.markdown('<div class="section-title">Sensitivitas vs BI Rate (ceteris paribus)</div>', unsafe_allow_html=True)
    bi_range   = np.linspace(3.0, 12.0, 60)
    sens_preds = []
    for br in bi_range:
        row_sens = last_fe.copy()
        for col, val in [("BI_Rate", br), ("BI_Fed_Spread", br - us_fed_rate)]:
            if col in row_sens.columns:
                row_sens[col] = val
        sens_preds.append(float(xgb_model.predict(row_sens)[0]))

    if PLOTLY_AVAILABLE:
        fig_sens = go.Figure()
        fig_sens.add_trace(go.Scatter(
            x=bi_range, y=sens_preds,
            name="Prediksi XGBoost", line=dict(color=COLORS["xgb"], width=2.5),
            fill="tozeroy", fillcolor="rgba(246,173,85,0.08)",
            hovertemplate="BI Rate: <b>%{x:.2f}%</b><br>Prediksi: Rp %{y:,.0f}<extra></extra>",
        ))
        fig_sens.add_vline(x=bi_rate, line_dash="dash", line_color="#fc8181",
                           annotation_text=f"BI Rate: {bi_rate}%", annotation_font_color="#fc8181")
        fig_sens.add_hline(y=xgb_pred, line_dash="dot", line_color="#718096", line_width=0.8)
        plotly_dark_layout(fig_sens, "Sensitivitas Prediksi XGBoost vs BI Rate (ceteris paribus)")
        fig_sens.update_layout(
            height=300, xaxis_title="BI Rate (%)", yaxis_title="Prediksi USD/IDR (IDR)",
        )
        st.plotly_chart(fig_sens, use_container_width=True)
    else:
        fig, ax = dark_fig(12, 3.5)
        ax.plot(bi_range, sens_preds, color=COLORS["xgb"], linewidth=2)
        ax.fill_between(bi_range, sens_preds, [min(sens_preds)] * len(bi_range), alpha=0.1, color=COLORS["xgb"])
        ax.axvline(bi_rate, color="#fc8181", linewidth=1.5, linestyle="--", label=f"BI Rate: {bi_rate}%")
        ax.axhline(xgb_pred, color="#718096", linewidth=0.8, linestyle=":", alpha=0.6)
        ax.set_xlabel("BI Rate (%)"); ax.set_ylabel("Prediksi USD/IDR")
        ax.set_title("Sensitivitas Prediksi XGBoost vs BI Rate")
        ax.legend(fontsize=9); ax.grid(True, alpha=0.15, linestyle="--")
        plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()

    # ── Multi-step Recursive Forecast ─────────────────────────────────────────
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Forecast Multi-Step Rekursif (XGBoost)</div>', unsafe_allow_html=True)
    st.markdown("""<div class="info-box">
      <b>Rekursif</b>: setiap prediksi T+k digunakan sebagai input lag untuk T+k+1.
      Ini mensimulasikan deployment nyata — tidak ada nilai aktual yang "bocor" ke prediksi berikutnya.
    </div>""", unsafe_allow_html=True)

    col_hz, col_btn = st.columns([3, 1])
    with col_hz:
        horizon = st.slider("Horizon Forecast (hari ke depan)", min_value=1, max_value=30, value=7, step=1)
    with col_btn:
        st.markdown("<br>", unsafe_allow_html=True)
        run_forecast = st.button("Generate Forecast", type="primary")

    if run_forecast and xgb_model is not None and df_main is not None:
        from src.inference import predict_multistep_xgb
        from src.features import build_features
        import pandas as pd

        macro_override = {
            "bi_rate":    bi_rate,
            "inflation":  inflation,
            "gold_price": gold_price,
            "oil_price":  oil_price,
        }
        RAW_COLS = ["Date", "USD_IDR", "BI_Rate", "Inflation", "Gold_Price", "Oil_Price"]
        with st.spinner(f"Menghitung {horizon}-hari recursive forecast..."):
            fcast = predict_multistep_xgb(
                xgb_model    = xgb_model,
                df_raw       = df_main[RAW_COLS],
                feature_cols = model_cfg["feature_cols"],
                n_steps      = horizon,
                us_fed_rate  = model_cfg.get("us_fed_rate", 5.25),
                macro_override = macro_override,
                xgb_q10      = xgb_q10,
                xgb_q90      = xgb_q90,
            )

        if not fcast.empty:
            hist_tail = df_main.sort_values("Date").tail(60)
            if PLOTLY_AVAILABLE:
                fig_fc = go.Figure()
                fig_fc.add_trace(go.Scatter(
                    x=hist_tail["Date"], y=hist_tail["USD_IDR"],
                    name="Historis (60 hari)", line=dict(color=COLORS["actual"], width=1.8),
                    hovertemplate="<b>%{x|%d %b %Y}</b><br>Aktual: Rp %{y:,.0f}<extra></extra>",
                ))
                fig_fc.add_trace(go.Scatter(
                    x=pd.concat([fcast["Date"], fcast["Date"][::-1]]),
                    y=pd.concat([fcast["CI_High"], fcast["CI_Low"][::-1]]),
                    fill="toself", fillcolor="rgba(246,173,85,0.15)",
                    line=dict(color="rgba(255,255,255,0)"),
                    name="80% CI (Q10–Q90)", showlegend=True,
                    hoverinfo="skip",
                ))
                fig_fc.add_trace(go.Scatter(
                    x=fcast["Date"], y=fcast["USD_IDR_Pred"],
                    name=f"{horizon}-Day Recursive Forecast",
                    line=dict(color=COLORS["xgb"], width=2.5),
                    mode="lines+markers", marker=dict(size=7, color=COLORS["xgb"]),
                    hovertemplate="<b>Step %{customdata}</b> (%{x|%d %b %Y})<br>Prediksi: Rp %{y:,.0f}<extra></extra>",
                    customdata=fcast["Step"],
                ))
                today_line = df_main["Date"].max()
                fig_fc.add_vline(x=today_line, line_dash="dot", line_color="#718096",
                                 annotation_text="Hari Ini", annotation_font_color="#718096")
                plotly_dark_layout(fig_fc, f"XGBoost — {horizon}-Day Recursive Multi-Step Forecast")
                fig_fc.update_layout(height=400)
                st.plotly_chart(fig_fc, use_container_width=True)
            else:
                fig, ax = dark_fig(14, 4.5)
                ax.plot(hist_tail["Date"], hist_tail["USD_IDR"],
                        color=COLORS["actual"], linewidth=1.5, label="Historis (60 hari)")
                ax.fill_between(fcast["Date"], fcast["CI_Low"], fcast["CI_High"],
                                alpha=0.25, color=COLORS["xgb"], label="80% CI (Q10–Q90)")
                ax.plot(fcast["Date"], fcast["USD_IDR_Pred"],
                        color=COLORS["xgb"], linewidth=2.2, marker="o", markersize=5,
                        label=f"{horizon}-Day Recursive Forecast")
                ax.axvline(df_main["Date"].max(), color="#718096",
                           linewidth=1, linestyle="--", alpha=0.6, label="Hari Ini")
                ax.set_title(f"XGBoost — {horizon}-Day Recursive Multi-Step Forecast",
                             fontsize=12, fontweight="bold")
                ax.set_ylabel("USD/IDR (IDR)"); ax.legend(fontsize=9); ax.grid(True, alpha=0.12)
                plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()

            st.markdown('<div class="section-title">Tabel Forecast</div>', unsafe_allow_html=True)
            fcast_display = fcast.copy()
            fcast_display["Date"] = fcast_display["Date"].dt.strftime("%Y-%m-%d")
            fcast_display["USD_IDR_Pred"] = fcast_display["USD_IDR_Pred"].map("Rp {:,.0f}".format)
            fcast_display["CI_Low"]       = fcast_display["CI_Low"].map("Rp {:,.0f}".format)
            fcast_display["CI_High"]      = fcast_display["CI_High"].map("Rp {:,.0f}".format)
            fcast_display.columns = ["Tanggal", "Prediksi", "Batas Bawah (Q10)", "Batas Atas (Q90)", "Step"]
            st.dataframe(fcast_display.set_index("Step"), use_container_width=True)

    elif not run_forecast and df_multistep is not None:
        # Show pre-computed 14-day forecast from train_fp.py
        st.markdown('<div class="section-title">Pre-Computed 14-Day Forecast (dari training)</div>', unsafe_allow_html=True)
        df_ms = df_multistep.copy()
        if "Date" in df_ms.columns:
            df_ms["Date"] = pd.to_datetime(df_ms["Date"])
        fig, ax = dark_fig(14, 4.5)
        if df_main is not None:
            hist_tail = df_main.sort_values("Date").tail(60)
            ax.plot(hist_tail["Date"], hist_tail["USD_IDR"],
                    color=COLORS["actual"], linewidth=1.5, label="Historis (60 hari)")
        if "CI_Low" in df_ms.columns and "CI_High" in df_ms.columns:
            ax.fill_between(df_ms["Date"], df_ms["CI_Low"], df_ms["CI_High"],
                            alpha=0.25, color=COLORS["xgb"], label="80% CI")
        ax.plot(df_ms["Date"], df_ms["USD_IDR_Pred"],
                color=COLORS["xgb"], linewidth=2, marker="o", markersize=5, label="14-Day Forecast")
        ax.set_title("XGBoost — 14-Day Pre-Computed Forecast", fontsize=12, fontweight="bold")
        ax.set_ylabel("USD/IDR"); ax.legend(fontsize=9); ax.grid(True, alpha=0.12)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True); plt.close()

    elif not run_forecast and xgb_model is None:
        st.markdown('<div class="warn-box">⚠️ Model XGBoost belum tersedia. Jalankan <code>python train_fp.py</code> terlebih dahulu.</div>', unsafe_allow_html=True)

    # ── Predict Step Test (Recursive vs Teacher-Forcing) ─────────────────────
    if df_step_test is not None:
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Predict Step Test — Rekursif vs Teacher-Forcing</div>', unsafe_allow_html=True)
        st.markdown("""<div class="info-box">
          <b>Teacher-Forcing</b> (standar): gunakan nilai aktual T-1 sebagai input lag berikutnya.<br>
          <b>Recursive Step Test</b> (realistis): gunakan <em>prediksi</em> T-1 — tidak ada kebocoran data masa depan.
          Selisih keduanya menunjukkan seberapa besar error terakumulasi saat model di-deploy.
        </div>""", unsafe_allow_html=True)

        df_st = df_step_test.copy()
        if "Date" in df_st.columns:
            df_st["Date"] = pd.to_datetime(df_st["Date"])

        fig, axes = plt.subplots(2, 1, figsize=(14, 8))
        fig.patch.set_facecolor("#0f1117")
        for ax in axes:
            ax.set_facecolor("#161b27")
            ax.tick_params(colors="#a0aec0")
            for sp in ax.spines.values(): sp.set_edgecolor("#2d3748")

        if "CI_Low" in df_st.columns:
            axes[0].fill_between(df_st["Date"], df_st["CI_Low"], df_st["CI_High"],
                                 alpha=0.2, color=COLORS["xgb"], label="80% CI")
        axes[0].plot(df_st["Date"], df_st["Actual"],       color=COLORS["actual"], linewidth=1.6, label="Aktual")
        axes[0].plot(df_st["Date"], df_st["USD_IDR_Pred"], color=COLORS["xgb"],   linewidth=1.2,
                     linestyle="--", label="Recursive Prediction")
        axes[0].set_title("Recursive Step Test — Aktual vs Prediksi", fontsize=11, fontweight="bold", color="#e2e8f0")
        axes[0].set_ylabel("USD/IDR", color="#a0aec0"); axes[0].legend(fontsize=9); axes[0].grid(True, alpha=0.12)

        errors = df_st["Error"]
        colors_bar = ["#fc8181" if e > 0 else "#68d391" for e in errors]
        axes[1].bar(range(len(df_st)), errors, color=colors_bar, alpha=0.7)
        axes[1].axhline(0, color="white", linewidth=0.8)
        axes[1].set_title(f"Error per Step   MAE={errors.abs().mean():,.1f} IDR | MAPE={( errors.abs()/df_st['Actual']).mean()*100:.3f}%",
                          fontsize=10, fontweight="bold", color="#e2e8f0")
        axes[1].set_xlabel("Test Step", color="#a0aec0"); axes[1].set_ylabel("Error (IDR)", color="#a0aec0")
        axes[1].grid(True, alpha=0.12, axis="y")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True); plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: WALK-FORWARD VALIDATION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Walk-Forward Validation":
    st.markdown("# 📉 Walk-Forward Cross-Validation")
    st.markdown("""<div class="info-box">
      Walk-Forward Validation adalah evaluasi yang <b>lebih realistis</b> untuk time series finansial.
      Dua strategi dibandingkan:<br>
      &nbsp;&nbsp;• <b>Expanding Window (TimeSeriesSplit)</b>: window training terus bertambah tiap fold<br>
      &nbsp;&nbsp;• <b>Blocked TimeSeriesSplit</b>: setiap fold memiliki ukuran training yang seragam, dengan <i>purge gap</i> mencegah leakage
    </div>""", unsafe_allow_html=True)

    if df_wf is None:
        st.markdown('<div class="warn-box">⚠️ Jalankan train_fp.py untuk menghasilkan output/walk_forward_results.csv</div>', unsafe_allow_html=True)
        st.stop()

    # ── Tabs: Expanding | Blocked | Perbandingan ─────────────────────────────
    tab_exp, tab_blk, tab_cmp = st.tabs([
        "📈 Expanding Window (TimeSeriesSplit)",
        "🟥 Blocked TimeSeriesSplit",
        "⚖️ Perbandingan Strategi",
    ])

    def _wf_summary_cards(df_tab):
        avg_mape = df_tab["MAPE (%)"].mean()
        avg_da   = df_tab["DA (%)"].mean()
        std_mape = df_tab["MAPE (%)"].std()
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f"""<div class="metric-card" style="text-align:center;">
              <div class="metric-label">Rata-rata MAPE</div>
              <div class="metric-value">{avg_mape:.2f}%</div>
              <div style="color:#718096;font-size:0.78rem;">std ±{std_mape:.2f}%</div>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""<div class="metric-card" style="text-align:center;">
              <div class="metric-label">Rata-rata DA</div>
              <div class="metric-value">{avg_da:.1f}%</div>
              <div style="color:#718096;font-size:0.78rem;">% hari arah prediksi benar</div>
            </div>""", unsafe_allow_html=True)
        with c3:
            st.markdown(f"""<div class="metric-card" style="text-align:center;">
              <div class="metric-label">Jumlah Fold</div>
              <div class="metric-value">{len(df_tab)}</div>
              <div style="color:#718096;font-size:0.78rem;">CV folds</div>
            </div>""", unsafe_allow_html=True)
        return avg_mape, avg_da

    def _wf_bar_chart(df_tab, avg_mape, avg_da, color_mape, color_da, title_tag):
        fig, axes = dark_fig(14, 5, 1, 2)
        folds = df_tab["Model"].tolist()
        axes[0].bar(folds, df_tab["MAPE (%)"], color=color_mape, alpha=0.85, edgecolor="#0f1117")
        axes[0].axhline(avg_mape, color="#fc8181", linewidth=1.5, linestyle="--",
                        label=f"Rata-rata: {avg_mape:.2f}%")
        axes[0].set_title(f"MAPE per Fold — {title_tag}", fontsize=11)
        axes[0].set_ylabel("MAPE (%)"); axes[0].legend(fontsize=9); axes[0].grid(True, alpha=0.15, axis="y")
        axes[1].bar(folds, df_tab["DA (%)"], color=color_da, alpha=0.85, edgecolor="#0f1117")
        axes[1].axhline(50, color="#718096", linewidth=1, linestyle=":", alpha=0.6, label="Random (50%)")
        axes[1].axhline(avg_da, color="#fc8181", linewidth=1.5, linestyle="--",
                        label=f"Rata-rata: {avg_da:.1f}%")
        axes[1].set_title(f"Direction Accuracy per Fold — {title_tag}", fontsize=11)
        axes[1].set_ylabel("DA (%)"); axes[1].set_ylim(0, 100); axes[1].legend(fontsize=9)
        axes[1].grid(True, alpha=0.15, axis="y")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True); plt.close()

    with tab_exp:
        st.markdown('<div class="section-title">Expanding Window — Hasil per Fold</div>', unsafe_allow_html=True)
        cols_show = [c for c in ["Model", "MAE", "RMSE", "MAPE (%)", "R2", "DA (%)",
                                  "Test_Start", "Test_End", "N_Train", "N_Test"] if c in df_wf.columns]
        st.dataframe(df_wf[cols_show].style.background_gradient(cmap="Blues", subset=["MAPE (%)", "RMSE"]),
                     use_container_width=True)
        avg_mape_exp, avg_da_exp = _wf_summary_cards(df_wf)
        _wf_bar_chart(df_wf, avg_mape_exp, avg_da_exp, COLORS["xgb"], COLORS["ensemble"], "Expanding")

    with tab_blk:
        if df_wf_blocked is None:
            st.markdown('<div class="warn-box">⚠️ Jalankan train_fp.py untuk menghasilkan output/walk_forward_blocked_results.csv</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="section-title">Blocked TimeSeriesSplit — Hasil per Fold</div>', unsafe_allow_html=True)
            st.markdown("""<div class="info-box">
              <b>Blocked split</b>: training block fixed-size per fold (tidak growing).
              <b>Purge gap = 5 hari</b> antara training end dan test start untuk mencegah leakage via lag features.
            </div>""", unsafe_allow_html=True)
            cols_show_blk = [c for c in ["Model", "MAE", "RMSE", "MAPE (%)", "R2", "DA (%)",
                                          "Test_Start", "Test_End", "N_Train", "N_Test"] if c in df_wf_blocked.columns]
            st.dataframe(df_wf_blocked[cols_show_blk].style.background_gradient(cmap="Reds", subset=["MAPE (%)", "RMSE"]),
                         use_container_width=True)
            avg_mape_blk, avg_da_blk = _wf_summary_cards(df_wf_blocked)
            _wf_bar_chart(df_wf_blocked, avg_mape_blk, avg_da_blk, "#fc8181", "#68d391", "Blocked")

    with tab_cmp:
        if df_wf_blocked is None:
            st.markdown('<div class="warn-box">⚠️ Data blocked CV tidak tersedia. Jalankan train_fp.py.</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="section-title">Expanding vs Blocked — Head-to-Head</div>', unsafe_allow_html=True)
            df_cmp = pd.DataFrame({
                "Strategi": ["Expanding Window", "Blocked (purge=5)"],
                "Avg MAPE (%)": [df_wf["MAPE (%)"].mean(), df_wf_blocked["MAPE (%)"].mean()],
                "Std MAPE":     [df_wf["MAPE (%)"].std(),  df_wf_blocked["MAPE (%)"].std()],
                "Avg RMSE":     [df_wf["RMSE"].mean(),     df_wf_blocked["RMSE"].mean()],
                "Avg DA (%)":   [df_wf["DA (%)"].mean(),   df_wf_blocked["DA (%)"].mean()],
            }).round(4)
            st.dataframe(df_cmp.set_index("Strategi"), use_container_width=True)

            # Side-by-side MAPE chart
            fig, axes = dark_fig(14, 5, 1, 2)
            for ax, metric, ylabel in zip(axes, ["MAPE (%)", "DA (%)"], ["MAPE %", "DA %"]):
                for df_s, label, color in [(df_wf, "Expanding", COLORS["xgb"]),
                                           (df_wf_blocked, "Blocked", "#fc8181")]:
                    ax.plot(df_s["Model"], df_s[metric], marker="o", label=label,
                            color=color, linewidth=1.8, markersize=6)
                ax.set_title(f"{metric} — Expanding vs Blocked", fontsize=11)
                ax.set_ylabel(ylabel); ax.legend(fontsize=9)
                ax.grid(True, alpha=0.15); ax.tick_params(axis="x", rotation=30)
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True); plt.close()

            if os.path.exists("figure/cv_strategy_comparison.png"):
                st.markdown('<div class="section-title">Grafik Perbandingan dari Training</div>', unsafe_allow_html=True)
                st.image("figure/cv_strategy_comparison.png", use_container_width=True)

    if os.path.exists("figure/residual_diagnostics.png"):
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Residual Diagnostics — ACF / PACF</div>', unsafe_allow_html=True)
        st.image("figure/residual_diagnostics.png", use_container_width=True)
        st.markdown("""<div class="info-box">
          Jika masih ada korelasi signifikan di ACF/PACF → model belum menangkap semua pola temporal.
          Pertimbangkan menambah lag lebih panjang atau menggunakan Transformer/TFT.
        </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: REKOMENDASI UPGRADE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Rekomendasi Upgrade":
    st.markdown("# 💡 Evaluasi & Roadmap Pengembangan")
    st.markdown("Status deployment saat ini dan roadmap peningkatan teknis selanjutnya.")
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # Deployment status dashboard
    st.markdown('<div class="section-title">Status Deployment (v3.0)</div>', unsafe_allow_html=True)
    dep_cols = st.columns(4)
    deploy_items = [
        ("Training Pipeline", os.path.exists("train_fp.py"), "train_fp.py + --fast flag"),
        ("Model Artifacts",   os.path.exists("output/xgboost_model.pkl"), "output/*.pkl, *.keras"),
        ("Streamlit App",     os.path.exists("app.py"), "app.py (v3.0 + Plotly + Live Data)"),
        ("FastAPI Endpoint",  os.path.exists("api.py"), "api.py — POST /predict, /health"),
        ("Docker Compose",    os.path.exists("docker-compose.yml"), "Streamlit + API services"),
        ("Makefile",          os.path.exists("Makefile"), "make train-fast / make serve / make api"),
        ("Streamlit Config",  os.path.exists(".streamlit/config.toml"), "Dark theme, Streamlit Cloud ready"),
        ("CI/CD Pipeline",    os.path.exists(".github/workflows/ci.yml"), "GitHub Actions lint + docker build"),
    ]
    for i, (name, status, note) in enumerate(deploy_items):
        with dep_cols[i % 4]:
            icon  = "✅" if status else "⏳"
            color = "#276749" if status else "#2d2006"
            bdr   = "#38a169" if status else "#d69e2e"
            st.markdown(f"""
            <div style="background:{color};border-left:3px solid {bdr};border-radius:4px;
                        padding:8px 10px;margin-bottom:8px;font-size:0.78rem;">
              <div style="font-weight:600;color:#e2e8f0;">{icon} {name}</div>
              <div style="color:#a0aec0;font-size:0.72rem;margin-top:2px;">{note}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    upgrades = [
        {
            "cat": "🤖 Model Enhancement (Next Level)",
            "badge": "badge-orange",
            "items": [
                ("Temporal Fusion Transformer (TFT)",
                 "Arsitektur state-of-the-art untuk multivariate time series dengan variable importance. "
                 "Implementasi via PyTorch Forecasting. Biasanya 20–30% lebih akurat dari LSTM murni."),
                ("Optuna Hyperparameter Optimization",
                 "Ganti GridSearchCV dengan Bayesian optimization (Optuna) untuk ruang hyperparameter "
                 "yang jauh lebih besar dan efisien — 50x lebih sedikit evaluasi untuk hasil yang sama."),
                ("N-BEATS / N-HiTS",
                 "Arsitektur neural basis expansion untuk time series murni — tanpa LSTM, "
                 "lebih interpretable dan sering lebih akurat untuk horizon pendek."),
            ],
        },
        {
            "cat": "📐 Feature Engineering",
            "badge": "badge-blue",
            "items": [
                ("DXY (US Dollar Index)",
                 "Indeks nilai USD vs 6 mata uang utama — korelasi sangat tinggi dengan USD/IDR. "
                 "Data tersedia gratis via investing.com CSV atau yfinance (ticker: DX-Y.NYB)."),
                ("US Fed Rate (live update)",
                 "Saat ini BI_Fed_Spread menggunakan Fed Rate konstan 5.25%. "
                 "Tambahkan scraping otomatis dari FRED API (api.stlouisfed.org) untuk nilai aktual."),
                ("Sentiment Score dari berita ekonomi",
                 "Scraping headline BI/Reuters → FinBERT sentiment → fitur numerik. "
                 "Terbukti meningkatkan akurasi 5–10% pada model valuta asing."),
            ],
        },
        {
            "cat": "📊 Evaluasi Lanjutan",
            "badge": "badge-green",
            "items": [
                ("Diebold-Mariano Statistical Test",
                 "Uji apakah perbedaan akurasi XGBoost vs LSTM signifikan secara statistik "
                 "(bukan hanya kebetulan pada test set tertentu)."),
                ("Quantile Coverage Test",
                 "Verifikasi apakah 80% CI benar-benar mencakup 80% nilai aktual. "
                 "Implementasi via pinball loss evaluation."),
                ("Backtest Trading Strategy",
                 "Simulasikan strategi: beli USD saat model prediksi IDR melemah, jual saat menguat. "
                 "Hitung Sharpe Ratio dan maximum drawdown."),
            ],
        },
        {
            "cat": "🗃️ Data Pipeline",
            "badge": "badge-blue",
            "items": [
                ("Apache Airflow / Prefect DAG",
                 "Jadwalkan scraping harian → feature engineering → inference → simpan ke DB secara otomatis."),
                ("TimescaleDB / PostgreSQL",
                 "Ganti flat CSV dengan database time series yang proper. "
                 "Query 10x lebih cepat untuk data multi-tahun."),
                ("Great Expectations (Data Validation)",
                 "Otomatis validasi kualitas data setiap kali pipeline berjalan — "
                 "deteksi anomali, missing values, atau perubahan distribusi."),
            ],
        },
        {
            "cat": "🚀 Production Deployment",
            "badge": "badge-orange",
            "items": [
                ("FastAPI + Docker",
                 "api.py sudah tersedia di project ini! Jalankan: docker build -t usd-idr . && "
                 "docker run -p 8000:8000 usd-idr. Endpoint POST /predict mengembalikan prediksi + CI."),
                ("MLflow Experiment Tracking",
                 "Lacak setiap eksperimen (hyperparameter, metrik, artifacts) secara sistematis. "
                 "Bandingkan run dengan mudah via MLflow UI."),
                ("Evidently AI — Model Monitoring",
                 "Deteksi data drift dan concept drift secara otomatis. "
                 "Alert jika distribusi data input bergeser dari saat training."),
                ("Streamlit Cloud / HuggingFace Spaces",
                 "Deploy app ini ke cloud dengan satu perintah: streamlit cloud atau "
                 "huggingface-cli upload. Gratis untuk project akademis."),
            ],
        },
    ]

    for upg in upgrades:
        st.markdown(f'<div style="margin-bottom:6px;"><span class="badge {upg["badge"]}">{upg["cat"]}</span></div>',
                    unsafe_allow_html=True)
        for title, desc in upg["items"]:
            st.markdown(f"""<div class="metric-card" style="padding:12px 16px;margin-bottom:6px;">
              <div style="font-weight:600;color:#e2e8f0;font-size:0.9rem;">✦ {title}</div>
              <div style="font-size:0.82rem;color:#718096;margin-top:4px;">{desc}</div>
            </div>""", unsafe_allow_html=True)
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    st.markdown("""<div class="info-box">
      💬 <b>Quick Win Roadmap</b>:<br>
      1. DXY feature → tambah 1 fitur kuat<br>
      2. Diebold-Mariano test → validasi statistik model comparison<br>
      3. FastAPI + Docker → deploy ke production<br>
      4. Optuna → ganti GridSearchCV untuk hyperparameter yang lebih optimal<br>
      5. TFT → model architecture upgrade untuk akurasi terbaik
    </div>""", unsafe_allow_html=True)
