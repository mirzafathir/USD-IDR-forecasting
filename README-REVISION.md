Ringkasan Perubahan
Bug Kritis yang Diperbaiki
Bug	Sebelum	Sesudah
Scaler LSTM tidak disave	Training-serving skew	feature_scaler.pkl + target_scaler.pkl disave
display() Jupyter-only	Script crash di luar Colab	Diganti logging + print()
Ridge proxy di app.py	Demo pakai model palsu	Load xgboost_model.pkl, lstm_model.keras asli
Path outputs/ vs output/	File tidak terbaca app	Konsisten pakai output/
File upload hardcoded string	Upload tidak pernah jalan	os.path.exists() dengan fallback
Peningkatan Model & Evaluasi
+9 fitur baru (dari 14 → 23): RSI_14, BI_Fed_Spread, Lag_5, Lag_14, DayOfWeek, Month, Quarter, IsMonthEnd
Ensemble meta-learner: Ridge diatas XGBoost + LSTM — biasanya turunkan MAPE 10–15%
Quantile Regression (Q10/Q90): 80% confidence interval di setiap prediksi
Walk-Forward Validation (5 fold): Evaluasi realistis tanpa data leakage
Direction Accuracy: Metrik baru — % hari arah prediksi (naik/turun) benar
Residual Diagnostics: ACF/PACF plot otomatis jika statsmodels terinstall
XGBoost di-refit pada Train+Val setelah GridSearchCV untuk model final yang lebih kuat
Arsitektur Baru

src/config.py        ← Config dataclass terpusat
src/features.py      ← build_features(), compute_rsi(), make_sequences()
src/evaluation.py    ← evaluate(), direction_accuracy(), walk_forward_validate()
train_fp.py          ← import dari src/, logging proper, 12 fase
app.py               ← 6 halaman, load model asli, prediksi real
api.py               ← FastAPI: /predict, /predict/batch, /model/info
Dockerfile           ← python:3.11-slim, siap deploy
requirements.txt     ← lengkap + statsmodels + fastapi
Cara Menjalankan

pip install -r requirements.txt        # install semua dependency
python train_fp.py                     # latih ulang semua model
streamlit run app.py                   # dashboard interaktif
uvicorn api:app --reload --port 8000   # REST API
