#!/usr/bin/env python3
"""
Upload USD/IDR Forecasting project ke Hugging Face Hub.

Usage:
    python upload_to_hf.py --space YOUR_HF_USERNAME/usd-idr-forecasting
    python upload_to_hf.py --model YOUR_HF_USERNAME/usd-idr-xgboost
    python upload_to_hf.py --all   YOUR_HF_USERNAME   (buat keduanya)

Sebelum upload:
    huggingface-cli login   ← atau set env var HF_TOKEN
"""

import os
import sys
import argparse
import logging
from pathlib import Path

from huggingface_hub import HfApi, create_repo, upload_folder, upload_file
from huggingface_hub.utils import HfHubHTTPError

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)

ROOT = Path(__file__).parent

# ── File lists ─────────────────────────────────────────────────────────────

# File yang di-upload ke Streamlit Space
SPACE_FILES = [
    "app.py",
    "api.py",
    "generate_artifacts.py",
    "Dockerfile",
    "requirements_space.txt",
    "README.md",
    ".streamlit/config.toml",
    "src/config.py",
    "src/features.py",
    "src/evaluation.py",
    "src/inference.py",
]

# Folder yang di-upload ke Space (semua isinya)
SPACE_FOLDERS = [
    "output",
    "figure",
]

# File model yang di-upload ke Model repo
MODEL_FILES = [
    "output/xgboost_model.pkl",
    "output/xgboost_q10.pkl",
    "output/xgboost_q90.pkl",
    "output/feature_scaler.pkl",
    "output/target_scaler.pkl",
    "output/model_config.json",
    "output/evaluation_results.csv",
    "output/comparison_table.csv",
    "output/multistep_forecast_14d.csv",
    "output/walk_forward_results.csv",
    "output/walk_forward_blocked_results.csv",
]

FIGURE_FOLDER = "figure"


# ── Helpers ─────────────────────────────────────────────────────────────────

def ensure_repo(api: HfApi, repo_id: str, repo_type: str, private: bool = False):
    """Create repo jika belum ada."""
    try:
        kwargs = dict(repo_id=repo_id, repo_type=repo_type, private=private, exist_ok=True)
        if repo_type == "space":
            kwargs["space_sdk"] = "docker"
        create_repo(**kwargs)
        log.info(f"Repo ready: {repo_id} [{repo_type}]")
    except HfHubHTTPError as e:
        log.error(f"Failed to create repo {repo_id}: {e}")
        raise


def upload_individual_files(api: HfApi, files: list[str], repo_id: str, repo_type: str):
    """Upload file satu per satu dengan progress logging."""
    ok, skip = 0, 0
    for rel_path in files:
        local = ROOT / rel_path
        if not local.exists():
            log.warning(f"  SKIP (not found): {rel_path}")
            skip += 1
            continue
        log.info(f"  Uploading: {rel_path}")
        api.upload_file(
            path_or_fileobj=str(local),
            path_in_repo=rel_path,
            repo_id=repo_id,
            repo_type=repo_type,
        )
        ok += 1
    log.info(f"  → {ok} uploaded, {skip} skipped")


def make_space_requirements() -> str:
    """Return requirements.txt content safe untuk HF Spaces (no TF arch issues)."""
    return """# Core data
pandas>=2.0.0
numpy>=1.24.0,<2.0.0

# Visualization
matplotlib>=3.7.0
seaborn>=0.12.0
plotly>=5.18.0

# Machine learning
scikit-learn>=1.3.0
xgboost>=2.0.0
joblib>=1.3.0

# Statistical diagnostics
statsmodels>=0.14.0

# Dashboard
streamlit>=1.32.0

# Production API
fastapi>=0.110.0
uvicorn[standard]>=0.27.0
pydantic>=2.0.0

# Live market data
yfinance>=0.2.40

# Model explainability
shap>=0.45.0
"""


# ── Space upload ─────────────────────────────────────────────────────────────

def upload_space(api: HfApi, repo_id: str, private: bool = False):
    """Upload ke HF Spaces (Streamlit app)."""
    log.info(f"\n{'='*60}")
    log.info(f"UPLOADING SPACE → {repo_id}")
    log.info('='*60)

    ensure_repo(api, repo_id, "space", private)

    # Upload individual code files
    upload_individual_files(api, SPACE_FILES, repo_id, "space")

    # Upload folders (output/ dan figure/)
    for folder in SPACE_FOLDERS:
        local_folder = ROOT / folder
        if local_folder.exists():
            log.info(f"  Uploading folder: {folder}/")
            api.upload_folder(
                folder_path=str(local_folder),
                path_in_repo=folder,
                repo_id=repo_id,
                repo_type="space",
                ignore_patterns=["*.keras", "*.h5"],  # skip large TF files
            )
        else:
            log.warning(f"  SKIP (not found): {folder}/")

    # Upload src/ folder
    src_folder = ROOT / "src"
    if src_folder.exists():
        log.info("  Uploading folder: src/")
        api.upload_folder(
            folder_path=str(src_folder),
            path_in_repo="src",
            repo_id=repo_id,
            repo_type="space",
        )

    # Overwrite requirements.txt dengan versi Space-safe
    log.info("  Writing Space-compatible requirements.txt")
    space_req = make_space_requirements()
    req_tmp = ROOT / "_space_requirements_tmp.txt"
    req_tmp.write_text(space_req)
    api.upload_file(
        path_or_fileobj=str(req_tmp),
        path_in_repo="requirements.txt",
        repo_id=repo_id,
        repo_type="space",
    )
    req_tmp.unlink()

    url = f"https://huggingface.co/spaces/{repo_id}"
    log.info(f"\n✅ Space uploaded!")
    log.info(f"   → {url}")
    return url


# ── Model repo upload ─────────────────────────────────────────────────────────

MODEL_CARD_TEMPLATE = '''---
language:
- id
- en
tags:
- time-series
- forecasting
- xgboost
- finance
- indonesia
- exchange-rate
license: mit
metrics:
- mape
- r2
model_type: xgboost
datasets:
- custom
---

# USD/IDR Exchange Rate Forecasting — XGBoost Model

**MAE: 37.9 IDR | MAPE: 0.224% | R²: 0.984**

Trained on daily USD/IDR data from 2000–2026 using 27 macroeconomic and technical features.

## Usage

```python
import joblib, json, numpy as np

xgb = joblib.load("xgboost_model.pkl")
cfg = json.load(open("model_config.json"))

# X shape: (n_samples, 27)
preds = xgb.predict(X)  # returns log-returns
```

## Back-transform to price level

```python
# Recursive forecast
prices = [current_price]
for ret in preds:
    prices.append(prices[-1] * np.exp(ret))
```

## Files

| File | Description |
|------|-------------|
| `xgboost_model.pkl` | Main XGBoost model (log-return target) |
| `xgboost_q10.pkl` | Quantile 10% (lower CI) |
| `xgboost_q90.pkl` | Quantile 90% (upper CI) |
| `feature_scaler.pkl` | StandardScaler for features |
| `model_config.json` | Feature columns + config |
| `evaluation_results.csv` | Test set metrics |

For the full interactive dashboard: [HF Spaces]({space_url})
'''


def upload_model(api: HfApi, repo_id: str, space_repo_id: str = "", private: bool = False):
    """Upload model artifacts ke HF Model Hub."""
    log.info(f"\n{'='*60}")
    log.info(f"UPLOADING MODEL → {repo_id}")
    log.info('='*60)

    ensure_repo(api, repo_id, "model", private)

    # Upload model files
    upload_individual_files(api, MODEL_FILES, repo_id, "model")

    # Upload figures
    fig_folder = ROOT / FIGURE_FOLDER
    if fig_folder.exists():
        log.info(f"  Uploading folder: {FIGURE_FOLDER}/")
        api.upload_folder(
            folder_path=str(fig_folder),
            path_in_repo=FIGURE_FOLDER,
            repo_id=repo_id,
            repo_type="model",
        )

    # Upload model card README
    space_url = f"https://huggingface.co/spaces/{space_repo_id}" if space_repo_id else ""
    card_text = MODEL_CARD_TEMPLATE.format(space_url=space_url)
    card_tmp = ROOT / "_model_card_tmp.md"
    card_tmp.write_text(card_text)
    api.upload_file(
        path_or_fileobj=str(card_tmp),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
    )
    card_tmp.unlink()

    url = f"https://huggingface.co/models/{repo_id}"
    log.info(f"\n✅ Model uploaded!")
    log.info(f"   → {url}")
    return url


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Upload USD/IDR Forecasting project ke Hugging Face Hub",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Upload Space (Streamlit demo)
  python upload_to_hf.py --space mirzafathir/usd-idr-forecasting

  # Upload Model (artifacts)
  python upload_to_hf.py --model mirzafathir/usd-idr-xgboost

  # Upload keduanya sekaligus
  python upload_to_hf.py --all mirzafathir

  # Private repos
  python upload_to_hf.py --all mirzafathir --private

Login dulu:
  huggingface-cli login
  # atau: export HF_TOKEN=hf_...
        """,
    )
    p.add_argument("--space",   metavar="REPO_ID", help="Upload Space (e.g. username/usd-idr-forecasting)")
    p.add_argument("--model",   metavar="REPO_ID", help="Upload Model (e.g. username/usd-idr-xgboost)")
    p.add_argument("--all",     metavar="USERNAME", help="Upload Space + Model (username prefix)")
    p.add_argument("--private", action="store_true", help="Buat repo sebagai private")
    p.add_argument("--token",   metavar="HF_TOKEN", default=os.environ.get("HF_TOKEN"), help="HF token (default: env HF_TOKEN)")
    return p.parse_args()


def main():
    args = parse_args()

    if not any([args.space, args.model, args.all]):
        print("Error: harus pilih --space, --model, atau --all USERNAME")
        print("Contoh: python upload_to_hf.py --all mirzafathir")
        sys.exit(1)

    api = HfApi(token=args.token)

    # Verifikasi login
    try:
        user = api.whoami()
        log.info(f"Logged in as: {user['name']}")
    except Exception:
        log.error("Tidak bisa login ke Hugging Face!")
        log.error("Jalankan: huggingface-cli login")
        log.error("atau set: export HF_TOKEN=hf_xxxxx")
        sys.exit(1)

    space_url = model_url = ""

    if args.all:
        username = args.all.rstrip("/")
        space_repo = f"{username}/usd-idr-forecasting"
        model_repo = f"{username}/usd-idr-xgboost"
        space_url = upload_space(api, space_repo, args.private)
        model_url = upload_model(api, model_repo, space_repo, args.private)

    else:
        if args.space:
            space_url = upload_space(api, args.space, args.private)
        if args.model:
            space_repo = args.space or ""
            model_url = upload_model(api, args.model, space_repo, args.private)

    print("\n" + "="*60)
    print("UPLOAD SELESAI!")
    print("="*60)
    if space_url:
        print(f"  🎮 Space (Dashboard):  {space_url}")
    if model_url:
        print(f"  🤖 Model artifacts:    {model_url}")
    print()
    print("Tip: Space mungkin perlu 1-2 menit untuk build pertama kali.")


if __name__ == "__main__":
    main()
