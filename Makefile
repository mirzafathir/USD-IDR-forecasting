# venv/bin/pip has a stale path — always use python -m pip instead
PYTHON   := venv/bin/python3.11
PIP_INSTALL := venv/bin/python3.11 -m pip install

.PHONY: help install train train-fast serve api docker-up docker-down clean lint

help:
	@echo "USD/IDR Forecasting Pipeline"
	@echo "-----------------------------"
	@echo "  make install      Install all dependencies into venv"
	@echo "  make train        Full training with GridSearchCV (~60-90 min)"
	@echo "  make train-fast   Fast training with fixed params (~15-20 min)"
	@echo "  make serve        Launch Streamlit dashboard (port 8501)"
	@echo "  make api          Launch FastAPI inference server (port 8000)"
	@echo "  make docker-up    Build & start all services via docker-compose"
	@echo "  make docker-down  Stop all docker services"
	@echo "  make clean        Remove model artifacts and generated files"
	@echo "  make lint         Run basic syntax checks"

install:
	$(PIP_INSTALL) --upgrade pip
	$(PIP_INSTALL) -r requirements.txt
	@echo "✓ Dependencies installed"

train:
	$(PYTHON) train_fp.py
	@echo "✓ Full training complete — artifacts saved to output/"

train-fast:
	$(PYTHON) train_fp.py --fast
	@echo "✓ Fast training complete — artifacts saved to output/"

serve:
	@echo "→ Starting Streamlit on http://localhost:8501"
	$(PYTHON) -m streamlit run app.py \
		--server.port=8501 \
		--server.address=localhost \
		--server.headless=false

api:
	@echo "→ Starting FastAPI on http://localhost:8000"
	@echo "→ Swagger docs: http://localhost:8000/docs"
	$(PYTHON) -m uvicorn api:app --reload --host 0.0.0.0 --port 8000

docker-up:
	docker-compose up --build -d
	@echo "✓ Services running:"
	@echo "  Dashboard → http://localhost:8501"
	@echo "  API       → http://localhost:8000"
	@echo "  API docs  → http://localhost:8000/docs"

docker-down:
	docker-compose down
	@echo "✓ All services stopped"

clean:
	rm -rf output/*.pkl output/*.keras output/*.json output/*.csv
	rm -rf figure/*.png
	@echo "✓ Artifacts cleaned (source code preserved)"

lint:
	$(PYTHON) -m py_compile train_fp.py app.py api.py
	$(PYTHON) -m py_compile src/config.py src/features.py src/evaluation.py src/inference.py
	@echo "✓ All files pass syntax check"
