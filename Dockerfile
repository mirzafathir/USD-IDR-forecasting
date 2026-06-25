# ── Stage 1: base ─────────────────────────────────────────────────────────
FROM python:3.11-slim AS base

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 curl && \
    rm -rf /var/lib/apt/lists/*

COPY requirements_space.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# ── Stage 2: copy project ─────────────────────────────────────────────────
FROM base AS app

COPY . .

RUN mkdir -p output figure

# HF Spaces Docker requires port 7860
EXPOSE 7860

CMD ["streamlit", "run", "app.py", \
     "--server.port=7860", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]
