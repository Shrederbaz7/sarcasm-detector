# Sarcasm Detection in News Headlines

> ML microservice that classifies news headlines as sarcastic or real. API accepts text, returns class and probability.

![Python](https://img.shields.io/badge/python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED)
![Model](https://img.shields.io/badge/DistilBERT-macro--F1%200.928-yellow)
![License](https://img.shields.io/badge/license-MIT-green)

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Data](#data)
- [Architecture](#architecture)
- [Methodology](#methodology)
- [Results](#results)
- [Model Selection](#model-selection)
- [Installation](#installation)
- [Usage](#usage)
- [API](#api)
- [Project Structure](#project-structure)
- [Limitations](#limitations)
- [TODO](#todo)

---

## Problem Statement

Sarcasm in headlines is a pragmatic signal (level of intent), not a lexical one (level of words). Classical bag-of-words methods (TF-IDF, term frequency inverse document frequency) miss paraphrase and inversion, so they cap near F1 0.74 on this task.

Goal: ship a reproducible service with macro-F1 > 0.75 and CPU latency < 100 ms per request.

## Data

| Field | Value |
|---|---|
| Source | [News Headlines Dataset for Sarcasm Detection v2](https://www.kaggle.com/datasets/rmisra/news-headlines-dataset-for-sarcasm-detection) |
| Rows | 28 503 headlines (after cleaning) |
| Classes | 14 951 not_sarcasm (52.5%), 13 552 sarcasm (47.5%) |
| Split | 22 802 train / 5 701 test (stratified, seed=42) |
| Language | English (The Onion / HuffPost) |
| Quality | no empty rows, no duplicates, labels cast to int |

Class balance is near 50/50, so macro-F1 (mean F1 across classes, unweighted) is the correct metric; accuracy would be misleading on a balanced set.

---

## Architecture

```mermaid
flowchart LR
    U[User / curl] -->|POST /predict text| API[FastAPI :1234]
    API --> DET[src.detector.SarcasmDetector]
    DET -->|load once at boot| W[(model.safetensors 268 MB)]
    DET -->|distilbert-base-uncased| P[pipeline tokenize + forward + argmax]
    P -->|label + probability| API
    API --> U
```

Data flow: request arrives at FastAPI endpoint, `SarcasmDetector` (loaded once via `lifespan`) runs HuggingFace `pipeline` (tokenize, DistilBERT forward-pass, argmax), returns class + probability. Model weights (268 MB safetensors) are loaded into memory at startup (~2 s CPU), then each inference takes ~31 ms.

---

## Methodology

Four models, evaluated via 5-fold stratified OOF (out-of-fold, each fold trains on 4/5 and validates on 1/5; seed=7575 ensures reproducible splits across models). Metric: macro-F1 (mean F1 across classes, unweighted, correct for balanced 52.5/47.5 split).

| # | Model | Input features | Rationale |
|---|---|---|---|
| 1 | TF-IDF + Logistic Regression | TF-IDF bigrams + len + upper_ratio | Lexical baseline; fast, interpretable |
| 2 | TF-IDF + CatBoost | same | Gradient boosting on sparse vector |
| 3 | SentenceTransformer + Logistic Regression | paraphrase-multilingual-MiniLM-L12-v2 (384-dim) + len + upper_ratio | Contextual embeddings capture paraphrase |
| 4 | Fine-tuned DistilBERT | raw headline, 64 tokens | Transformer fine-tuned on task; pragmatic signal |

Shared preprocessing: lowercase, nltk tokenization, English stopwords (models 1-2 only). Models 3-4 take raw text, no manual tokenization.

---

## Results

| Model | Macro-F1 | Latency (ms/req) | Throughput (req/s) |
|---|---|---|---|
| TF-IDF + LogReg | 0.738 | 1.74 | 575 |
| TF-IDF + CatBoost | 0.731 | 14.52 | 69 |
| ST + LogReg | 0.810 | 11.08 | 90 |
| **DistilBERT** | **0.928** | **31.13** | **32** |

DistilBERT outperforms the next best (ST+LogReg) by +0.12 F1. TF-IDF methods cap near 0.74 because sarcasm is a pragmatic signal (intent level), not a lexical one (word level), so bag-of-words misses paraphrase and inversion.

---

## Model Selection

**Chosen: DistilBERT.** Justification:
- Quality: +0.12 F1 over nearest competitor (ST+LogReg 0.810).
- Speed: 31 ms/req on CPU = 32 RPS. Headroom x3-6 for typical API load of 5-10 RPS.
- Alternative (TF-IDF+LogReg, 1.74 ms) rejected: F1 0.738, below usefulness threshold (26% errors on balanced classes).
- Alternative (ST+LogReg, 0.810) rejected: +0.12 F1 gap is too large to trade for 3x speedup in a quality-sensitive task.

---

## Installation

### Prerequisites

- Docker Desktop 4.x+ (WSL2 backend on Windows, or native Linux/macOS)
- 4 GB free RAM (image ~3 GB)

### Run

```bash
# Clone the repository
git clone https://github.com/<username>/sarcasm-detector.git
cd sarcasm-detector

# Download model weights (268 MB) into model/distilbert_sarcasm/
# Required files: config.json, model.safetensors, tokenizer.json, tokenizer_config.json

# Start the service
docker compose up --build -d

# Verify
curl -X POST http://localhost:1234/predict -H "Content-Type: application/json" -d "{\"text\": \"Area Woman Perfectly Happy With Her Husband's Boring Job\"}"
```

Expected response:
```json
{"label": "sarcasm", "probability": 0.9986}
```

---

## Usage

### Python client

```python
import requests

resp = requests.post(
    "http://localhost:1234/predict",
    json={"text": "Study Finds 9 Out Of 10 People Can't Tell When They're Being Sarcastic"},
)
print(resp.json())
# {'label': 'sarcasm', 'probability': 0.9978}
```

### PowerShell (Windows)

```powershell
Invoke-RestMethod -Uri http://localhost:1234/predict -Method POST -ContentType "application/json" -Body '{"text": "Local Man Has Very Strong Opinion About Sandwich"}'
```

---

## API

### POST /predict

| Field | Type | Constraint |
|---|---|---|
| `text` | string | 1..512 chars |

**Request:**
```json
{"text": "Nation's Moms Urge Everyone To Just Calm Down"}
```

**Response 200:**
```json
{"label": "sarcasm", "probability": 0.9941}
```

**Response 422 (validation error, empty text):**
```json
{"detail": [{"loc": ["body", "text"], "msg": "String should have at least 1 character", "type": "string_too_short"}]}
```

### Swagger UI

Auto-generated OpenAPI documentation at `http://localhost:1234/docs` after service start. Supports interactive request testing via "Try it out" button.

![Swagger UI](docs/swagger_predict.png)

![Swagger Response](docs/swagger_response.png)

---

## Project Structure

```
sarcasm-detector/
├── src/
│   ├── __init__.py
│   └── detector.py              # SarcasmDetector class: load weights, inference
├── model/
│   └── distilbert_sarcasm/      # DistilBERT weights (268 MB, excluded from git)
│       ├── config.json
│       ├── model.safetensors
│       ├── tokenizer.json
│       └── tokenizer_config.json
├── docs/
│   ├── swagger_predict.png      # Screenshot: POST /predict form
│   └── swagger_response.png     # Screenshot: 200 response body
├── main.py                      # FastAPI app: /predict endpoint, lifespan
├── requirements.txt             # Pinned dependencies
├── Dockerfile                   # python:3.11-slim + deps + code + weights
├── docker-compose.yaml          # Service: port 1234, restart unless-stopped
├── .dockerignore                # Exclude checkpoints, venv from build context
├── .gitignore                   # Exclude model/, .venv/, __pycache__
└── README.md
```

---

## Limitations

| Aspect | Detail |
|---|---|
| Domain | Trained on news headlines (The Onion / HuffPost). Degrades on conversational sarcasm (tweets, comments) |
| Language | English only. Multilingual requires model swap (e.g. xlm-roberta-base) |
| Input length | Truncated to 64 tokens (~15 words). Long articles lose context |
| GPU | Inference on CPU (31 ms/req). GPU acceleration via device=0 in detector.py + --gpus all in compose |
| Concurrency | Single-worker uvicorn (~32 RPS). Scale via --workers N or async batching |

---

## TODO

- [ ] Add GET /health endpoint for container orchestration probes
- [ ] Redis cache for repeated queries to reduce p95 latency
- [ ] A/B test: DistilBERT vs TinyDistilBERT on production traffic
- [ ] Multilingual support: swap to xlm-roberta-base, retrain on parallel corpus
- [ ] Batch inference endpoint POST /predict/batch for throughput optimization

---

## License

MIT
