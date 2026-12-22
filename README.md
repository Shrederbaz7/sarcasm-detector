# Sarcasm Detection

An ML service for classifying news headlines as sarcastic or genuine.

## Objective

Build a service with macro-F1 > 0.75 and latency < 100 ms on CPU.

## Methodology

5 models were evaluated using 5-fold OOF (out-of-fold — training on 4/5, validation on 1/5, averaging), the macro-F1 metric (average F1 across classes, without weights — correct at a 52/47 balance). The final choice is based on the balance of quality and inference speed.

## Model

Trained model weights: [sredZZ/sarcasm-detector-weights](https://huggingface.co/sredZZ/sarcasm-detector-weights)

## Results

| Model | Macro-F1 | Latency (ms/req) | RPS (requests per second) | Selection |
|---|---|---|---|---|
| TF-IDF + LogReg | 0.738 | 1.74 | 575 | No (F1 < 0.75) |
| TF-IDF + CatBoost | 0.731 | 14.52 | 69 | No (F1 < 0.75) |
| ST + LogReg | 0.810 | 11.08 | 90 | No (+0.12 F1 to DistilBERT) |
| **DistilBERT** | **0.928** | **31.13** | **32** | **Yes** |

### Justification for the choice

**DistilBERT** was chosen as the final model:
- **Quality:** macro-F1 0.928 — +0.12 higher than the nearest competitor (ST+LogReg 0.810).
- **Speed:** 31 ms/request on CPU = 32 RPS. Margin ×3–6 for a typical API load of 5–10 RPS.
- **Alternatives rejected:**
  - TF-IDF+LogReg (1.74 ms, F1 0.738): the speed is excellent, but the F1 is below the utility threshold (26% errors on balanced classes).
  - ST+LogReg (11.08 ms, F1 0.810): 3 times faster than DistilBERT, but the sacrifice in quality is too great for the classification task.

## Launch

### Requirements

- Docker Desktop
- 2 GB of free space (image ~1.8 GB)

### Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/Shrederbaz7/sarcasm-detector.git
cd sarcasm-detector

# 2. Build and run (weights are downloaded automatically during build)
docker compose up --build

# 3. Stop
docker compose down
```

The service is available at: **http://localhost:1234/docs** (Swagger UI)

## API contract

### POST /predict

Text classification.

**Request:**
```json
{
  "text": "Oh great, another meeting that could have been an email"
}
```

**Response 200:**
```json
{
  "label": "sarcasm",
  "probability": 0.9986
}
```

**Response 422** — invalid request (empty text or text shorter than 1 character).

### GET /health

Health check for orchestrators (Docker, Kubernetes).

**Response 200:**
```json
{
  "status": "ok",
  "model_loaded": true
}
```

## Screenshots

### 1. Swagger UI — POST /predict

Interactive OpenAPI documentation generated automatically by FastAPI from Pydantic models.

![Swagger UI — POST /predict](docs/predict_endpoint.png)

### 2. Service response example

Example of a `200 OK` response for a sarcastic headline.

![Service response — label sarcasm, probability 0.9986](docs/docsresponse_example_1.jpg)

## Project structure

```
sarcasm-detector/
├── .dockerignore
├── .gitignore
├── docker-compose.yaml
├── Dockerfile
├── README.md
├── requirements.txt          # runtime dependencies (service only)
├── requirements-dev.txt      # dev dependencies (includes notebook libs)
├── download_weights.py       # downloads model weights from HuggingFace at build time
├── main.py                   # FastAPI application
├── src/
│   ├── __init__.py
│   └── detector.py           # SarcasmDetector class (model loading + inference)
├── model/                    # (created during Docker build, not committed to Git)
│   └── distilbert_sarcasm/
│       ├── config.json
│       ├── model.safetensors
│       ├── tokenizer.json
│       ├── tokenizer_config.json
│       └── vocab.txt
├── docs/
│   ├── docsresponse_example_1.jpg
│   └── predict_endpoint.png
├── tests/
│   ├── __init__.py
│   ├── test_detector.py      # unit tests with mocked pipeline
│   └── test_api.py           # integration tests (optional)
└── experiments/
    └── sarcasm_d.ipynb       # Jupyter notebook with EDA and model training
```

## Technologies

- **Python 3.11** — implementation language
- **FastAPI + Uvicorn** — web framework and ASGI (Asynchronous Server Gateway Interface) server
- **HuggingFace Transformers** — library for working with transformers
- **DistilBERT** — a lightweight version of BERT (67 MB, fast inference)
- **Docker** — containerization for reproducibility
- **pytest + httpx** — testing framework

## Model limitations

| Aspect | Limitation |
|---|---|
| Domain | Trained on news headlines (The Onion / HuffPost). Degrades on colloquial sarcasm (comments, tweets) |
| Language | English only. Multilingualism requires model replacement (e.g. `xlm-roberta-base`) |
| Input length | Pruning to 64 tokens (~15 words). Long texts (articles) lose their context |
| GPU | CPU inference (31 ms/request). GPU acceleration is possible via `device=0` in `detector.py` |

## What can be improved

- Add caching for frequent requests (Redis) to reduce p95 latency.
- A/B testing: compare DistilBERT with a lighter model (tinydistilbert) on production traffic.
- Multilingual support: replace the model with `xlm-roberta-base`, fine-tune on a parallel corpus.
- Add CI/CD pipeline (GitHub Actions) for automated testing and Docker image building.

## Author

**Smirnova Natalia**
- GitHub: [Shrederbaz7](https://github.com/Shrederbaz7)
- HuggingFace: [sredZZ](https://huggingface.co/sredZZ)
