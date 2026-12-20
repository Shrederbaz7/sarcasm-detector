
# Sarcasm Detection

An ML service for classifying news headlines as sarcastic or genuine.

## Objective

Build a service with macro-F1 > 0.75 and latency < 100 ms on CPU.

## Methodology

5 models were evaluated using 5-fold OOF (out-of-fold — training on 4/5, validation on 1/5, averaging), the macro-F1 metric (average F1 across classes, without weights — correct at a 52/47 balance). The final choice is based on the balance of quality and inference speed.


## Model

Trained model weights: [sredZZ/sarcasm-detector-weights](https://huggingface.co/sredZZ/sarcasm-detector-weights)


## Results

<style>
table {
  border-collapse: collapse;
  width: 100%;
  margin: 20px 0;
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}
th, td {
  border: 1px solid #999950;
  padding: 12px 15px;
  text-align: left;
  transition: all 0.2s ease;
  color: white;
}
th {
  background: linear-gradient(135deg, #556832 0%, #556832 100%);
  color: white;
  font-weight: 600;
  text-transform: uppercase;
  font-size: 0.9em;
  letter-spacing: 0.5px;
}
tr:nth-child(even) {
  background-color: #410b2e;
}
tr:hover {
  background-color: #3b5e52;
}
td:hover {
  background-color: #8e8334;
  transform: scale(1.02);
  box-shadow: 0 2px 8px rgba(0,0,0,0.15);
  cursor: pointer;
}
.highlight {
  background: linear-gradient(135deg, #325568 0%, #325568 100%);
  color: white;
  font-weight: bold;
}
.highlight:hover {
  background: linear-gradient(135deg, #154715 0%, #154715 100%);
}
</style>

<table>
  <thead>
    <tr>
      <th>Model</th>
      <th>Macro-F1</th>
      <th>Latency (ms/req)</th>
      <th>RPS</th>
      <th>Selection</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>TF-IDF + LogReg</td>
      <td>0.738</td>
      <td>1.74</td>
      <td>575</td>
      <td>No (F1 < 0.75)</td>
    </tr>
    <tr>
      <td>TF-IDF + CatBoost</td>
      <td>0.731</td>
      <td>14.52</td>
      <td>69</td>
      <td>No (F1 < 0.75)</td>
    </tr>
    <tr>
      <td>ST + LogReg</td>
      <td>0.810</td>
      <td>11.08</td>
      <td>90</td>
      <td>No (+0.12 F1 to DistilBERT)</td>
    </tr>
    <tr class="highlight">
      <td>DistilBERT</td>
      <td>0.928</td>
      <td>31.13</td>
      <td>32</td>
      <td>Yes</td>
    </tr>
  </tbody>
</table>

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

## Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/sredZZ/sarcasm-detector.git
cd sarcasm-detector

### Commands

```bash
# Building and running
docker compose up --build

# Stopping
docker compose down
```

The service is available at: http://localhost:1234/docs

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

**Response 422** — invalid request (empty text).

### GET /health

Health check.

**Response 200:**
```json
{
  "status": "ok"
}
```

## Project structure

```
sarcasm-detector
|   .dockerignore
|   .gitignore
|   docker-compose.yaml
|   Dockerfile
|   main.py
|   README.md
|   requirements-no-torch.txt
|
|---docs
|       docsresponse_example_1.jpg
|       predict_endpoint.png
|
|---experiments
|       sarcasm_d.ipynb
|
|---model
|   \---distilbert_sarcasm
|           config.json
|           model.safetensors
|           tokenizer.json
|           tokenizer_config.json
|           vocab.txt
|
\---src
        detector.py
        __init__.py
    
```

## Technologies

- **Python 3.11** — implementation language
- **FastAPI + Uvicorn** — web framework and ASGI server
- **HuggingFace Transformers** — library for working with transformers
- **DistilBERT** — a lightweight version of BERT (67 MB, fast inference)
- **Docker** — containerization for reproducibility

## Model limitations

<style>
.limitations-table th {
  background: linear-gradient(135deg, #2e410b 0%, #2e410b 100%);
}
.limitations-table td:hover {
  background-color: #0b4139;
}
</style>

<table class="limitations-table">
  <thead>
    <tr>
      <th>Aspect</th>
      <th>Limitation</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Domain</td>
      <td>Trained on news headlines (The Onion / HuffPost). Degrades on colloquial sarcasm (comments, tweets)</td>
    </tr>
    <tr>
      <td>Language</td>
      <td>English only. Multilingualism requires model replacement (e.g. xlm-roberta-base)</td>
    </tr>
    <tr>
      <td>Input length</td>
      <td>Pruning to 64 tokens (~15 words). Long texts (articles) lose their context</td>
    </tr>
    <tr>
      <td>GPU</td>
      <td>CPU inference (31 ms/request). GPU acceleration is possible via <code>device=0</code> in detector.py</td>
    </tr>
  </tbody>
</table>

## What can be improved for the future (sometime later)

- Add caching for frequent requests (Redis) to reduce p95 latency.
- A/B testing: compare DistilBERT with a lighter model (tinydistilbert) on production traffic.
- Multilingual support: replace the model with `xlm-roberta-base`, fine‑tune on a parallel corpus.

## Author

[sredZZ](https://huggingface.co/sredZZ)
