import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.detector import SarcasmDetector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

logger = logging.getLogger(__name__)

MODEL_PATH = "model/distilbert_sarcasm"
_detector: Optional[SarcasmDetector] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _detector
    _detector = SarcasmDetector(MODEL_PATH)
    logger.info("model loaded, ready")
    yield
    _detector = None


app = FastAPI(
    title="Sarcasm Detection API",
    version="1.0.0",
    lifespan=lifespan,
)


class TextInput(BaseModel):
    text: str = Field(..., min_length=1, max_length=500)


class PredictionResponse(BaseModel):
    label: str
    probability: float


@app.post("/predict", response_model=PredictionResponse)
def predict(input: TextInput) -> PredictionResponse:
    if _detector is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    try:
        result = _detector.predict(input.text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return PredictionResponse(**result)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": _detector is not None}
