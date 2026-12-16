import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.detector import SarcasmDetector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

MODEL_PATH = "model/distilbert_sarcasm"
_detector: SarcasmDetector | None = None


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=512)


class PredictResponse(BaseModel):
    label: str
    probability: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _detector
    _detector = SarcasmDetector(MODEL_PATH)
    logger.info("model loaded, ready")
    yield


app = FastAPI(title="Sarcasm Detector", version="0.1.0", lifespan=lifespan)


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    try:
        return PredictResponse(**_detector.predict(req.text))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
