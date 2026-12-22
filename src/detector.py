import logging
from typing import Dict

from transformers import pipeline

logger = logging.getLogger(__name__)

LABEL_MAP = {0: "not_sarcasm", 1: "sarcasm"}


class SarcasmDetector:
    """Загрузка весов DistilBERT и инференс сарказма."""

    def __init__(self, model_path: str) -> None:
        logger.info(f"Loading model from {model_path}")
        self._pipe = pipeline(
            "text-classification",
            model=model_path,
            tokenizer=model_path,
            device=-1,
            truncation=True,
            max_length=64,
        )
        logger.info("Model loaded successfully")

    def predict(self, text: str) -> Dict[str, object]:
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")
        result = self._pipe(text)[0]
        label_key = str(result["label"])
        cls_id = int(label_key[-1])
        return {
            "label": LABEL_MAP[cls_id],
            "probability": float(result["score"]),
        }
