from __future__ import annotations
import logging
from typing import Dict
from transformers import pipeline

logger = logging.getLogger(__name__)
LABEL_MAP = {0: "not_sarcasm", 1: "sarcasm"}

class SarcasmDetector:
    def __init__(self, model_path: str) -> None:
        self._pipe = pipeline(
            "text-classification",
            model=model_path,
            tokenizer=model_path,
            device=-1,
            truncation=True,
            max_length=64,
        )
        logger.info("SarcasmDetector loaded from %s", model_path)

    def predict(self, text: str) -> Dict[str, object]:
        if not text or not text.strip():
            raise ValueError("text must be non-empty")
        result = self._pipe(text)[0]
        label_key = result["label"]
        cls_id = int(label_key.split("_")[-1])
        return {
            "label": LABEL_MAP[cls_id],
            "probability": float(result["score"]),
        }
