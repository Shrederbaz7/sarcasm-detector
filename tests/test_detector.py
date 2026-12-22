"""Unit-тесты для SarcasmDetector с мокированным pipeline."""
import pytest
from unittest.mock import patch, MagicMock
from src.detector import SarcasmDetector, LABEL_MAP


@pytest.fixture
def mock_pipeline():
    """Мокирует transformers.pipeline, возвращает фейковый результат."""
    with patch("src.detector.pipeline") as mock_pipe:
        # Фейковый результат pipeline: LABEL_1 = sarcasm
        mock_pipe.return_value.return_value = [{"label": "LABEL_1", "score": 0.95}]
        yield mock_pipe


@pytest.fixture
def detector(mock_pipeline):
    """Создаёт SarcasmDetector с мокированным pipeline."""
    return SarcasmDetector("fake/model/path")


class TestSarcasmDetectorInit:
    """Тесты инициализации детектора."""

    def test_pipeline_called_with_correct_args(self, mock_pipeline):
        """pipeline вызывается с правильными аргументами."""
        SarcasmDetector("fake/model/path")
        mock_pipeline.assert_called_once_with(
            "text-classification",
            model="fake/model/path",
            tokenizer="fake/model/path",
            device=-1,
            truncation=True,
            max_length=64,
        )


class TestSarcasmDetectorPredict:
    """Тесты метода predict."""

    def test_predict_returns_correct_label(self, detector):
        """predict возвращает корректную метку из LABEL_MAP."""
        result = detector.predict("test text")
        assert result["label"] == LABEL_MAP[1]  # "sarcasm"
        assert result["probability"] == 0.95

    def test_predict_returns_dict_with_required_keys(self, detector):
        """predict возвращает словарь с ключами label и probability."""
        result = detector.predict("test text")
        assert "label" in result
        assert "probability" in result

    def test_predict_raises_on_empty_text(self, detector):
        """predict raises ValueError на пустой строке."""
        with pytest.raises(ValueError, match="Text cannot be empty"):
            detector.predict("")

    def test_predict_raises_on_whitespace_text(self, detector):
        """predict raises ValueError на строке из пробелов."""
        with pytest.raises(ValueError, match="Text cannot be empty"):
            detector.predict("   ")

    def test_predict_probability_is_float(self, detector):
        """probability возвращается как float."""
        result = detector.predict("test text")
        assert isinstance(result["probability"], float)
