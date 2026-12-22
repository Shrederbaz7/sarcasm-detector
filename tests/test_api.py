"""Integration-тесты для FastAPI приложения через httpx.TestClient."""
import pytest
from httpx import AsyncClient, ASGITransport
from main import app


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def client():
    """Создаёт тестовый клиент для FastAPI приложения."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest.mark.anyio
class TestHealthEndpoint:
    """Тесты эндпоинта /health."""

    async def test_health_returns_200(self, client):
        """GET /health возвращает 200."""
        response = await client.get("/health")
        assert response.status_code == 200

    async def test_health_returns_correct_structure(self, client):
        """GET /health возвращает status и model_loaded."""
        response = await client.get("/health")
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data
        assert data["status"] == "ok"


@pytest.mark.anyio
class TestPredictEndpoint:
    """Тесты эндпоинта /predict."""

    async def test_predict_returns_200(self, client):
        """POST /predict с валидным текстом возвращает 200."""
        response = await client.post(
            "/predict",
            json={"text": "Oh great, another meeting"},
        )
        assert response.status_code == 200

    async def test_predict_returns_label_and_probability(self, client):
        """POST /predict возвращает label и probability."""
        response = await client.post(
            "/predict",
            json={"text": "Oh great, another meeting"},
        )
        data = response.json()
        assert "label" in data
        assert "probability" in data
        assert data["label"] in ["sarcasm", "not_sarcasm"]
        assert 0.0 <= data["probability"] <= 1.0

    async def test_predict_empty_text_returns_422(self, client):
        """POST /predict с пустым текстом возвращает 422."""
        response = await client.post(
            "/predict",
            json={"text": ""},
        )
        assert response.status_code == 422

    async def test_predict_missing_text_returns_422(self, client):
        """POST /predict без поля text возвращает 422."""
        response = await client.post(
            "/predict",
            json={},
        )
        assert response.status_code == 422
