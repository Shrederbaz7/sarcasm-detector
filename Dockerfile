FROM python:3.11-slim

WORKDIR /app

COPY requirements-no-torch.txt .
RUN pip install --no-cache-dir -r requirements-no-torch.txt

COPY src/ ./src/
COPY main.py .
COPY download_weights.py .

RUN python download_weights.py

EXPOSE 1234

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "1234"]