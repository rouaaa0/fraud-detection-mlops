"""API tests using FastAPI's in-process test client (no server needed)."""
import pandas as pd
from fastapi.testclient import TestClient

from app.api import app
from fraud.config import SAMPLES_PATH, TARGET

client = TestClient(app)
samples = pd.read_parquet(SAMPLES_PATH)


def tx(i):
    return {k: float(v) for k, v in samples.drop(columns=TARGET).iloc[i].items()}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_single():
    r = client.post("/predict", json=tx(0))
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"fraud_probability", "is_fraud", "threshold", "top_reasons"}


def test_predict_batch():
    r = client.post("/predict/batch", json=[tx(i) for i in range(5)])
    assert r.status_code == 200 and len(r.json()) == 5


def test_invalid_payload_returns_422():
    r = client.post("/predict", json={"Amount": "not a number"})
    assert r.status_code == 422
