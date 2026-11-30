"""REST API that serves the fraud model.

Run locally:  uvicorn app.api:app --reload
Then open http://127.0.0.1:8000/docs for interactive, auto-generated documentation.
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, create_model

from fraud.config import FEATURES
from fraud.predict import get_predictor

app = FastAPI(
    title="Credit-Card Fraud Detection API",
    description="Scores card transactions with XGBoost and explains each decision with SHAP.",
    version="1.0.0",
)

# Build the request schema from the feature list, so it can never drift from training.
Transaction = create_model(
    "Transaction",
    **{f: (float, Field(..., description="Transaction amount" if f == "Amount" else "Anonymised PCA feature"))
       for f in FEATURES},
)


class Reason(BaseModel):
    feature: str
    value: float
    impact: float = Field(description="SHAP value: >0 pushes towards fraud, <0 towards legit")


class Prediction(BaseModel):
    fraud_probability: float
    is_fraud: bool
    threshold: float
    top_reasons: list[Reason]


@app.get("/health")
def health():
    p = get_predictor()
    return {"status": "ok", "model": p.model_name, "threshold": p.threshold}


@app.post("/predict", response_model=Prediction)
def predict(tx: Transaction):
    return get_predictor().predict(tx.model_dump())[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(txs: list[Transaction]):
    if len(txs) > 1000:
        raise HTTPException(status_code=413, detail="Send at most 1000 transactions per request")
    return get_predictor().predict([t.model_dump() for t in txs])
