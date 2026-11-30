"""Load the trained model once and score transactions, with a reason for each decision.

Both the API (app/api.py) and the dashboard (app/dashboard.py) use this class,
so the scoring logic lives in exactly one place.
"""
from functools import lru_cache

import joblib
import pandas as pd
import shap

from fraud.config import MODEL_PATH


class FraudPredictor:
    def __init__(self, model_path=MODEL_PATH):
        # joblib uses pickle: only load model files you produced yourself (fraud.train).
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.threshold = bundle["threshold"]
        self.features = bundle["features"]
        self.model_name = bundle["model_name"]
        # SHAP explains tree models (XGBoost) exactly and quickly.
        self.explainer = shap.TreeExplainer(self.model) if self.model_name == "xgboost" else None

    def _frame(self, transactions):
        """Accept a dict, a list of dicts or a DataFrame; return columns in training order."""
        if isinstance(transactions, dict):
            transactions = [transactions]
        df = pd.DataFrame(transactions)
        missing = set(self.features) - set(df.columns)
        if missing:
            raise ValueError(f"Missing features: {sorted(missing)}")
        return df[self.features].astype("float32")

    def predict(self, transactions, top_k=3):
        """Return one result per transaction: fraud probability, decision and top reasons."""
        X = self._frame(transactions)
        probs = self.model.predict_proba(X)[:, 1]
        shap_values = self.explainer.shap_values(X) if self.explainer else None

        results = []
        for i, p in enumerate(probs):
            reasons = []
            if shap_values is not None:
                # Positive SHAP value = pushes towards fraud; negative = towards legit.
                contrib = pd.Series(shap_values[i], index=self.features)
                top = contrib.abs().sort_values(ascending=False).head(top_k).index
                reasons = [
                    {"feature": f, "value": float(X.iloc[i][f]), "impact": round(float(contrib[f]), 4)}
                    for f in top
                ]
            results.append({
                "fraud_probability": round(float(p), 6),
                "is_fraud": bool(p >= self.threshold),
                "threshold": round(self.threshold, 6),
                "top_reasons": reasons,
            })
        return results


@lru_cache(maxsize=1)
def get_predictor() -> FraudPredictor:
    """Load the model only once per process."""
    return FraudPredictor()
