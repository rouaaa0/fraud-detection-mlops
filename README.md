# 🛡️ Credit-Card Fraud Detection: from notebook to production

An end-to-end machine learning project that detects fraudulent card transactions and **explains every decision**.
It covers the full lifecycle: data, model comparison, experiment tracking, explainability, a REST API,
an interactive dashboard, tests, Docker and CI.

![CI](https://github.com/rouaaa0/fraud-detection-mlops/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12-blue) ![XGBoost](https://img.shields.io/badge/model-XGBoost-orange)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688) ![MLflow](https://img.shields.io/badge/tracking-MLflow-0194E2)

### 🔗 [**Try the live demo →**](https://rouaaa0-fraud-detection-mlops-appdashboard-vrri5i.streamlit.app)
Score real transactions the model has never seen, and see *why* it flags each one.

👉 **https://rouaaa0-fraud-detection-mlops-appdashboard-vrri5i.streamlit.app**

## 📊 Results (held-out test set: 56,962 transactions, 99 frauds)

| Model | PR-AUC | ROC-AUC | Precision | Recall | Frauds caught | False alarms |
|---|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0.775 | 0.968 | 0.89 | 0.82 | 81 / 99 | 10 |
| **XGBoost** | **0.875** | **0.976** | **0.93** | **0.84** | **83 / 99** | **6** |

> In plain words: the model catches **84% of frauds**, and **93% of its alerts are real fraud**.
> It raises only **6 false alarms in ~57,000 legitimate transactions**.

### Why not accuracy?
Only **0.17%** of transactions are fraud. A model that always answers "legit" would score **99.83% accuracy** and catch nothing.
So I use **PR-AUC**, **precision** and **recall**, and I tune the decision threshold on a separate validation set instead of using the default 0.5.

| What drives the fraud score (SHAP) | Confusion matrix |
|---|---|
| ![SHAP](reports/figures/shap_summary.png) | ![CM](reports/figures/confusion_matrix_xgboost.png) |

## 🏗️ Architecture

```
 OpenML dataset ──► fraud.data ──► fraud.train ──► models/model.joblib ──┬──► FastAPI  /predict  (+ SHAP reasons)
                                     │                                     └──► Streamlit dashboard
                                     └──► MLflow (params, metrics, plots)
 GitHub Actions: lint ► unit tests ► model-quality gate ► API tests ► Docker build + smoke test
```

## 🔑 What makes it more than a notebook

- **Honest evaluation**: a stratified 60/20/20 train/validation/test split. The threshold is chosen on validation, and results are reported once on test.
- **Imbalance handling**: `scale_pos_weight` (XGBoost) and `class_weight="balanced"` (baseline), with no synthetic data leaking into the test set.
- **Explainability**: every API prediction returns its top SHAP reasons, so an analyst can see *why* a transaction was flagged.
- **Experiment tracking**: every run's parameters, metrics and plots are logged to MLflow.
- **Model quality gate in CI**: the build fails if recall on unseen frauds drops below 70% or false alarms exceed 10%.
- **Production-ready serving**: a typed FastAPI schema generated from the feature list, a batch endpoint, and a Docker image that runs as a non-root user with a healthcheck.

## 🚀 Run it yourself

```bash
make setup       # create venv + install
make data        # download dataset (~150 MB, from OpenML)
make train       # train + log to MLflow + save best model
make test        # 9 tests
make api         # http://127.0.0.1:8000/docs
make dashboard   # http://localhost:8501
make mlflow      # http://127.0.0.1:5000
```

Example request:

```bash
curl -X POST localhost:8000/predict -H "content-type: application/json" \
  -d '{"V1": -2.3, "V2": 1.9, "...": "...", "V28": 0.1, "Amount": 3.79}'
```
```json
{
  "fraud_probability": 0.9987,
  "is_fraud": true,
  "threshold": 0.556,
  "top_reasons": [
    {"feature": "V14", "value": -4.18, "impact": 4.14},
    {"feature": "V10", "value": -4.51, "impact": 1.41},
    {"feature": "V3",  "value": -4.01, "impact": 1.13}
  ]
}
```

## 🧪 Testing

```bash
make test        # or: .venv/bin/pytest -v
```

| Test file | What it checks |
|---|---|
| `tests/test_metrics.py` | Threshold selection and fraud/false-alarm counting are correct |
| `tests/test_model.py` | **Quality gate**: on unseen transactions, recall ≥ 70% and false-alarm rate ≤ 10% |
| `tests/test_api.py` | `/health`, `/predict`, `/predict/batch` work and bad input returns HTTP 422 |

The same tests run automatically on every push via GitHub Actions, followed by a Docker build and smoke test.

## 📁 Project structure

```
src/fraud/   config.py · data.py · train.py · predict.py
app/         api.py (FastAPI) · dashboard.py (Streamlit)
tests/       unit tests · model quality gate · API tests
models/      trained model + 50 unseen test transactions for the demo
reports/     metrics.json + figures
```

## 📚 Data

[Credit Card Fraud Detection](https://www.openml.org/d/1597): 284,807 transactions by European cardholders over two days in September 2013, collected by the
Machine Learning Group of ULB (Université Libre de Bruxelles) and Worldline. Features V1–V28 are PCA components (anonymised for confidentiality).
The OpenML version does not include the `Time` column.

## 🔮 Next steps

- Cost-sensitive threshold (a missed fraud costs more than a false alarm)
- Drift monitoring on incoming transactions (Evidently)
- Deploy the API publicly (Render / Hugging Face Spaces)
