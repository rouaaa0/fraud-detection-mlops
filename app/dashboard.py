"""Interactive dashboard: model results + live scoring of real test transactions.

Run locally:  streamlit run app/dashboard.py
"""
import json
import sys
from pathlib import Path

# Make `src/` importable even when the package isn't pip-installed
# (e.g. on Streamlit Community Cloud, which only installs requirements.txt).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import plotly.express as px
import streamlit as st

from fraud.config import FIGURES_DIR, METRICS_PATH, SAMPLES_PATH, TARGET
from fraud.predict import get_predictor

st.set_page_config(page_title="Fraud Detection", page_icon="🛡️", layout="wide")
st.title("🛡️ Credit-Card Fraud Detection")
st.caption("XGBoost model trained on 284,807 real (anonymised) European card transactions · "
           "explained with SHAP · tracked with MLflow")

predictor = get_predictor()
metrics = json.loads(METRICS_PATH.read_text())
best = metrics[predictor.model_name]

# --- Headline numbers -----------------------------------------------------------
st.subheader("How well does it work? (held-out test set: 56,962 transactions, 99 frauds)")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Frauds caught", f"{best['frauds_caught']} / {best['frauds_caught'] + best['frauds_missed']}",
          f"recall {best['recall']:.0%}")
c2.metric("Alerts that are real fraud", f"{best['precision']:.0%}", "precision")
c3.metric("False alarms", best["false_alarms"], "out of ~57k legit", delta_color="off")
c4.metric("PR-AUC", f"{best['pr_auc']:.3f}",
          f"+{best['pr_auc'] - metrics['logistic_regression']['pr_auc']:.3f} vs baseline")

comp = pd.DataFrame(metrics).T[["pr_auc", "roc_auc", "precision", "recall", "f1"]]
comp = comp.rename(index={"logistic_regression": "Logistic Regression (baseline)", "xgboost": "XGBoost"},
                   columns={"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "precision": "Precision",
                            "recall": "Recall", "f1": "F1"})
fig = px.bar(comp.reset_index().melt(id_vars="index"), x="variable", y="value", color="index",
             barmode="group", labels={"variable": "", "value": "", "index": "Model"},
             title="XGBoost vs Logistic Regression baseline")
fig.update_yaxes(range=[0.6, 1])
st.plotly_chart(fig, width="stretch")

col_a, col_b = st.columns(2)
col_a.image(str(FIGURES_DIR / "shap_summary.png"), caption="Global feature importance (SHAP)")
col_b.image(str(FIGURES_DIR / f"confusion_matrix_{predictor.model_name}.png"), caption="Confusion matrix")

# --- Live scoring -----------------------------------------------------------------
st.divider()
st.subheader("Try it: score a real transaction the model has never seen")


@st.cache_data
def sample_transactions():
    # 25 frauds + 25 legit transactions from the TEST set - the model never trained on them.
    return pd.read_parquet(SAMPLES_PATH)


samples = sample_transactions()
kind = st.radio("Pick a transaction", ["Random", "A known fraud", "A known legit one"], horizontal=True)
if st.button("🎲 Score a transaction", type="primary") or "row" not in st.session_state:
    pool = {"Random": samples,
            "A known fraud": samples[samples[TARGET] == 1],
            "A known legit one": samples[samples[TARGET] == 0]}[kind]
    st.session_state.row = pool.sample(1).iloc[0]

row = st.session_state.row
result = predictor.predict(row.drop(TARGET).to_dict())[0]

left, right = st.columns([1, 2])
with left:
    verdict = "🚨 FRAUD" if result["is_fraud"] else "✅ Legit"
    st.markdown(f"### Model says: {verdict}")
    st.progress(min(result["fraud_probability"], 1.0),
                text=f"Fraud probability: {result['fraud_probability']:.2%}")
    st.write(f"Amount: **€{row['Amount']:.2f}**")
    st.write(f"Ground truth: **{'Fraud' if row[TARGET] == 1 else 'Legit'}**")
with right:
    reasons = pd.DataFrame(predictor.predict(row.drop(TARGET).to_dict(), top_k=8)[0]["top_reasons"])
    reasons["direction"] = reasons["impact"].apply(lambda v: "→ fraud" if v > 0 else "→ legit")
    fig = px.bar(reasons.iloc[::-1], x="impact", y="feature", color="direction", orientation="h",
                 color_discrete_map={"→ fraud": "#d62728", "→ legit": "#2ca02c"},
                 title="Why? Top factors behind this decision (SHAP)")
    st.plotly_chart(fig, width="stretch")
