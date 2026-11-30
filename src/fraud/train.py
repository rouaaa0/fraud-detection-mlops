"""Train and compare fraud models, track them with MLflow, and save the best one.

Run with:  python -m fraud.train

What this script does, step by step:
  1. Load the data and split it into train / validation / test sets.
  2. Train two models:
       - Logistic Regression: a simple baseline to beat.
       - XGBoost: a gradient-boosted tree model, usually much stronger on tabular data.
  3. Pick a decision threshold on the VALIDATION set (not the default 0.5).
  4. Report final, honest numbers on the untouched TEST set.
  5. Log everything (params, metrics, plots, model) to MLflow.
  6. Save the best model + its threshold to models/model.joblib for the API and dashboard.

Why not just use accuracy? Only 0.17% of transactions are fraud. A model that says
"never fraud" scores 99.83% accuracy and is useless. So we use:
  - PR-AUC (average precision): how well the model ranks fraud above legit transactions.
  - Precision: of the transactions we flag, how many are really fraud?
  - Recall: of all real frauds, how many do we catch?
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")  # draw plots to files, no window needed
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from fraud.config import (
    FEATURES,
    FIGURES_DIR,
    METRICS_PATH,
    MODEL_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    ROOT,
    SAMPLES_PATH,
    TARGET,
)
from fraud.data import load


def split(df):
    """60% train / 20% validation / 20% test, keeping the fraud ratio identical in each.

    `stratify` matters here: with only 492 frauds, a random split could leave the
    test set with too few frauds to measure anything reliably.
    """
    X, y = df[FEATURES], df[TARGET]
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=RANDOM_STATE
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_models(y_train):
    """Return the candidate models, keyed by name."""
    # Ratio of legit to fraud (~577). XGBoost uses it to weigh each fraud more,
    # so the model doesn't just ignore the rare class.
    imbalance = float((y_train == 0).sum() / (y_train == 1).sum())
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000),
        ),
        "xgboost": XGBClassifier(
            n_estimators=400,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=imbalance,
            eval_metric="aucpr",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }


def best_threshold(y_true, scores):
    """Find the probability cut-off that maximises F1 (balance of precision & recall)."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    best = int(np.argmax(f1[:-1]))  # last P/R point has no threshold
    return float(thresholds[best])


def evaluate(y_true, scores, threshold):
    """Compute the metrics we care about at a given threshold."""
    y_pred = (scores >= threshold).astype(int)
    return {
        "pr_auc": average_precision_score(y_true, scores),
        "roc_auc": roc_auc_score(y_true, scores),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "frauds_caught": int(((y_pred == 1) & (y_true == 1)).sum()),
        "frauds_missed": int(((y_pred == 0) & (y_true == 1)).sum()),
        "false_alarms": int(((y_pred == 1) & (y_true == 0)).sum()),
    }


def save_plots(name, y_true, scores, threshold):
    """Precision-recall curve + confusion matrix for one model. Returns file paths."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    paths = []

    precision, recall, _ = precision_recall_curve(y_true, scores)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(recall, precision, lw=2)
    ax.set(xlabel="Recall (share of frauds caught)", ylabel="Precision (share of alerts that are fraud)",
           title=f"Precision-Recall curve - {name}")
    ax.grid(alpha=0.3)
    p = FIGURES_DIR / f"pr_curve_{name}.png"
    fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig); paths.append(p)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, (scores >= threshold).astype(int),
        display_labels=["Legit", "Fraud"], cmap="Blues", ax=ax, colorbar=False,
    )
    ax.set_title(f"Confusion matrix (test) - {name}")
    p = FIGURES_DIR / f"confusion_matrix_{name}.png"
    fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig); paths.append(p)
    return paths


def save_shap_plot(model, X_sample):
    """Which features push the model towards 'fraud'? SHAP answers that globally."""
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(X_sample)
    shap.summary_plot(values, X_sample, show=False, max_display=15)
    p = FIGURES_DIR / "shap_summary.png"
    plt.title("What drives the fraud score (SHAP)")
    plt.tight_layout(); plt.savefig(p, dpi=130); plt.close()
    return p


def main():
    df = load()
    X_train, X_val, X_test, y_train, y_val, y_test = split(df)
    print(f"train={len(X_train):,}  val={len(X_val):,}  test={len(X_test):,}  "
          f"frauds in test={int(y_test.sum())}")

    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("fraud-detection")

    results = {}
    for name, model in build_models(y_train).items():
        with mlflow.start_run(run_name=name):
            model.fit(X_train, y_train)

            threshold = best_threshold(y_val, model.predict_proba(X_val)[:, 1])
            test_scores = model.predict_proba(X_test)[:, 1]
            metrics = evaluate(y_test, test_scores, threshold)

            params = model.get_params() if name == "xgboost" else {"C": 1.0, "class_weight": "balanced"}
            mlflow.log_params({k: v for k, v in params.items() if v is not None and not callable(v)})
            mlflow.log_param("threshold", threshold)
            mlflow.log_metrics(metrics)
            for p in save_plots(name, y_test, test_scores, threshold):
                mlflow.log_artifact(str(p))

            results[name] = {"model": model, "threshold": threshold, "metrics": metrics}
            print(f"\n{name}  (threshold={threshold:.3f})")
            for k, v in metrics.items():
                print(f"  {k:>14}: {v:.4f}" if isinstance(v, float) else f"  {k:>14}: {v}")

    # Pick the winner by PR-AUC - the most honest single number for imbalanced data.
    best_name = max(results, key=lambda n: results[n]["metrics"]["pr_auc"])
    best = results[best_name]
    print(f"\nBest model: {best_name}")

    if best_name == "xgboost":
        sample = X_test.sample(2000, random_state=RANDOM_STATE)
        shap_path = save_shap_plot(best["model"], sample)
        with mlflow.start_run(run_name=f"{best_name}-explainability"):
            mlflow.log_artifact(str(shap_path))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": best["model"], "threshold": best["threshold"],
         "features": FEATURES, "model_name": best_name},
        MODEL_PATH,
    )
    METRICS_PATH.write_text(json.dumps(
        {n: {"threshold": r["threshold"], **r["metrics"]} for n, r in results.items()}, indent=2
    ))
    test = X_test.assign(**{TARGET: y_test})
    samples = pd.concat([
        test[test[TARGET] == 1].sample(25, random_state=RANDOM_STATE),
        test[test[TARGET] == 0].sample(25, random_state=RANDOM_STATE),
    ])
    samples.reset_index(drop=True).to_parquet(SAMPLES_PATH, index=False)
    print(f"Saved model to {MODEL_PATH} and metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
