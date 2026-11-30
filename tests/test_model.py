"""Quality gate: the saved model must still perform on transactions it never saw."""
import pandas as pd
import pytest

from fraud.config import SAMPLES_PATH, TARGET
from fraud.predict import get_predictor


@pytest.fixture(scope="module")
def samples():
    return pd.read_parquet(SAMPLES_PATH)


def test_predictions_have_expected_shape(samples):
    results = get_predictor().predict(samples.drop(columns=TARGET))
    assert len(results) == len(samples)
    for r in results:
        assert 0.0 <= r["fraud_probability"] <= 1.0
        assert len(r["top_reasons"]) == 3


def test_model_catches_most_frauds(samples):
    results = get_predictor().predict(samples.drop(columns=TARGET))
    preds = pd.Series([r["is_fraud"] for r in results])
    truth = samples[TARGET].astype(bool)
    recall = (preds & truth).sum() / truth.sum()
    false_alarm_rate = (preds & ~truth).sum() / (~truth).sum()
    assert recall >= 0.7, f"recall dropped to {recall:.2f}"
    assert false_alarm_rate <= 0.1


def test_missing_feature_is_rejected(samples):
    bad = samples.drop(columns=[TARGET, "V14"]).iloc[0].to_dict()
    with pytest.raises(ValueError, match="V14"):
        get_predictor().predict(bad)
