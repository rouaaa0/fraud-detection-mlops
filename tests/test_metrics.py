"""Unit tests for the training helpers - fast, no real data needed."""
import numpy as np

from fraud.train import best_threshold, evaluate


def test_best_threshold_separates_perfect_scores():
    y = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    t = best_threshold(y, scores)
    assert 0.3 < t <= 0.8


def test_evaluate_counts_errors_correctly():
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.9, 0.1, 0.8, 0.2])  # one false alarm, one missed fraud
    m = evaluate(y, scores, threshold=0.5)
    assert m["frauds_caught"] == 1
    assert m["frauds_missed"] == 1
    assert m["false_alarms"] == 1
    assert m["precision"] == 0.5 and m["recall"] == 0.5
