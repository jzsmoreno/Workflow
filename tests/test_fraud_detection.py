"""Tests for the credit card fraud detection module."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("minisom", reason="workflow.fraud_detection requires minisom")
pytest.importorskip("likelihood", reason="workflow.fraud_detection requires likelihood")

from workflow.fraud_detection.Soms_FraudDetection import getData, getMetrics


def test_get_data():
    """The dataset, features and labels are loaded from the CSV file."""
    dataset, features, isFraud = getData()
    assert isinstance(dataset, pd.DataFrame)
    assert features.shape == (dataset.shape[0], dataset.shape[1] - 1)
    assert isFraud.shape == (dataset.shape[0],)
    assert set(np.unique(isFraud)) <= {0, 1}


def test_get_metrics_perfect_predictions():
    """Perfect predictions yield 100% on all metrics."""
    dataset = pd.DataFrame({"CustomerID": [1, 2, 3, 4], "Class": [0, 1, 0, 1]})
    fraud_id = np.array([2, 4])
    accuracy, precision, recall, f1 = getMetrics(dataset, fraud_id)
    assert accuracy == 100.0
    assert precision == 100.0
    assert recall == 100.0
    assert f1 == 100.0


def test_get_metrics_with_false_positives():
    """A false positive lowers precision but keeps recall and accuracy."""
    dataset = pd.DataFrame({"CustomerID": [1, 2, 3, 4], "Class": [0, 1, 0, 1]})
    fraud_id = np.array([2, 4, 3])  # customer 3 is a false positive
    accuracy, precision, recall, f1 = getMetrics(dataset, fraud_id)
    assert accuracy == 75.0
    assert precision == pytest.approx(2 / 3 * 100)
    assert recall == 100.0


def test_get_metrics_no_frauds_predicted():
    """Predicting no frauds gives zero precision and recall but some accuracy."""
    dataset = pd.DataFrame({"CustomerID": [1, 2, 3, 4], "Class": [0, 1, 0, 1]})
    fraud_id = np.array([], dtype=int)
    accuracy, precision, recall, f1 = getMetrics(dataset, fraud_id)
    assert accuracy == 50.0
    assert precision == 0
    assert recall == 0
    assert f1 == 0
