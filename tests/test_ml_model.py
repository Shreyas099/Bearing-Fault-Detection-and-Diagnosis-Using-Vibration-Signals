"""Tests for the three-stage machine-learning classifier.

Author: Shreyas Rajeev
"""

import numpy as np
import pandas as pd
import pytest

from errors import InvalidSettingError, MissingClassError, NotFittedError
from ml_model import (FaultClassifier, build_estimator, build_feature_table,
                      score_predictions, timed, train_and_evaluate)
from records import BearingDataset, VibrationRecord

RATE = 12000


def synthetic_record(record_id, fault_type, diameter, load, seed):
    """Make a 1.5 s record whose envelope frequency encodes the fault."""
    rng = np.random.default_rng(seed)
    time = np.arange(int(1.5 * RATE)) / RATE
    signal = 0.05 * rng.normal(size=time.size)
    rate_hz = {"inner_race": 162.0, "outer_race": 107.0, "ball": 70.0}.get(fault_type)
    if rate_hz:
        size = {"0.007": 0.3, "0.014": 0.6, "0.021": 0.9}[diameter]
        envelope = (np.sin(2 * np.pi * rate_hz * time) > 0.9).astype(float)
        signal += size * envelope * np.sin(2 * np.pi * 3000 * time)
    return VibrationRecord(record_id, signal, RATE, fault_type, diameter,
                           motor_load=load, shaft_rpm=1797)


@pytest.fixture(scope="module")
def synthetic_dataset():
    """Every class at two loads, as in the real study but tiny."""
    records, seed = [], 0
    for load in (0, 1):
        records.append(synthetic_record(f"Normal_{load}", "normal", None, load, seed))
        for fault in ("inner_race", "outer_race", "ball"):
            for diameter in ("0.007", "0.014", "0.021"):
                seed += 1
                records.append(synthetic_record(
                    f"{fault}_{diameter}_{load}", fault, diameter, load, seed))
    return BearingDataset(records, name="synthetic")


@pytest.fixture(scope="module")
def synthetic_table(synthetic_dataset):
    """Feature table of the synthetic dataset."""
    return build_feature_table(synthetic_dataset)


def test_feature_table_has_one_row_per_window(synthetic_dataset, synthetic_table):
    """Window counts in the table match the records' window counts."""
    expected = sum(record.count_windows(4096, 2048) for record in synthetic_dataset)
    assert len(synthetic_table) == expected
    assert synthetic_table["record_id"].nunique() == len(synthetic_dataset)


def test_predict_before_fit_raises(synthetic_dataset, synthetic_table):
    """Predictions require a fitted model."""
    classifier = FaultClassifier(synthetic_dataset)
    assert not classifier.is_fitted
    with pytest.raises(NotFittedError):
        classifier.predict(synthetic_table)


def test_missing_training_class_raises(synthetic_dataset, synthetic_table):
    """A detector cannot be trained without healthy windows."""
    faulty_only = synthetic_dataset.filter(status="faulty")
    with pytest.raises(MissingClassError, match="healthy and faulty"):
        FaultClassifier(faulty_only).fit(synthetic_table)


def test_unknown_model_name_raises(synthetic_dataset):
    """Only supported scikit-learn ensembles can be chosen."""
    with pytest.raises(InvalidSettingError, match="Unsupported model"):
        build_estimator("LinearRegression")
    with pytest.raises(InvalidSettingError):
        FaultClassifier(synthetic_dataset, model_name="Nope")


def test_healthy_predictions_get_not_applicable(synthetic_dataset, synthetic_table):
    """Type and diameter are n/a whenever the detector says healthy."""
    classifier = FaultClassifier(synthetic_dataset).fit(synthetic_table)
    predictions = classifier.predict(synthetic_table)
    healthy = predictions[predictions["pred_status"] == "healthy"]
    assert not healthy.empty
    assert set(healthy["pred_type"]) == {"n/a"}
    assert set(healthy["pred_diameter"]) == {"n/a"}
    assert "fitted" in str(classifier)


def test_train_and_evaluate_holds_out_whole_records(synthetic_dataset, synthetic_table):
    """Held-out-load evaluation tests only unseen recordings and scores well."""
    classifier, results, predictions = train_and_evaluate(
        synthetic_dataset, synthetic_table, test_loads=(1,))
    assert set(predictions["motor_load"]) == {1}
    assert classifier.dataset.record_ids.isdisjoint(set(predictions["record_id"]))
    assert results["detection_recall"] == pytest.approx(1.0)
    assert results["type_accuracy"] > 0.9


def test_record_level_diagnosis(synthetic_dataset, synthetic_table):
    """predict_record returns one majority-vote diagnosis per recording."""
    classifier = FaultClassifier(synthetic_dataset).fit(synthetic_table)
    diagnosis = classifier.predict_record(synthetic_dataset["outer_race_0.021_1"])
    assert diagnosis["pred_status"] == "faulty"
    assert diagnosis["pred_type"] == "outer_race"
    healthy = classifier.predict_record(synthetic_dataset["Normal_0"])
    assert (healthy["pred_status"], healthy["pred_type"]) == ("healthy", "n/a")


def test_score_predictions_end_to_end():
    """End-to-end accuracy needs status, type, and diameter all correct."""
    predictions = pd.DataFrame({
        "record_id": ["a", "b", "c"],
        "status": ["healthy", "faulty", "faulty"],
        "fault_type": ["normal", "ball", "ball"],
        "fault_diameter": ["n/a", "0.007", "0.007"],
        "pred_status": ["healthy", "faulty", "faulty"],
        "pred_type": ["n/a", "ball", "ball"],
        "pred_diameter": ["n/a", "0.007", "0.014"],
    })
    results = score_predictions(predictions)
    assert results["end_to_end_accuracy"] == pytest.approx(2 / 3)
    assert results["false_alarm_rate"] == 0.0
    assert results["record_accuracy"] == pytest.approx(2 / 3)


def test_timed_decorator_records_duration():
    """The decorator keeps the wrapped name and stores the duration."""
    @timed
    def add(a, b):
        """Add two numbers."""
        return a + b

    assert add(2, 3) == 5
    assert add.__name__ == "add" and add.last_seconds >= 0
