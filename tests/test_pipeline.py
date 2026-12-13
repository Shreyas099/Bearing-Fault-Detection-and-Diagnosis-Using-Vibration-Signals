"""Integration tests on the real CWRU core dataset.

Author: Amir Khan

These tests run the complete pipeline on real recordings: loading, feature extraction, the rule-based detector, and the ML cascade.
"""

import pytest

from fault_detection import compute_reference_limits, evaluate_rule_detector
from ml_model import build_feature_table, train_and_evaluate
from records import BearingDataset


@pytest.fixture(scope="module")
def core():
    """The 40-recording core dataset, resampled to 12 kHz."""
    return BearingDataset.from_cwru()


@pytest.fixture(scope="module")
def table(core):
    """Window features of the core dataset."""
    return build_feature_table(core)


def test_core_dataset_composition(core):
    """4 normal and 12 recordings of each fault type at four loads."""
    assert len(core) == 40
    assert core.class_counts() == {"normal": 4, "inner_race": 12,
                                   "outer_race": 12, "ball": 12}
    assert core.motor_loads == {0, 1, 2, 3}
    assert {record.sampling_rate for record in core} == {12000}


def test_rule_detector_on_held_out_load(core, table):
    """Limits from loads 0-2 detect load-3 faults with no false alarms."""
    development, _ = core.split_by_load([3])
    dev_rows = table[table["record_id"].isin(development.record_ids)]
    test_rows = table[table["motor_load"] == 3].to_dict("records")
    limits = compute_reference_limits(
        dev_rows[dev_rows["status"] == "healthy"].to_dict("records"))
    scores = evaluate_rule_detector(test_rows, limits)
    assert scores["detection_recall"] > 0.9
    assert scores["false_alarm_rate"] < 0.05


def test_ml_cascade_on_held_out_load(core, table):
    """The ML cascade generalises to an unseen motor load."""
    _, results, _ = train_and_evaluate(core, table, test_loads=(3,))
    assert results["detection_recall"] > 0.95
    assert results["false_alarm_rate"] < 0.05
    assert results["type_accuracy"] > 0.9
    assert results["diameter_accuracy"] > 0.85
