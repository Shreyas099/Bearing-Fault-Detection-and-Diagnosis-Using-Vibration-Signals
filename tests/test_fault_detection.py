"""Tests for the rule-based detector and streaming monitor.

Author: Amir Khan
"""

import pytest

from errors import InvalidSettingError, MissingClassError
from fault_detection import (StreamingMonitor, compute_reference_limits,
                             detect_fault, evaluate_rule_detector,
                             suggest_fault_type)


def healthy_row(rms=0.06):
    """Return a feature dictionary typical of a healthy window."""
    return {"rms": rms, "kurtosis": 3.0, "crest_factor": 3.8,
            "env_BPFI": 3.0, "env_BPFO": 3.0, "env_BSF": 2.7,
            "status": "healthy", "fault_type": "normal"}


def faulty_row(**changes):
    """Return a feature dictionary of a faulty window."""
    row = dict(healthy_row(), rms=0.5, status="faulty", fault_type="outer_race",
               env_BPFO=30.0)
    row.update(changes)
    return row


LIMITS = {"rms": 0.1, "kurtosis": 4.0, "crest_factor": 6.0,
          "env_BPFI": 8.0, "env_BPFO": 8.0, "env_BSF": 8.0}


def test_limits_use_margin_times_percentile():
    """With percentile 100 the limit is margin x healthy maximum."""
    rows = [healthy_row(0.05), healthy_row(0.08)]
    limits = compute_reference_limits(rows, metrics=("rms",), margin=1.25,
                                      percentile=100)
    assert limits["rms"] == pytest.approx(0.1)


def test_limit_settings_are_validated():
    """Bad margins, percentiles, or too few rows raise errors."""
    with pytest.raises(InvalidSettingError):
        compute_reference_limits([healthy_row()] * 3, margin=0.5)
    with pytest.raises(InvalidSettingError):
        compute_reference_limits([healthy_row()] * 3, percentile=0)
    with pytest.raises(MissingClassError):
        compute_reference_limits([healthy_row()])


def test_rule_boundary_value_on_limit_is_healthy():
    """A value exactly on a limit is healthy; just above it is faulty."""
    assert detect_fault(healthy_row(rms=0.1), LIMITS)["status"] == "healthy"
    result = detect_fault(healthy_row(rms=0.1001), LIMITS)
    assert result["status"] == "faulty" and result["flags"] == ["rms"]


def test_healthy_window_gets_not_applicable_type():
    """Healthy decisions have no fault type."""
    assert detect_fault(healthy_row(), LIMITS)["fault_type"] == "n/a"


def test_fault_type_from_strongest_defect_peak():
    """The dominant envelope ratio names the fault; weak peaks are unknown."""
    assert suggest_fault_type(faulty_row()) == "outer_race"
    assert suggest_fault_type(faulty_row(env_BPFO=3.0, env_BPFI=20.0)) == "inner_race"
    assert suggest_fault_type(faulty_row(env_BPFO=3.0)) == "unknown"


def test_missing_feature_raises():
    """Limits for features the window lacks raise InvalidSettingError."""
    with pytest.raises(InvalidSettingError, match="missing"):
        detect_fault({"rms": 0.05}, LIMITS)


def test_evaluate_rule_detector_scores():
    """Recall, false alarms, and type hints are counted correctly."""
    rows = [healthy_row(), healthy_row(0.2), faulty_row(), faulty_row(rms=0.05, env_BPFO=3.0)]
    scores = evaluate_rule_detector(rows, LIMITS)
    assert scores["detection_recall"] == 0.5
    assert scores["false_alarm_rate"] == 0.5
    assert scores["type_hint_accuracy"] == 1.0


def test_streaming_monitor_raises_alarm_after_persistent_faults():
    """The alarm needs alarm_count flags inside the rolling queue."""
    monitor = StreamingMonitor(LIMITS, history=4, alarm_count=3)
    states = [state for _, state in monitor.run(
        [healthy_row(), faulty_row(), faulty_row(), faulty_row()])]
    assert states == ["OK", "WARNING", "WARNING", "ALARM"]
    # Healthy windows push old flags out of the fixed-length deque.
    for _ in range(4):
        monitor.update(healthy_row())
    assert monitor.state == "OK" and len(monitor.recent) == 4
    with pytest.raises(InvalidSettingError):
        StreamingMonitor(LIMITS, history=2, alarm_count=3)
