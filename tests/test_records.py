"""Tests for VibrationRecord and BearingDataset.

Author: Shreyas Rajeev
"""

import numpy as np
import pytest

from errors import InvalidSettingError, InvalidSignalError
from records import NOT_APPLICABLE, VibrationRecord


def make_record(record_id="IR007_0", fault_type="inner_race", diameter="0.007",load=0, samples=1000):
    """Build a small synthetic record for tests."""
    signal = np.sin(np.linspace(0, 20 * np.pi, samples))
    return VibrationRecord(record_id, signal, 12000, fault_type,
                           fault_diameter=diameter, motor_load=load,
                           shaft_rpm=1797)


def test_record_basic_properties():
    """Length, duration, labels, and shaft frequency follow the inputs."""
    record = make_record(samples=12000)
    assert len(record) == 12000
    assert record.duration == pytest.approx(1.0)
    assert record.is_faulty and record.status == "faulty"
    assert record.shaft_frequency == pytest.approx(29.95)
    assert "IR007_0" in str(record) and "0.007 in" in str(record)


def test_healthy_record_has_not_applicable_diameter():
    """A normal record reports n/a for its fault size."""
    record = make_record("Normal_0", "normal", None)
    assert record.status == "healthy"
    assert record.diameter_label == NOT_APPLICABLE
    assert record.metadata()["fault_diameter"] == NOT_APPLICABLE


@pytest.mark.parametrize("signal, message", [
    (np.array([]), "non-empty"),
    (np.ones((10, 2)), "1-D"),
    (np.array([1.0, np.nan, 2.0]), "invalid samples"),
])
def test_invalid_signals_are_rejected(signal, message):
    """Empty, 2-D, and non-finite signals raise InvalidSignalError."""
    with pytest.raises(InvalidSignalError, match=message):
        VibrationRecord("bad", signal, 12000, "normal")


def test_invalid_labels_are_rejected():
    """Unknown fault types and inconsistent diameters are refused."""
    with pytest.raises(InvalidSignalError, match="unknown fault type"):
        VibrationRecord("x", np.ones(10), 12000, "cracked")
    with pytest.raises(InvalidSignalError, match="need a diameter"):
        VibrationRecord("x", np.ones(10), 12000, "ball")
    with pytest.raises(InvalidSignalError, match="no diameter"):
        VibrationRecord("x", np.ones(10), 12000, "normal", fault_diameter="0.007")


def test_window_generator_counts_and_overlap():
    """iter_windows yields the expected number of correctly placed windows."""
    record = make_record(samples=1000)
    windows = list(record.iter_windows(256, 128))
    assert len(windows) == record.count_windows(256, 128) == 6
    assert all(window.size == 256 for window in windows)
    np.testing.assert_array_equal(windows[1], record.signal[128:384])


def test_invalid_window_settings():
    """Windows longer than the signal or non-positive steps are refused."""
    record = make_record(samples=100)
    with pytest.raises(InvalidSettingError, match="longer than"):
        next(record.iter_windows(200))
    with pytest.raises(InvalidSettingError, match="positive"):
        record.count_windows(50, 0)


def test_record_equality():
    """Records compare equal on labels and samples, not identity."""
    assert make_record() == make_record()
    assert make_record() != make_record(samples=999)
    assert make_record() != "IR007_0"

