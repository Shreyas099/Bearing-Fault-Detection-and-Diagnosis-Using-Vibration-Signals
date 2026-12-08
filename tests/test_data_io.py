"""Test that the CWRU loader reads real project data and rejects invalid inputs.

Author: Amir Khan
"""

from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

from data_io import load_drive_end, read_manifest


DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.mark.parametrize(
    "folder,filename,fault_type,sample_count",
    [
        ("cwru_normal_baseline", "97.mat", "normal", 243938),
        ("cwru_12k_drive_end", "105.mat", "inner_race", 121265),
    ],
)
def test_load_project_recording(folder, filename, fault_type, sample_count):
    """Read two real 0 HP recordings and verify their metadata and signal."""
    directory = DATA / folder
    record = read_manifest(directory / "manifest.csv")[filename]
    signal = load_drive_end(directory / filename)

    assert record["fault_type"] == fault_type
    assert record["motor_load_hp"] == "0"
    assert signal.shape == (sample_count,)
    assert np.isfinite(signal).all()


def test_missing_recording(tmp_path):
    """Report a missing path clearly."""
    with pytest.raises(FileNotFoundError, match="Recording not found"):
        load_drive_end(tmp_path / "missing.mat")


def test_missing_drive_end_channel(tmp_path):
    """Reject a MATLAB file that contains only fan-end acceleration."""
    path = tmp_path / "fan_only.mat"
    savemat(path, {"X001_FE_time": [1.0, 2.0]})
    with pytest.raises(ValueError, match="Expected one drive-end channel"):
        load_drive_end(path)
