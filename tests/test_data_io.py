"""Test that the CWRU loader reads real project data and rejects invalid inputs.

Author: Amir Khan
"""

from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

from data_io import (export_rows_csv, load_core_recording, load_drive_end,
                     load_json, read_manifest, read_recording, resample_signal,
                     save_json, select_core_rows)
from errors import DataLoadError, InvalidSettingError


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


def test_corrupt_file_raises_data_load_error(tmp_path):
    """A file that is not MATLAB data raises DataLoadError."""
    path = tmp_path / "broken.mat"
    path.write_text("not a matlab file")
    with pytest.raises(DataLoadError, match="Cannot read"):
        load_drive_end(path)


def test_file_with_two_recordings_uses_matching_channel():
    """99.mat stores X098 and X099 channels; the X099 one must be chosen."""
    signal, rpm = read_recording(DATA / "cwru_normal_baseline" / "99.mat")
    assert signal.shape == (485063,)
    assert rpm is None  # 99.mat has no RPM variable


def test_ambiguous_channels_are_rejected(tmp_path):
    """Two drive-end channels with no filename match are ambiguous."""
    path = tmp_path / "500.mat"
    savemat(path, {"X001_DE_time": [1.0, 2.0], "X002_DE_time": [3.0, 4.0]})
    with pytest.raises(DataLoadError, match="Expected one drive-end channel"):
        load_drive_end(path)


def test_resampling_keeps_duration_and_tone():
    """48 kHz -> 12 kHz keeps the duration and a 100 Hz tone's amplitude."""
    time = np.arange(48000) / 48000
    resampled = resample_signal(np.sin(2 * np.pi * 100 * time), 48000, 12000)
    assert resampled.size == 12000
    assert np.max(np.abs(resampled[500:-500])) == pytest.approx(1.0, abs=0.02)
    with pytest.raises(InvalidSettingError):
        resample_signal(time, 0, 12000)


def test_core_selection_has_36_faults_and_4_normals():
    """The core study holds 4 normal and 36 faulty 12k drive-end records."""
    rows = select_core_rows(DATA)
    fault_types = [row["fault_type"] for _, row in rows]
    assert len(rows) == 40
    assert fault_types.count("normal") == 4
    outer = [row for _, row in rows if row["fault_type"] == "outer_race"]
    assert {row["outer_race_position_clock"] for row in outer} == {"6"}


def test_normal_baseline_is_resampled_and_gets_nominal_rpm():
    """Normal_1 (48 kHz, no RPM) becomes 12 kHz with the 1 hp nominal speed."""
    rows = dict((row["filename"], (folder, row)) for folder, row in select_core_rows(DATA))
    folder, row = rows["98.mat"]
    details = load_core_recording(folder, row, DATA)
    assert details["sampling_rate"] == 12000
    assert details["signal"].size == pytest.approx(483903 / 4, abs=1)
    assert details["shaft_rpm"] == 1772.0
    assert details["fault_diameter"] is None


def test_csv_and_json_round_trip(tmp_path):
    """Exports create files that can be read back."""
    csv_path = export_rows_csv([{"a": 1, "b": 2}, {"a": 3, "c": 4}],
                               tmp_path / "out" / "rows.csv")
    assert csv_path.read_text().splitlines()[0] == "a,b,c"
    json_path = save_json({"score": np.float64(0.5), "loads": (3,)},
                          tmp_path / "out" / "result.json")
    assert load_json(json_path) == {"score": 0.5, "loads": [3]}
    with pytest.raises(DataLoadError):
        export_rows_csv([], tmp_path / "empty.csv")
