"""Load CWRU vibration data and export project results.

Course: AAI/CPE/EE 551 - Bearing Fault Detection and Diagnosis
Author: Amir Khan

This module is the only place that touches files on disk. It reads the CWRU manifests and MATLAB recordings, selects the drive-end accelerometer channel, recovers the shaft speed, resamples recordings to a common rate, and writes measurement tables and evaluation results to CSV and JSON.
"""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.io.matlab import MatReadError
from scipy.signal import resample_poly

from errors import DataLoadError, InvalidSettingError


# Folder name -> sampling rate in Hz, taken from the CWRU Bearing Data Center. The normal baselines were recorded at 48 kHz (their sample counts and file sizes match the 48k drive-end files), so they must be resampled to 12 kHz.
SAMPLING_RATES = {
    "cwru_12k_drive_end": 12000,
    "cwru_12k_fan_end": 12000,
    "cwru_48k_drive_end": 48000,
    "cwru_normal_baseline": 48000,
}

# Nominal shaft speed (rpm) per motor load (hp), used when a file has no RPM.
NOMINAL_RPM = {0: 1797, 1: 1772, 2: 1750, 3: 1730}

# Core study settings: immutable tuples so they cannot be changed by accident.
CORE_DIAMETERS = ("0.007", "0.014", "0.021")
CORE_OUTER_RACE_POSITION = "6"
TARGET_SAMPLING_RATE = 12000
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"


def read_manifest(manifest_path):
    """Read a CWRU manifest and return rows keyed by MATLAB filename."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")

    with path.open(encoding="utf-8-sig", newline="") as file:
        records = {}
        for row in csv.DictReader(file):
            if "filename" not in row:
                raise DataLoadError(f"Manifest has no 'filename' column: {path}")
            records[row["filename"]] = row
    return records


def _read_mat(mat_path):
    """Return the variables of a MATLAB file, raising project errors."""
    path = Path(mat_path)
    if not path.is_file():
        raise FileNotFoundError(f"Recording not found: {path}")
    try:
        return loadmat(path)
    # MatReadError is not a ValueError, so it must be listed explicitly.
    except (MatReadError, OSError, ValueError, NotImplementedError) as error:
        raise DataLoadError(f"Cannot read MATLAB recording: {path}") from error


def _select_channel(contents, path, suffix):
    """Pick the variable ending in ``suffix`` that belongs to this file.

    Some CWRU files hold more than one test; for example ``99.mat`` stores both ``X098_DE_time`` and ``X099_DE_time``. The variable whose number matches the filename is the correct one.
    """
    candidates = [name for name in contents if name.endswith(suffix)]
    if not candidates:
        return None

    # CWRU variables are named X<three-digit file number><suffix>.
    if path.stem.isdigit():
        expected = f"X{int(path.stem):03d}{suffix}"
        if expected in candidates:
            return expected

    if len(candidates) == 1:
        return candidates[0]
    return None


def read_recording(mat_path):
    """Return ``(signal, rpm)`` for the drive-end channel of a recording.

    ``rpm`` is ``None`` when the file stores no shaft speed. Raise FileNotFoundError for a missing file or DataLoadError (a ValueError) for an unreadable file or an invalid or ambiguous drive-end channel.
    """
    path = Path(mat_path)
    contents = _read_mat(path)

    channel = _select_channel(contents, path, "_DE_time")
    if channel is None:
        raise DataLoadError(f"Expected one drive-end channel in {path.name}")

    signal = np.asarray(contents[channel]).squeeze()
    if signal.ndim != 1 or signal.size == 0 or not np.isrealobj(signal):
        raise DataLoadError(f"Expected a real vibration vector in {path.name}")
    if not np.issubdtype(signal.dtype, np.number) or not np.isfinite(signal).all():
        raise DataLoadError(f"Invalid vibration samples in {path.name}")

    rpm_name = _select_channel(contents, path, "RPM")
    rpm = float(np.asarray(contents[rpm_name]).squeeze()) if rpm_name else None
    return signal.astype(float), rpm


def load_drive_end(mat_path):
    """Return the drive-end acceleration as a one-dimensional NumPy array."""
    signal, _ = read_recording(mat_path)
    return signal


def resample_signal(signal, original_rate, target_rate):
    """Resample a signal with polyphase anti-alias filtering.

    ``resample_poly`` applies a low-pass FIR filter before decimation, so content above the new Nyquist frequency does not alias into the band.
    """
    if original_rate <= 0 or target_rate <= 0:
        raise InvalidSettingError("Sampling rates must be positive")
    if original_rate == target_rate:
        return np.asarray(signal, dtype=float)

    divisor = np.gcd(int(original_rate), int(target_rate))
    up = int(target_rate) // divisor
    down = int(original_rate) // divisor
    return resample_poly(signal, up, down)


def select_core_rows(data_dir=DEFAULT_DATA_DIR):
    """Return manifest rows for the core study as ``(folder, row)`` pairs.

    The core study uses the four normal baselines plus 12k drive-end inner race, ball, and 6:00 outer-race faults at 0.007, 0.014, and 0.021 in.
    """
    data_dir = Path(data_dir)
    normal = read_manifest(data_dir / "cwru_normal_baseline" / "manifest.csv")
    faults = read_manifest(data_dir / "cwru_12k_drive_end" / "manifest.csv")

    selected = [("cwru_normal_baseline", row) for row in normal.values()]
    selected += [
        ("cwru_12k_drive_end", row)
        for row in faults.values()
        if row["fault_diameter_inches"] in CORE_DIAMETERS
        and (row["fault_type"] != "outer_race"
             or row["outer_race_position_clock"] == CORE_OUTER_RACE_POSITION)
    ]
    return selected


def load_core_recording(folder, row, data_dir=DEFAULT_DATA_DIR,
                        target_rate=TARGET_SAMPLING_RATE):
    """Load one manifest row and return a dictionary ready for a record.

    The signal is resampled to ``target_rate``. When the file has no RPM variable, the nominal speed for the motor load is used instead.
    """
    if folder not in SAMPLING_RATES:
        raise DataLoadError(f"Unknown data folder: {folder}")

    path = Path(data_dir) / folder / row["filename"]
    signal, rpm = read_recording(path)
    signal = resample_signal(signal, SAMPLING_RATES[folder], target_rate)

    motor_load = int(row["motor_load_hp"])
    if rpm is None:
        rpm = float(NOMINAL_RPM[motor_load])

    diameter = row["fault_diameter_inches"] or None
    return {
        "record_id": row["dataset_label"],
        "signal": signal,
        "sampling_rate": target_rate,
        "fault_type": row["fault_type"],
        "fault_diameter": diameter,
        "motor_load": motor_load,
        "shaft_rpm": rpm,
        "source_file": f"{folder}/{row['filename']}",
    }


def export_rows_csv(rows, output_path):
    """Write a list of dictionaries to CSV and return the output path."""
    if not rows:
        raise DataLoadError("No rows to export")

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Collect every column in first-seen order so no value is dropped.
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _to_builtin(value):
    """Convert NumPy values and tuples into JSON-serializable built-ins."""
    if isinstance(value, dict):
        return {str(key): _to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_builtin(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def save_json(data, output_path):
    """Save a dictionary (NumPy values allowed) as indented JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(_to_builtin(data), file, indent=2)
    return path


def load_json(input_path):
    """Load a JSON file written by :func:`save_json`."""
    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f"JSON file not found: {path}")
    try:
        with path.open(encoding="utf-8") as file:
            return json.load(file)
    except json.JSONDecodeError as error:
        raise DataLoadError(f"Invalid JSON in {path}") from error


if __name__ == "__main__":
    # Data audit utility: list every core recording with its channel facts.
    for folder_name, manifest_row in select_core_rows():
        details = load_core_recording(folder_name, manifest_row)
        print(f"{details['record_id']:<12} {details['source_file']:<34} "
              f"{details['signal'].size:>7} samples  "
              f"{details['shaft_rpm']:.0f} rpm")
