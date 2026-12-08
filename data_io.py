"""Load CWRU vibration data for the AAI 551 bearing project.

Author: Amir Khan
"""

import csv
from pathlib import Path

import numpy as np
from scipy.io import loadmat


def read_manifest(manifest_path):
    """Read a CWRU manifest and return rows keyed by MATLAB filename."""
    with Path(manifest_path).open(encoding="utf-8-sig", newline="") as file:
        records = {}
        for row in csv.DictReader(file):
            records[row["filename"]] = row
    return records


def load_drive_end(mat_path):
    """Return the drive-end acceleration as a one-dimensional NumPy array.

    Raise FileNotFoundError for a missing file or ValueError for an unreadable
    file or an invalid or ambiguous drive-end channel.
    """
    path = Path(mat_path)
    if not path.is_file():
        raise FileNotFoundError(f"Recording not found: {path}")

    try:
        contents = loadmat(path)
    except (OSError, ValueError, NotImplementedError) as error:
        raise ValueError(f"Cannot read MATLAB recording: {path}") from error

    # CWRU variable names use different test IDs, but share this channel suffix.
    channels = []
    for name in contents:
        if name.endswith("_DE_time"):
            channels.append(name)

    if len(channels) != 1:
        raise ValueError(f"Expected one drive-end channel in {path.name}")

    signal = np.asarray(contents[channels[0]]).squeeze()
    if signal.ndim != 1 or signal.size == 0 or not np.isrealobj(signal):
        raise ValueError(f"Expected a real vibration vector in {path.name}")
    if not np.issubdtype(signal.dtype, np.number) or not np.isfinite(signal).all():
        raise ValueError(f"Invalid vibration samples in {path.name}")
    return signal
