"""Vibration record and dataset classes for bearing fault diagnosis.

Course: AAI/CPE/EE 551 - Bearing Fault Detection and Diagnosis
Author: Shreyas Rajeev

``VibrationRecord`` holds one validated accelerometer recording with its labels and splits it into analysis windows.
"""

import numpy as np

from errors import InvalidSettingError, InvalidSignalError


# Allowed labels are immutable tuples shared by the whole project.
FAULT_TYPES = ("normal", "inner_race", "outer_race", "ball")
NOT_APPLICABLE = "n/a"


class VibrationRecord:
    """One labelled drive-end vibration recording.

    Attributes:
        record_id (str): Unique CWRU label such as ``"IR007_0"``.
        signal (numpy.ndarray): Acceleration samples in g.
        sampling_rate (int): Samples per second (Hz).
        fault_type (str): One of ``FAULT_TYPES``.
        fault_diameter (str | None): Fault size in inches, ``None`` if normal.
        motor_load (int): Motor load in horsepower (0-3).
        shaft_rpm (float): Shaft speed in revolutions per minute.
        source_file (str | None): Relative path of the original file.
    """

    def __init__(self, record_id, signal, sampling_rate, fault_type,
                 fault_diameter=None, motor_load=0, shaft_rpm=1797.0,
                 source_file=None):
        """Validate the inputs and store them as record attributes."""
        if not isinstance(record_id, str) or not record_id.strip():
            raise InvalidSignalError("record_id must be a non-empty string")

        signal = np.asarray(signal)
        if signal.ndim != 1 or signal.size == 0:
            raise InvalidSignalError(
                f"{record_id}: signal must be a non-empty 1-D array")
        if not np.issubdtype(signal.dtype, np.number) or not np.isfinite(signal).all():
            raise InvalidSignalError(f"{record_id}: signal has invalid samples")

        if sampling_rate <= 0:
            raise InvalidSignalError(f"{record_id}: sampling_rate must be positive")
        if fault_type not in FAULT_TYPES:
            raise InvalidSignalError(
                f"{record_id}: unknown fault type '{fault_type}'")

        # A healthy bearing has no fault size; a faulty one must have one.
        if fault_type == "normal" and fault_diameter is not None:
            raise InvalidSignalError(f"{record_id}: normal records have no diameter")
        if fault_type != "normal" and fault_diameter is None:
            raise InvalidSignalError(f"{record_id}: faulty records need a diameter")
        if shaft_rpm <= 0:
            raise InvalidSignalError(f"{record_id}: shaft_rpm must be positive")

        self.record_id = record_id
        self.signal = signal.astype(float)
        self.sampling_rate = int(sampling_rate)
        self.fault_type = fault_type
        self.fault_diameter = fault_diameter
        self.motor_load = int(motor_load)
        self.shaft_rpm = float(shaft_rpm)
        self.source_file = source_file

    @property
    def duration(self):
        """Recording length in seconds."""
        return self.signal.size / self.sampling_rate

    @property
    def is_faulty(self):
        """True when the bearing has any seeded fault."""
        return self.fault_type != "normal"

    @property
    def status(self):
        """Health label used by the detector: ``"healthy"`` or ``"faulty"``."""
        return "faulty" if self.is_faulty else "healthy"

    @property
    def diameter_label(self):
        """Fault diameter as text, or ``"n/a"`` for a healthy bearing."""
        return self.fault_diameter if self.is_faulty else NOT_APPLICABLE

    @property
    def shaft_frequency(self):
        """Shaft rotation frequency in Hz."""
        return self.shaft_rpm / 60.0

    def metadata(self):
        """Return the record labels and settings as a dictionary."""
        return {
            "record_id": self.record_id,
            "fault_type": self.fault_type,
            "fault_diameter": self.diameter_label,
            "status": self.status,
            "motor_load": self.motor_load,
            "shaft_rpm": self.shaft_rpm,
            "sampling_rate": self.sampling_rate,
            "duration_s": round(self.duration, 3),
            "source_file": self.source_file,
        }

    def count_windows(self, window_size, step=None):
        """Return how many complete windows :meth:`iter_windows` yields."""
        step = window_size if step is None else step
        self._check_window(window_size, step)
        return 1 + (self.signal.size - window_size) // step

    def iter_windows(self, window_size, step=None):
        """Yield successive signal windows without building a full list.

        Args:
            window_size (int): Samples per window.
            step (int | None): Hop between window starts; defaults to ``window_size`` (no overlap).

        Yields:
            numpy.ndarray: A view of ``window_size`` consecutive samples.
        """
        step = window_size if step is None else step
        self._check_window(window_size, step)
        start = 0
        # A generator keeps memory flat even for long recordings.
        while start + window_size <= self.signal.size:
            yield self.signal[start:start + window_size]
            start += step

    def _check_window(self, window_size, step):
        """Raise InvalidSettingError for impossible window settings."""
        if not isinstance(window_size, int) or not isinstance(step, int):
            raise InvalidSettingError("window_size and step must be integers")
        if window_size <= 0 or step <= 0:
            raise InvalidSettingError("window_size and step must be positive")
        if window_size > self.signal.size:
            raise InvalidSettingError(
                f"{self.record_id}: window of {window_size} samples is longer "
                f"than the {self.signal.size}-sample recording")

    def __len__(self):
        """Return the number of samples in the recording."""
        return int(self.signal.size)

    def __eq__(self, other):
        """Two records are equal when their labels and samples match."""
        if not isinstance(other, VibrationRecord):
            return NotImplemented
        return (self.record_id == other.record_id
                and self.sampling_rate == other.sampling_rate
                and self.fault_type == other.fault_type
                and np.array_equal(self.signal, other.signal))

    def __hash__(self):
        """Hash by identifier so equal records share a hash."""
        return hash(self.record_id)

    def __str__(self):
        """Return a one-line human-readable summary of the record."""
        size = "" if not self.is_faulty else f", {self.fault_diameter} in"
        return (f"VibrationRecord {self.record_id}: {self.fault_type}{size}, "
                f"{self.motor_load} hp, {self.shaft_rpm:.0f} rpm, "
                f"{self.duration:.2f} s at {self.sampling_rate} Hz")

    def __repr__(self):
        """Return an unambiguous representation for debugging."""
        return (f"VibrationRecord(record_id={self.record_id!r}, "
                f"fault_type={self.fault_type!r}, samples={len(self)})")


if __name__ == "__main__":
    # Small self-check with a synthetic 1 s, 50 Hz sine "recording".
    demo = VibrationRecord("demo", np.sin(2 * np.pi * 50 * np.arange(12000) / 12000),
                           12000, "normal")
    print(demo)
    print("windows of 4096 with 50 % overlap:", demo.count_windows(4096, 2048))
