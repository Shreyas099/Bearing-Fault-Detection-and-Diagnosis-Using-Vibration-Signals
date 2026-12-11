"""Vibration record and dataset classes for bearing fault diagnosis.

Course: AAI/CPE/EE 551 - Bearing Fault Detection and Diagnosis
Author: Shreyas Rajeev

``VibrationRecord`` holds one validated accelerometer recording with its labels and splits it into analysis windows. ``BearingDataset`` is built by composition: it owns a collection of ``VibrationRecord`` objects and offers filtering, summaries, and leakage-free splits by motor load.

Run ``python records.py`` to print a summary of the core CWRU dataset.
"""

from collections import Counter

import numpy as np

import data_io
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


class BearingDataset:
    """A collection of ``VibrationRecord`` objects (composition).

    Records are stored in a dictionary keyed by ``record_id``, so look-ups are fast and duplicate identifiers are rejected.
    """

    def __init__(self, records=None, name="CWRU bearing dataset"):
        """Create a dataset, optionally filled with an iterable of records."""
        self.name = name
        self._records = {}
        for record in records or []:
            self.add(record)

    @classmethod
    def from_cwru(cls, data_dir=data_io.DEFAULT_DATA_DIR,
                  target_rate=data_io.TARGET_SAMPLING_RATE):
        """Load the core CWRU study (4 normal + 36 faulty recordings)."""
        dataset = cls(name="CWRU core: 12k drive end + normal baseline")
        for folder, row in data_io.select_core_rows(data_dir):
            details = data_io.load_core_recording(folder, row, data_dir,
                                                  target_rate)
            dataset.add(VibrationRecord(**details))
        return dataset

    def add(self, record):
        """Add one record, rejecting wrong types and duplicate identifiers."""
        if not isinstance(record, VibrationRecord):
            raise TypeError("BearingDataset only stores VibrationRecord objects")
        if record.record_id in self._records:
            raise InvalidSignalError(f"Duplicate record_id: {record.record_id}")
        self._records[record.record_id] = record

    @property
    def records(self):
        """List of records in insertion order."""
        return list(self._records.values())

    @property
    def record_ids(self):
        """Set of record identifiers."""
        return set(self._records)

    @property
    def motor_loads(self):
        """Set of motor loads (hp) present in the dataset."""
        return {record.motor_load for record in self}

    @property
    def fault_types(self):
        """Set of fault types present in the dataset."""
        return {record.fault_type for record in self}

    def filter(self, **conditions):
        """Return a new dataset of records whose attributes match.

        Example: ``dataset.filter(fault_type="ball", motor_load=2)``. ``getattr`` looks up each attribute by name, so any record attribute or property can be used as a condition.
        """
        sample = next(iter(self), None)
        for attribute in conditions:
            if sample is not None and not hasattr(sample, attribute):
                raise InvalidSettingError(f"Unknown record attribute: {attribute}")

        matches = [
            record for record in self
            if all(getattr(record, key) == value
                   for key, value in conditions.items())
        ]
        return BearingDataset(matches, name=f"{self.name} (filtered)")

    def split_by_load(self, test_loads):
        """Split into development and test datasets by motor load.

        Every window of a recording stays with its recording, so no test recording leaks into development. Set operations verify that the two partitions share no record identifiers.
        """
        test_loads = set(test_loads)
        unknown = test_loads - self.motor_loads
        if unknown:
            raise InvalidSettingError(f"Loads not in dataset: {sorted(unknown)}")
        if test_loads == self.motor_loads:
            raise InvalidSettingError("At least one load must remain for development")

        development = BearingDataset(
            [r for r in self if r.motor_load not in test_loads],
            name=f"{self.name} (development)")
        test = BearingDataset(
            [r for r in self if r.motor_load in test_loads],
            name=f"{self.name} (test)")

        # Leakage guard: partitions must be disjoint and together complete.
        if development.record_ids & test.record_ids:
            raise InvalidSettingError("Development and test records overlap")
        if development.record_ids | test.record_ids != self.record_ids:
            raise InvalidSettingError("Split lost records")
        return development, test

    def class_counts(self):
        """Return a dictionary of record counts per fault type."""
        return dict(Counter(record.fault_type for record in self))

    def summary_rows(self):
        """Return one metadata dictionary per record (for tables/CSV)."""
        return [record.metadata() for record in self]

    def __len__(self):
        """Return the number of records."""
        return len(self._records)

    def __iter__(self):
        """Iterate over records in insertion order."""
        return iter(self._records.values())

    def __getitem__(self, record_id):
        """Return the record with the given identifier."""
        try:
            return self._records[record_id]
        except KeyError:
            raise KeyError(f"No record named '{record_id}' in {self.name}") from None

    def __contains__(self, item):
        """Support ``"IR007_0" in dataset`` and ``record in dataset``."""
        if isinstance(item, VibrationRecord):
            item = item.record_id
        return item in self._records

    def __add__(self, other):
        """Combine two datasets that share no record identifiers."""
        if not isinstance(other, BearingDataset):
            return NotImplemented
        overlap = self.record_ids & other.record_ids
        if overlap:
            raise InvalidSignalError(f"Datasets overlap: {sorted(overlap)}")
        return BearingDataset(self.records + other.records,
                              name=f"{self.name} + {other.name}")

    def __str__(self):
        """Return a short multi-line summary of the dataset."""
        counts = ", ".join(f"{name}: {count}"
                           for name, count in sorted(self.class_counts().items()))
        loads = ", ".join(str(load) for load in sorted(self.motor_loads))
        return (f"{self.name}\n  {len(self)} recordings ({counts})\n"
                f"  motor loads (hp): {loads}")


if __name__ == "__main__":
    # Dataset-summary utility; it does not run when the module is imported.
    core = BearingDataset.from_cwru()
    print(core)
    for record in core:
        print(" ", record)
