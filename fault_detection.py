"""Classical rule-based fault detection and a streaming monitor.

Course: AAI/CPE/EE 551 - Bearing Fault Detection and Diagnosis
Author: Amir Khan

Stage 1 of the project. Healthy-reference limits are learned from normal development windows only: a safety margin times a high percentile of each metric. A percentile-based limit tolerates the differences between healthy recordings (for example, the 0 hp baseline vibrates about 25 % more than the others), which a mean + k*std limit from very similar windows does not. A window is flagged when any metric exceeds its limit, and the envelope spectrum then suggests the fault type from the strongest defect frequency. The limits are frozen before any test data is seen.

``StreamingMonitor`` replays windows as if they arrived from a live sensor and raises an alarm when several recent windows are flagged.
"""

from collections import deque

import numpy as np

from errors import InvalidSettingError, MissingClassError
from signal_analysis import FAULT_FREQUENCY


REFERENCE_METRICS = ("rms", "kurtosis", "crest_factor", "env_BPFI",
                     "env_BPFO", "env_BSF")
REFERENCE_PERCENTILE = 99.5   # high percentile of the healthy values
SAFETY_MARGIN = 1.25          # limit = margin * percentile
MIN_DEFECT_RATIO = 6.0        # envelope ratio needed to name a fault type


def compute_reference_limits(healthy_rows, metrics=REFERENCE_METRICS,
                             margin=SAFETY_MARGIN,
                             percentile=REFERENCE_PERCENTILE):
    """Return upper limits learned from healthy feature rows.

    Args:
        healthy_rows (list[dict]): Feature dictionaries of normal windows from development data only.
        metrics (tuple[str]): Metrics to monitor.
        margin (float): Safety factor (>= 1) applied to the percentile.
        percentile (float): Percentile of the healthy values (0-100).

    Returns:
        dict: ``{metric: upper_limit}``.
    """
    if margin < 1:
        raise InvalidSettingError("margin must be at least 1")
    if not 0 < percentile <= 100:
        raise InvalidSettingError("percentile must be in (0, 100]")
    if len(healthy_rows) < 2:
        raise MissingClassError("At least two healthy windows are needed")

    limits = {}
    for metric in metrics:
        values = np.array([row[metric] for row in healthy_rows], dtype=float)
        limits[metric] = float(margin * np.percentile(values, percentile))
    return limits


def detect_fault(features, limits):
    """Apply the reference limits to one window.

    A window is faulty when at least one metric is strictly above its limit; a value exactly on the limit is still healthy.

    Returns:
        dict: ``status`` ("healthy"/"faulty"), the list of exceeded ``flags``, and the suggested ``fault_type`` ("n/a" if healthy).
    """
    missing = set(limits) - set(features)
    if missing:
        raise InvalidSettingError(f"Features missing for limits: {sorted(missing)}")

    flags = [metric for metric, limit in limits.items()
             if features[metric] > limit]
    if not flags:
        return {"status": "healthy", "flags": flags, "fault_type": "n/a"}
    return {"status": "faulty", "flags": flags,
            "fault_type": suggest_fault_type(features)}


def suggest_fault_type(features, min_ratio=MIN_DEFECT_RATIO):
    """Name the fault whose defect frequency dominates the envelope.

    Returns ``"unknown"`` when no defect peak is clearly above background, which is common for ball faults whose impacts are weak.
    """
    ratios = {fault: features[f"env_{frequency}"]
              for fault, frequency in FAULT_FREQUENCY.items()}
    best_fault = max(ratios, key=ratios.get)
    if ratios[best_fault] < min_ratio:
        return "unknown"
    return best_fault


def evaluate_rule_detector(rows, limits):
    """Score the rule-based detector on labelled feature rows.

    Returns:
        dict: detection recall, false-alarm rate, the share of detected faulty windows whose suggested type is correct, and per-window decisions.
    """
    decisions = [detect_fault(row, limits) for row in rows]
    faulty = [d for d, row in zip(decisions, rows) if row["status"] == "faulty"]
    healthy = [d for d, row in zip(decisions, rows) if row["status"] == "healthy"]

    detected = [(d, row) for d, row in zip(decisions, rows)
                if row["status"] == "faulty" and d["status"] == "faulty"]
    typed_correctly = sum(1 for d, row in detected
                          if d["fault_type"] == row["fault_type"])

    def share(count, total):
        """Return count / total, or NaN when the total is zero."""
        return count / total if total else float("nan")

    return {
        "detection_recall": share(sum(d["status"] == "faulty" for d in faulty),
                                  len(faulty)),
        "false_alarm_rate": share(sum(d["status"] == "faulty" for d in healthy),
                                  len(healthy)),
        "type_hint_accuracy": share(typed_correctly, len(detected)),
        "decisions": decisions,
    }


class StreamingMonitor:
    """Watch a stream of windows and raise alarms on persistent faults.

    A fixed-length ``deque`` (a queue) keeps the most recent decisions; the oldest decision drops out automatically when a new one arrives. The alarm needs ``alarm_count`` flagged windows out of the last ``history``, which suppresses isolated false alarms.
    """

    STATES = ("OK", "WARNING", "ALARM")

    def __init__(self, limits, history=8, alarm_count=5):
        """Create a monitor with frozen reference limits."""
        if not 0 < alarm_count <= history:
            raise InvalidSettingError("Need 0 < alarm_count <= history")
        self.limits = dict(limits)
        self.history = history
        self.alarm_count = alarm_count
        self.recent = deque(maxlen=history)
        self.log = []

    @property
    def flagged(self):
        """Number of flagged windows currently in the queue."""
        return sum(self.recent)

    @property
    def state(self):
        """Current monitor state: OK, WARNING, or ALARM."""
        if self.flagged >= self.alarm_count:
            return "ALARM"
        if self.flagged > 0:
            return "WARNING"
        return "OK"

    def update(self, features):
        """Process one window and return the new state."""
        decision = detect_fault(features, self.limits)
        self.recent.append(decision["status"] == "faulty")
        self.log.append({"window": len(self.log), "state": self.state,
                         "flags": ",".join(decision["flags"]),
                         "fault_type": decision["fault_type"]})
        return self.state

    def run(self, feature_rows):
        """Feed many windows; yield ``(index, state)`` after each one."""
        for index, features in enumerate(feature_rows):
            yield index, self.update(features)

    def reset(self):
        """Clear the queue and the log."""
        self.recent.clear()
        self.log.clear()

    def __str__(self):
        """Return the current state and queue occupancy."""
        return (f"StreamingMonitor[{self.state}] {self.flagged}/{len(self.recent)} "
                f"recent windows flagged (alarm at {self.alarm_count}/{self.history})")


if __name__ == "__main__":
    # Tiny demonstration with hand-made feature dictionaries.
    healthy = [{"rms": 0.06 + 0.002 * i, "kurtosis": 3.0, "crest_factor": 3.8,
                "env_BPFI": 3.0, "env_BPFO": 3.0, "env_BSF": 2.7} for i in range(10)]
    reference = compute_reference_limits(healthy)
    fault = dict(healthy[0], rms=0.4, env_BPFO=25.0)
    print(reference)
    print(detect_fault(healthy[0], reference))
    print(detect_fault(fault, reference))
    monitor = StreamingMonitor(reference, history=4, alarm_count=3)
    for step, state in monitor.run([healthy[1], fault, fault, fault]):
        print(step, state)
    print(monitor)
