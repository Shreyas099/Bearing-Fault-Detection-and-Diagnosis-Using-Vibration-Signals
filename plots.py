"""Matplotlib figures for exploring signals and explaining results.

Course: AAI/CPE/EE 551 - Bearing Fault Detection and Diagnosis
Author: Shreyas Rajeev

Every function returns the Matplotlib ``Figure`` so the notebook can show it, and optionally saves it to ``save_path`` (PNG) for the report.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import signal_analysis
from errors import InvalidSettingError


# One consistent colour per fault type across all figures.
FAULT_COLOURS = {"normal": "#2b8a3e", "inner_race": "#c92a2a",
                 "outer_race": "#1864ab", "ball": "#e67700"}
DEFECT_COLOURS = {"BPFI": "#c92a2a", "BPFO": "#1864ab", "BSF": "#e67700"}


def _finish(figure, save_path):
    """Tighten the layout and save the figure when a path is given."""
    figure.tight_layout()
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=120)
    return figure


def plot_waveform(record, seconds=0.25, save_path=None):
    """Plot the first ``seconds`` of a recording's acceleration."""
    if seconds <= 0:
        raise InvalidSettingError("seconds must be positive")
    samples = min(len(record), int(seconds * record.sampling_rate))
    time_axis = np.arange(samples) / record.sampling_rate

    figure, axis = plt.subplots(figsize=(10, 3))
    axis.plot(time_axis * 1000, record.signal[:samples], linewidth=0.7,
              color=FAULT_COLOURS[record.fault_type])
    axis.set(title=f"Waveform - {record}", xlabel="Time (ms)",
             ylabel="Acceleration (g)")
    axis.grid(alpha=0.3)
    return _finish(figure, save_path)


def plot_spectrum(record, max_hz=6000, save_path=None):
    """Plot the amplitude spectrum of a whole recording."""
    frequencies, amplitudes = signal_analysis.amplitude_spectrum(
        record.signal, record.sampling_rate)
    keep = frequencies <= max_hz

    figure, axis = plt.subplots(figsize=(10, 3))
    axis.plot(frequencies[keep], amplitudes[keep], linewidth=0.6,
              color=FAULT_COLOURS[record.fault_type])
    low, high = signal_analysis.ENVELOPE_BAND
    axis.axvspan(low, high, color="grey", alpha=0.12,
                 label="envelope band-pass")
    axis.set(title=f"Amplitude spectrum - {record.record_id}",
             xlabel="Frequency (Hz)", ylabel="Amplitude (g)")
    axis.legend(loc="upper right")
    axis.grid(alpha=0.3)
    return _finish(figure, save_path)


def plot_envelope_spectrum(record, max_hz=500, save_path=None):
    """Plot the envelope spectrum with expected defect frequencies marked.

    A fault shows up as a peak (and harmonics) at its defect frequency: BPFI for inner race, BPFO for outer race, BSF for ball faults.
    """
    frequencies, amplitudes = signal_analysis.envelope_spectrum(
        record.signal, record.sampling_rate)
    keep = (frequencies > 2) & (frequencies <= max_hz)

    figure, axis = plt.subplots(figsize=(10, 3.5))
    axis.plot(frequencies[keep], amplitudes[keep], color="black", linewidth=0.7)
    expected = signal_analysis.defect_frequencies(record.shaft_rpm)
    for name, colour in DEFECT_COLOURS.items():
        for harmonic in (1, 2):
            axis.axvline(harmonic * expected[name], color=colour, alpha=0.7,
                         linestyle="--" if harmonic == 1 else ":",
                         label=f"{name} = {expected[name]:.1f} Hz" if harmonic == 1 else None)
    axis.set(title=f"Envelope spectrum - {record.record_id} "
                   f"({record.fault_type})",
             xlabel="Frequency (Hz)", ylabel="Envelope amplitude (g)")
    axis.legend(loc="upper right")
    axis.grid(alpha=0.3)
    return _finish(figure, save_path)


def plot_metric_distributions(table, metrics=("rms", "kurtosis", "crest_factor",
                                              "env_BPFI", "env_BPFO", "env_BSF"),
                              limits=None, save_path=None):
    """Box plots of selected features per fault type.

    When ``limits`` (from the rule-based detector) are given, each limit is drawn as a dashed horizontal line.
    """
    order = [name for name in FAULT_COLOURS if name in set(table["fault_type"])]
    columns = 3
    rows = int(np.ceil(len(metrics) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(12, 3.2 * rows))
    labels = {
        "rms": ("Vibration level", "RMS acceleration (g)"),
        "kurtosis": ("Impulsiveness", "Pearson kurtosis (unitless)"),
        "crest_factor": ("Peak relative to RMS", "Peak / RMS (unitless)"),
        "env_BPFI": ("Inner-race signature (BPFI)", "Peaks / background (unitless)"),
        "env_BPFO": ("Outer-race signature (BPFO)", "Peaks / background (unitless)"),
        "env_BSF": ("Ball-spin signature (BSF)", "Peaks / background (unitless)"),
    }

    for axis, metric in zip(np.ravel(axes), metrics):
        groups = [table.loc[table["fault_type"] == name, metric] for name in order]
        boxes = axis.boxplot(groups, patch_artist=True, showfliers=False)
        axis.set_xticks(range(1, len(order) + 1), order, rotation=20)
        for patch, name in zip(boxes["boxes"], order):
            patch.set_facecolor(FAULT_COLOURS[name])
            patch.set_alpha(0.6)
        if limits and metric in limits:
            axis.axhline(limits[metric], color="black", linestyle="--",
                         linewidth=1, label="healthy limit")
            axis.legend(loc="upper left", fontsize=8)
        title, ylabel = labels.get(metric, (metric, "Feature value"))
        axis.set(title=title, ylabel=ylabel)
        axis.grid(alpha=0.3)
    for axis in np.ravel(axes)[len(metrics):]:
        axis.set_visible(False)
    return _finish(figure, save_path)


def plot_confusion_matrix(matrix, labels, title, axis=None, save_path=None):
    """Draw a confusion matrix with counts in each cell."""
    matrix = np.asarray(matrix)
    if matrix.shape != (len(labels), len(labels)):
        raise InvalidSettingError("Matrix shape does not match the labels")

    if axis is None:
        figure, axis = plt.subplots(figsize=(4.2, 3.6))
    else:
        figure = axis.figure
    axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(len(labels)), labels, rotation=30)
    axis.set_yticks(range(len(labels)), labels)
    axis.set(xlabel="Predicted", ylabel="True", title=title)
    threshold = matrix.max() / 2 if matrix.size else 0
    for (row, column), count in np.ndenumerate(matrix):
        axis.text(column, row, str(count), ha="center", va="center",
                  color="white" if count > threshold else "black")
    return _finish(figure, save_path)


def plot_cross_validation(summary, save_path=None):
    """Grouped bar chart of leave-one-load-out scores."""
    metrics = ("detection_recall", "type_accuracy", "diameter_accuracy",
               "end_to_end_accuracy")
    loads = summary["held_out_load_hp"].tolist()
    width = 0.8 / len(metrics)

    figure, axis = plt.subplots(figsize=(9, 3.5))
    for offset, metric in enumerate(metrics):
        positions = np.arange(len(loads)) + offset * width
        axis.bar(positions, summary[metric], width=width,
                 label=metric.replace("_", " "))
    axis.set_xticks(np.arange(len(loads)) + width * (len(metrics) - 1) / 2,
                    [f"{load} hp held out" for load in loads])
    axis.set(ylim=(0.8, 1.01), ylabel="Score",
             title="Leave-one-load-out evaluation")
    axis.legend(loc="lower right", fontsize=8)
    axis.grid(axis="y", alpha=0.3)
    return _finish(figure, save_path)


def plot_monitor_timeline(log, save_path=None):
    """Plot the state of a ``StreamingMonitor`` over successive windows."""
    if not log:
        raise InvalidSettingError("The monitor log is empty")
    levels = {"OK": 0, "WARNING": 1, "ALARM": 2}
    colours = {"OK": "#2b8a3e", "WARNING": "#e67700", "ALARM": "#c92a2a"}
    windows = [entry["window"] for entry in log]
    states = [entry["state"] for entry in log]

    figure, axis = plt.subplots(figsize=(10, 2.6))
    axis.step(windows, [levels[s] for s in states], where="post", color="grey")
    axis.scatter(windows, [levels[s] for s in states],
                 c=[colours[s] for s in states], zorder=3)
    axis.set_yticks(list(levels.values()), list(levels))
    axis.set(xlabel="Window number (0.17 s hop)", title="Streaming monitor state")
    axis.grid(alpha=0.3)
    return _finish(figure, save_path)


if __name__ == "__main__":
    # Draw the plots for one synthetic record when run as a script.
    from records import VibrationRecord

    rate = 12000
    time_axis = np.arange(rate * 2) / rate
    demo = VibrationRecord("demo", np.sin(2 * np.pi * 157 * time_axis)
                           * np.sin(2 * np.pi * 3000 * time_axis), rate, "normal")
    plot_waveform(demo)
    plot_envelope_spectrum(demo)
    plt.show()
