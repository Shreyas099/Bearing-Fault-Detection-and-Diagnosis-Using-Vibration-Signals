"""Machine-learning fault detection, type, and diameter classification.

Course: AAI/CPE/EE 551 - Bearing Fault Detection and Diagnosis
Author: Shreyas Rajeev

Stage 2 of the project. Numerical features from ``signal_analysis`` feed three scikit-learn models that run as a cascade:

1. a binary detector (healthy / faulty) that sees every window;
2. a fault-type classifier (inner race / outer race / ball);
3. a fault-diameter classifier (0.007 / 0.014 / 0.021 in).

Models 2 and 3 are trained on faulty windows only and are applied only to windows the detector calls faulty; healthy predictions get ``"n/a"``. Evaluation always holds out whole motor loads, so no window of a test recording is ever seen during training.
"""

import time
from collections import Counter
from functools import wraps

import numpy as np
import pandas as pd
from sklearn import ensemble
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import signal_analysis
from errors import InvalidSettingError, MissingClassError, NotFittedError
from records import NOT_APPLICABLE


WINDOW_SIZE = 4096        # samples per window (0.34 s at 12 kHz)
WINDOW_STEP = 2048        # 50 % overlap between consecutive windows
RANDOM_STATE = 42         # fixed seed for reproducible results
SUPPORTED_MODELS = ("RandomForestClassifier", "ExtraTreesClassifier")
TYPE_LABELS = ("inner_race", "outer_race", "ball")
DIAMETER_LABELS = ("0.007", "0.014", "0.021")
LABEL_COLUMNS = ("record_id", "window_index", "motor_load", "fault_type",
                 "fault_diameter", "status")


def timed(function):
    """Decorator that reports how long a function call took."""
    @wraps(function)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = function(*args, **kwargs)
        wrapper.last_seconds = time.perf_counter() - start
        print(f"[timed] {function.__name__} took {wrapper.last_seconds:.2f} s")
        return result

    wrapper.last_seconds = None
    return wrapper


def iter_feature_rows(dataset, window_size=WINDOW_SIZE, step=WINDOW_STEP):
    """Yield one feature dictionary per window of every record."""
    for record in dataset:
        # Design the band-pass filter once per record (closure reuse).
        bandpass = signal_analysis.make_bandpass_filter(
            *signal_analysis.ENVELOPE_BAND, record.sampling_rate)
        labels = record.metadata()
        for index, window in enumerate(record.iter_windows(window_size, step)):
            row = {
                "record_id": record.record_id,
                "window_index": index,
                "motor_load": labels["motor_load"],
                "fault_type": labels["fault_type"],
                "fault_diameter": labels["fault_diameter"],
                "status": labels["status"],
            }
            row.update(signal_analysis.extract_features(
                window, record.sampling_rate, record.shaft_rpm, bandpass))
            yield row


@timed
def build_feature_table(dataset, window_size=WINDOW_SIZE, step=WINDOW_STEP):
    """Return a pandas DataFrame with one row of features per window."""
    table = pd.DataFrame(iter_feature_rows(dataset, window_size, step))
    if table.empty:
        raise InvalidSettingError("The dataset produced no windows")
    return table


def feature_columns(table):
    """Return the numerical feature column names of a feature table."""
    return [column for column in table.columns if column not in LABEL_COLUMNS]


def build_estimator(model_name, random_state=RANDOM_STATE, balanced=False):
    """Create a scaled scikit-learn pipeline from a model name.

    ``getattr`` looks the class up in ``sklearn.ensemble`` by name, so a model can be chosen from a setting string such as ``"ExtraTreesClassifier"``.
    """
    if model_name not in SUPPORTED_MODELS:
        raise InvalidSettingError(
            f"Unsupported model '{model_name}'. Choose one of {SUPPORTED_MODELS}")
    model_class = getattr(ensemble, model_name)
    model = model_class(n_estimators=300, random_state=random_state,
                        class_weight="balanced" if balanced else None,
                        n_jobs=-1)
    return make_pipeline(StandardScaler(), model)


class FaultClassifier:
    """Three-stage fault classifier that holds a training dataset.

    Composition: the classifier owns a ``BearingDataset`` (the development data) and three fitted scikit-learn pipelines.
    """

    def __init__(self, dataset, model_name="RandomForestClassifier",
                 window_size=WINDOW_SIZE, step=WINDOW_STEP,
                 random_state=RANDOM_STATE):
        """Store the training dataset and model settings (nothing is fit)."""
        if len(dataset) == 0:
            raise InvalidSettingError("Cannot train on an empty dataset")
        build_estimator(model_name)  # validate the name early
        self.dataset = dataset
        self.model_name = model_name
        self.window_size = window_size
        self.step = step
        self.random_state = random_state
        self.feature_names = []
        self.models = {}
        self.training_windows = 0

    @property
    def is_fitted(self):
        """True after :meth:`fit` has trained all three models."""
        return len(self.models) == 3

    def fit(self, feature_table=None):
        """Train the detector, type, and diameter models.

        Args:
            feature_table (pandas.DataFrame | None): A precomputed table. Only rows whose ``record_id`` belongs to this classifier's dataset are used, so a shared table cannot leak test data.

        Returns:
            FaultClassifier: ``self``, to allow chaining.
        """
        if feature_table is None:
            feature_table = build_feature_table(self.dataset, self.window_size,
                                                self.step)
        table = feature_table[feature_table["record_id"].isin(self.dataset.record_ids)]
        if table.empty:
            raise MissingClassError("No feature rows match the training dataset")

        statuses = set(table["status"])
        if statuses != {"healthy", "faulty"}:
            raise MissingClassError(
                f"Detector needs healthy and faulty windows, got {sorted(statuses)}")
        faulty = table[table["status"] == "faulty"]
        missing_types = set(TYPE_LABELS) - set(faulty["fault_type"])
        if missing_types:
            raise MissingClassError(f"Missing fault types: {sorted(missing_types)}")

        self.feature_names = feature_columns(table)
        features = table[self.feature_names]
        self.models = {
            "detector": build_estimator(self.model_name, self.random_state,
                                        balanced=True)
            .fit(features, table["status"]),
            "type": build_estimator(self.model_name, self.random_state)
            .fit(faulty[self.feature_names], faulty["fault_type"]),
            "diameter": build_estimator(self.model_name, self.random_state)
            .fit(faulty[self.feature_names], faulty["fault_diameter"]),
        }
        self.training_windows = len(table)
        return self

    def _require_fitted(self):
        """Raise NotFittedError if the models have not been trained."""
        if not self.is_fitted:
            raise NotFittedError("Call fit() before requesting predictions")

    def predict(self, feature_table):
        """Return window predictions for all three tasks as a DataFrame.

        Type and diameter are predicted only for windows the detector marks faulty; healthy windows receive ``"n/a"``.
        """
        self._require_fitted()
        missing = set(self.feature_names) - set(feature_table.columns)
        if missing:
            raise InvalidSettingError(f"Feature table lacks columns: {sorted(missing)}")

        features = feature_table[self.feature_names]
        status = self.models["detector"].predict(features)
        predicted_type = np.full(len(features), NOT_APPLICABLE, dtype=object)
        predicted_diameter = predicted_type.copy()

        faulty_mask = status == "faulty"
        if faulty_mask.any():
            predicted_type[faulty_mask] = self.models["type"].predict(features[faulty_mask])
            predicted_diameter[faulty_mask] = self.models["diameter"].predict(
                features[faulty_mask])

        predictions = feature_table[[c for c in LABEL_COLUMNS
                                     if c in feature_table.columns]].copy()
        predictions["pred_status"] = status
        predictions["pred_type"] = predicted_type
        predictions["pred_diameter"] = predicted_diameter
        return predictions

    def predict_diagnostic(self, feature_table):
        """Predict type and diameter for known-faulty windows (no gate).

        This isolates the diagnostic models from detector errors.
        """
        self._require_fitted()
        features = feature_table[self.feature_names]
        return (self.models["type"].predict(features),
                self.models["diameter"].predict(features))

    def predict_record(self, record):
        """Diagnose a whole recording by majority vote over its windows."""
        self._require_fitted()
        rows = list(iter_feature_rows([record], self.window_size, self.step))
        predictions = self.predict(pd.DataFrame(rows))

        status_votes = Counter(predictions["pred_status"])
        status, votes = status_votes.most_common(1)[0]
        diagnosis = {
            "record_id": record.record_id,
            "windows": len(predictions),
            "pred_status": status,
            "status_confidence": votes / len(predictions),
            "pred_type": NOT_APPLICABLE,
            "pred_diameter": NOT_APPLICABLE,
        }
        if status == "faulty":
            faulty = predictions[predictions["pred_status"] == "faulty"]
            diagnosis["pred_type"] = Counter(faulty["pred_type"]).most_common(1)[0][0]
            diagnosis["pred_diameter"] = Counter(
                faulty["pred_diameter"]).most_common(1)[0][0]
        return diagnosis

    def feature_importances(self, task="detector", top=10):
        """Return the ``top`` most important features of a task model."""
        self._require_fitted()
        if task not in self.models:
            raise InvalidSettingError(f"Unknown task '{task}'")
        importances = self.models[task][-1].feature_importances_
        pairs = zip(self.feature_names, importances)
        # Sort (name, importance) pairs by importance, largest first.
        return sorted(pairs, key=lambda pair: pair[1], reverse=True)[:top]

    def __str__(self):
        """Return a short description of the classifier and its state."""
        state = (f"fitted on {self.training_windows} windows"
                 if self.is_fitted else "not fitted")
        return (f"FaultClassifier({self.model_name}, {len(self.dataset)} "
                f"recordings, {state})")


def _rate(numerator_mask, denominator_mask):
    """Return the fraction of ``denominator_mask`` rows also in numerator."""
    total = int(denominator_mask.sum())
    return float((numerator_mask & denominator_mask).sum() / total) if total else float("nan")


def score_predictions(predictions, classifier=None, test_table=None):
    """Compute detection, diagnostic, end-to-end, and record-level scores."""
    truth_faulty = predictions["status"] == "faulty"
    pred_faulty = predictions["pred_status"] == "faulty"
    results = {
        "test_windows": len(predictions),
        "detection_accuracy": accuracy_score(predictions["status"],
                                             predictions["pred_status"]),
        "detection_recall": _rate(pred_faulty, truth_faulty),
        "false_alarm_rate": _rate(pred_faulty, ~truth_faulty),
        "detection_confusion": confusion_matrix(
            predictions["status"], predictions["pred_status"],
            labels=["healthy", "faulty"]),
    }

    # End-to-end: every window must get status, type, and diameter right (healthy windows are correct when all three say healthy / n/a).
    end_to_end = ((predictions["pred_status"] == predictions["status"])
                  & (predictions["pred_type"].where(pred_faulty, "normal")
                     == predictions["fault_type"])
                  & (predictions["pred_diameter"] == predictions["fault_diameter"]))
    results["end_to_end_accuracy"] = float(end_to_end.mean())

    # Diagnostic scores on known-fault windows, independent of the detector.
    if classifier is not None and test_table is not None:
        faulty_rows = test_table[test_table["status"] == "faulty"]
        if not faulty_rows.empty:
            pred_type, pred_diameter = classifier.predict_diagnostic(faulty_rows)
            results["type_accuracy"] = accuracy_score(faulty_rows["fault_type"], pred_type)
            results["diameter_accuracy"] = accuracy_score(
                faulty_rows["fault_diameter"], pred_diameter)
            results["type_confusion"] = confusion_matrix(
                faulty_rows["fault_type"], pred_type, labels=list(TYPE_LABELS))
            results["diameter_confusion"] = confusion_matrix(
                faulty_rows["fault_diameter"], pred_diameter,
                labels=list(DIAMETER_LABELS))

    # Record level: majority vote of the windows of each recording.
    record_correct = []
    for _, group in predictions.groupby("record_id"):
        vote = Counter(zip(group["pred_status"], group["pred_type"],
                           group["pred_diameter"])).most_common(1)[0][0]
        truth = group.iloc[0]
        expected_type = truth["fault_type"] if truth["status"] == "faulty" else NOT_APPLICABLE
        record_correct.append(vote == (truth["status"], expected_type,
                                       truth["fault_diameter"]))
    results["record_accuracy"] = float(np.mean(record_correct))
    results["test_records"] = len(record_correct)
    return results


@timed
def train_and_evaluate(dataset, feature_table, test_loads=(3,),
                       model_name="RandomForestClassifier"):
    """Train on development loads and score on the held-out test loads.

    Returns:
        tuple: ``(classifier, results, predictions)`` where ``results`` is a dictionary of scores and ``predictions`` a DataFrame of windows.
    """
    development, test = dataset.split_by_load(test_loads)
    classifier = FaultClassifier(development, model_name=model_name).fit(feature_table)

    test_table = feature_table[feature_table["record_id"].isin(test.record_ids)]
    # Leakage guard: no training recording may appear in the test table.
    if set(test_table["record_id"]) & development.record_ids:
        raise InvalidSettingError("Test table contains development recordings")

    predictions = classifier.predict(test_table)
    results = score_predictions(predictions, classifier, test_table)
    results["test_loads"] = tuple(test_loads)
    results["model"] = model_name
    return classifier, results, predictions


def cross_validate_by_load(dataset, feature_table,
                           model_name="RandomForestClassifier"):
    """Leave-one-load-out evaluation; returns one summary row per fold."""
    summary = []
    for load in sorted(dataset.motor_loads):
        _, results, _ = train_and_evaluate(dataset, feature_table, (load,),
                                           model_name)
        summary.append({
            "held_out_load_hp": load,
            "detection_recall": results["detection_recall"],
            "false_alarm_rate": results["false_alarm_rate"],
            "type_accuracy": results.get("type_accuracy"),
            "diameter_accuracy": results.get("diameter_accuracy"),
            "end_to_end_accuracy": results["end_to_end_accuracy"],
            "record_accuracy": results["record_accuracy"],
        })
    return pd.DataFrame(summary)


if __name__ == "__main__":
    # Quick command-line run: train on loads 0-2, test on load 3.
    from records import BearingDataset

    core = BearingDataset.from_cwru()
    table = build_feature_table(core)
    model, scores, _ = train_and_evaluate(core, table, test_loads=(3,))
    print(model)
    for key in ("detection_recall", "false_alarm_rate", "type_accuracy",
                "diameter_accuracy", "end_to_end_accuracy", "record_accuracy"):
        print(f"{key:>22}: {scores[key]:.3f}")
