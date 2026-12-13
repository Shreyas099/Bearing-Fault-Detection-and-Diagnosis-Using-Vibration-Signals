# Bearing Fault Detection and Diagnosis Using Vibration Signals

**AAI/CPE/EE 551 Course Project, Fall 2026**

A Python program that listens to a machine's vibration and tells you whether its rolling-element bearing is **healthy or faulty**, **where** the fault is (inner race, outer race, or ball), and **how large** it is (0.007, 0.014, or 0.021 in). It uses real accelerometer recordings from the Case Western Reserve University (CWRU) Bearing Data Center.

---

## Table of contents

1. [Project description](#1-project-description)
2. [Project structure](#2-project-structure)
3. [Dependencies and environment](#3-dependencies-and-environment)
4. [How to run the program (step by step)](#4-how-to-run-the-program-step-by-step)
5. [How the requirements are met](#5-how-the-requirements-are-met)
6. [Results](#6-results)
7. [Data source](#7-data-source)
8. [Group members and contributions](#8-group-members-and-contributions)
9. [Project video](#9-project-video)

---

## 1. Project description

### Problem

Bearing failures are among the most common causes of unplanned downtime in motors, pumps, fans, and turbines. A small crack or pit on a bearing surface produces a short impact every time a rolling element passes over it. These impacts are buried in the normal machine vibration, so they are hard to see by eye, but they leave clear fingerprints in the signal: spiky waveforms (high kurtosis), energy at the structural resonance (2–5 kHz), and peaks in the **envelope spectrum** at the bearing's characteristic **defect frequencies** (BPFI, BPFO, BSF).

### Intended users

- **Maintenance and reliability engineers** who want an explainable first diagnosis from a vibration recording.
- **Students and instructors** learning condition monitoring and signal processing.

### What the program does

The main program, `main.ipynb`, runs this workflow:

1. **Loads the data.** It reads 40 CWRU recordings (4 healthy, 36 faulty, at motor loads of 0–3 hp), picks the correct drive-end channel in each MATLAB file, recovers the shaft speed, and resamples the 48 kHz healthy baselines to 12 kHz with anti-aliasing.
2. **Explores the signals.** It plots the waveform, the amplitude spectrum, and the envelope spectrum of any recording, with the expected defect frequencies marked.
3. **Extracts features.** It cuts each recording into windows of 4096 samples (0.34 s) with 50 % overlap and computes 16 features per window: time-domain metrics, the share of energy in each frequency band, and envelope defect-peak ratios.
4. **Stage 1, classical rule-based detector.** It learns healthy reference limits from the healthy development data only, flags windows that exceed any limit, and suggests the fault type from the strongest envelope peak. Every flag names the metric that triggered it.
5. **Stage 2, machine-learning cascade.** Three scikit-learn random forests run in sequence: a healthy/faulty detector, then a fault-type classifier and a diameter classifier for windows the detector calls faulty. A healthy prediction reports type and diameter as `n/a`.
6. **Evaluates honestly.** Every window of a recording stays in the same partition, and whole motor loads are held out for testing (train on loads 0–2, test on 3 hp, plus leave-one-load-out cross-validation). Set operations check that training and test recordings never overlap.
7. **Diagnoses a chosen recording.** It votes over all windows of the recording you pick and reports status, type, diameter, and confidence.
8. **Runs a streaming monitor demo.** A fixed-length queue replays windows as if they came from a live sensor and raises an `ALARM` once a fault persists.
9. **Exports results.** It writes measurements, limits, predictions, and scores to `outputs/` as CSV, JSON, and PNG files.

### Key results (held-out 3 hp load)

| | Stage 1 rules | Stage 2 ML |
| --- | --- | --- |
| Detection recall (faulty windows found) | 0.969 | **1.000** |
| False-alarm rate (healthy windows flagged) | 0.000 | **0.000** |
| Fault-type accuracy | 0.602 | **0.977** |
| Diameter accuracy | – | **0.998** |
| Recordings fully diagnosed correctly | – | **10 / 10** |

---

## 2. Project structure

```
Bearing-Fault-Detection-and-Diagnosis-Using-Vibration-Signals/
├── main.ipynb              # MAIN PROGRAM - run this notebook
├── errors.py               # Custom exception hierarchy
├── data_io.py              # Data I/O: manifests, MATLAB files, resampling, CSV/JSON export
├── records.py              # Classes VibrationRecord and BearingDataset (composition)
├── signal_analysis.py      # Metrics, FFT, band-pass closure, envelope spectrum, defect frequencies
├── fault_detection.py      # Stage 1: reference limits, detect_fault(), StreamingMonitor
├── ml_model.py             # Stage 2: FaultClassifier, train_and_evaluate(), cross-validation
├── plots.py                # Matplotlib figures
├── tests/                  # Pytest test suite (54 tests)
│   ├── test_data_io.py
│   ├── test_records.py
│   ├── test_signal_analysis.py
│   ├── test_fault_detection.py
│   ├── test_ml_model.py
│   └── test_pipeline.py    # integration tests on the real data
├── data/                   # CWRU recordings (161 .mat files) + manifests + provenance
│   ├── README.md           # data sources, test rig, defect frequencies, citation
│   ├── cwru_normal_baseline/
│   ├── cwru_12k_drive_end/
│   ├── cwru_48k_drive_end/   (optional extension, not used in the core study)
│   └── cwru_12k_fan_end/     (optional extension, not used in the core study)
├── outputs/                # created when the notebook runs (git-ignored)
├── requirements.txt        # pinned library versions
├── pytest.ini              # lets pytest find the modules from the repository root
└── README.md
```

### How the pieces connect

```
data/*.mat ──► data_io ──► records.VibrationRecord ──► records.BearingDataset
                                                            │
                         signal_analysis (features per window, via iter_windows generator)
                                                            │
                    ┌───────────────────────────────────────┴───────────────────┐
         fault_detection (Stage 1 rules)                       ml_model.FaultClassifier (Stage 2)
                    └───────────────────────┬───────────────────────────────────┘
                                 plots + data_io exports ──► main.ipynb / outputs/
```

| Module | Main contents |
| --- | --- |
| `errors.py` | `BearingProjectError` base class plus `DataLoadError`, `InvalidSignalError`, `InvalidSettingError`, `NotFittedError`, `MissingClassError` |
| `data_io.py` | `read_manifest()`, `read_recording()`, `load_drive_end()`, `resample_signal()`, `select_core_rows()`, `load_core_recording()`, `export_rows_csv()`, `save_json()`, `load_json()` |
| `records.py` | `VibrationRecord` (validation, `iter_windows()` generator, `__str__`, `__eq__`, `__len__`), `BearingDataset` (`from_cwru()`, `filter()`, `split_by_load()`, `__add__`, `__contains__`, `__getitem__`, `__iter__`, `__len__`, `__str__`) |
| `signal_analysis.py` | `calculate_metrics()`, `amplitude_spectrum()`, `make_bandpass_filter()` (closure), `envelope_spectrum()`, `defect_frequencies()`, `extract_features()` |
| `fault_detection.py` | `compute_reference_limits()`, `detect_fault()`, `suggest_fault_type()`, `evaluate_rule_detector()`, `StreamingMonitor` (deque queue) |
| `ml_model.py` | `timed` decorator, `build_feature_table()`, `build_estimator()` (uses `getattr`), `FaultClassifier`, `score_predictions()`, `train_and_evaluate()`, `cross_validate_by_load()` |
| `plots.py` | waveform, spectrum, envelope spectrum, feature box plots, confusion matrices, cross-validation bars, monitor timeline |

---

## 3. Dependencies and environment

| Item | Version |
| --- | --- |
| Python | **3.12** (tested with 3.12.16; the course allows 3.12–3.14) |
| Jupyter kernel | **Python 3 (ipykernel)**, i.e. the `python3` kernel of the project's virtual environment `.venv` |
| numpy | 2.5.5: arrays, FFT |
| scipy | 1.18.1: MATLAB loading, Butterworth filter, Hilbert transform, resampling, kurtosis |
| pandas | 3.1.2: feature tables and CSV export |
| matplotlib | 3.11.2: all figures |
| scikit-learn | 1.10.0: random forests, scaling, metrics |
| pytest | 9.2.0: tests |
| jupyter, ipykernel | 1.1.1, 7.4.0: running the notebook |

Built-in modules used: `pathlib`, `csv`, `json`, `collections` (`deque`, `Counter`), `functools`, `time`, `sys`.

All versions are pinned in `requirements.txt`. Installing them into a virtual environment (Section 4) keeps them separate from any other Python on your computer.

---

## 4. How to run the program (step by step)

The steps for Windows and macOS are listed separately. Run each command in order.

> **Disk space:** the repository is about 700 MB because it includes all 161 CWRU recordings. Nothing else needs to be downloaded.

### Step 1: Install Python 3.12 (skip if you already have it)

**Windows**
1. Download the "Windows installer (64-bit)" for Python 3.12 from <https://www.python.org/downloads/windows/>.
2. Run it and **tick "Add python.exe to PATH"** on the first screen, then click *Install Now*.
3. Open **Command Prompt** and check the installation:
   ```bat
   py -3.12 --version
   ```
   It should print `Python 3.12.x`.

**macOS**
1. Download the "macOS 64-bit universal2 installer" for Python 3.12 from <https://www.python.org/downloads/macos/> and run it. Alternatively, with Homebrew: `brew install python@3.12`.
2. Open **Terminal** and check the installation:
   ```bash
   python3.12 --version
   ```
   It should print `Python 3.12.x`.

### Step 2: Get the code and data

**Option A, with Git** (install it from <https://git-scm.com/downloads> if needed):

Windows (Command Prompt) or macOS (Terminal):
```bash
git clone https://github.com/Shreyas099/Bearing-Fault-Detection-and-Diagnosis-Using-Vibration-Signals.git
cd Bearing-Fault-Detection-and-Diagnosis-Using-Vibration-Signals
```

**Option B, without Git:** on the GitHub page click the green **Code** button, then **Download ZIP**. Unzip it and open a terminal in the unzipped folder. On Windows, open the folder in File Explorer, type `cmd` in the address bar, and press Enter. On macOS, right-click the folder and choose **New Terminal at Folder**. The folder may be called `...-main`; that is fine.

Every command from here on must be run **inside this project folder**, the one that contains `main.ipynb`.

### Step 3: Create and activate a virtual environment

**Windows (Command Prompt)**
```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
```

**macOS (Terminal)**
```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

After activation the prompt starts with `(.venv)`. If you open a new terminal later, run the activate command again. On Windows PowerShell, use `.venv\Scripts\Activate.ps1` instead. If PowerShell refuses to run it, use Command Prompt.

### Step 4: Install the libraries

Same command on both systems, with `(.venv)` active:
```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```
This takes a few minutes the first time.

### Step 5: Run the tests (optional but recommended)

```bash
python -m pytest
```
Expected result: `54 passed` in about 20 seconds. The tests check the calculations (RMS, kurtosis, spectral peaks, defect frequencies), the rule boundaries, invalid inputs and error handling, the disjoint train/test recording IDs, the `n/a` outputs for healthy predictions, and the whole pipeline on the real data.

### Step 6: Run the main program (`main.ipynb`)

```bash
python -m jupyter notebook main.ipynb
```
1. A browser tab opens with the notebook. Check that the kernel shown in the top-right corner is **Python 3 (ipykernel)**. Because Jupyter was started from the activated `.venv`, this kernel uses the project's Python 3.12 and libraries.
2. From the menu choose **Kernel → Restart Kernel and Run All Cells…** and confirm with **Restart**.
3. Wait about 1 minute. Feature extraction takes about 10 s and the cross-validation about 10 s.
4. Scroll through the results: the dataset summary, signal plots, feature table, Stage 1 rule results, Stage 2 ML scores and confusion matrices, cross-validation, the diagnosis of a selected recording, the streaming monitor, the error-handling demo, and the exported files.
5. **Try your own input.** In Section 3 change `RECORD_ID` (for example to `"IR021_2"` or `"Normal_1"`), and in Section 7 change `DIAGNOSE_ID` to any 3 hp recording (for example `"Normal_3"`, `"IR007_3"`, `"OR021@6_3"`). Then run the cells again.
6. The exported files appear in the new `outputs/` folder: `measurements.csv`, `reference_limits.json`, `window_predictions.csv`, `record_predictions.csv`, `cross_validation.csv`, `evaluation.json`, and the PNG figures.

**Using VS Code instead:** open the folder in VS Code (with the *Python* and *Jupyter* extensions), open `main.ipynb`, click **Select Kernel → Python Environments → .venv (Python 3.12)**, then click **Run All**.

### Step 7 (optional): Run the modules on their own

Each module has an `if __name__ == "__main__":` block, so it can also run as a small script:
```bash
python records.py          # dataset summary of the 40 core recordings
python data_io.py          # data audit: file, samples, and shaft speed per recording
python ml_model.py         # train on loads 0-2 and print test-load scores
python fault_detection.py  # small demo of the rule-based detector and monitor
python signal_analysis.py  # features of a synthetic outer-race fault
```

### Troubleshooting

| Problem | Fix |
| --- | --- |
| `py` or `python3.12` is not found | Repeat Step 1. On Windows, re-run the installer and tick *Add python.exe to PATH*. |
| `ModuleNotFoundError: No module named 'numpy'` in the notebook | The notebook is not using `.venv`. Close Jupyter, activate `.venv` (Step 3), and start it again with `python -m jupyter notebook main.ipynb`. |
| `FileNotFoundError: Recording not found` | Jupyter was started outside the project folder, or the `data/` folder is incomplete. Start Jupyter from the folder that contains `main.ipynb`. |
| PowerShell blocks `Activate.ps1` | Use Command Prompt, or run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`. |

---

## 5. How the requirements are met

### Overall requirements

| Requirement | Where |
| --- | --- |
| Real engineering problem solved with correct results | Bearing fault detection on real CWRU data; results in Section 6, checked by 54 tests |
| `main.ipynb` as main program, other code in `.py` modules | `main.ipynb` imports `data_io`, `records`, `signal_analysis`, `fault_detection`, `ml_model`, `plots`, `errors` |
| Public dataset with source information | CWRU Bearing Data Center, see Section 7 and `data/README.md`. No AI-generated data. |
| Python 3.12–3.14 | Python 3.12 |
| GitHub, at least 5 meaningful commits per member | See the commit history and Section 8 |

### Part 1 (all 10 components)

| # | Requirement | Implementation |
| --- | --- | --- |
| 1 | Two or more meaningful classes with a relationship | `VibrationRecord` and `BearingDataset` in `records.py`: a `BearingDataset` **is composed of** `VibrationRecord` objects. `FaultClassifier` (`ml_model.py`) is **composed of** a `BearingDataset` and three scikit-learn pipelines. `StreamingMonitor` (`fault_detection.py`) holds limits and a queue. The exception classes in `errors.py` use **inheritance**. All have constructors, attributes, methods, and instances in the notebook. |
| 2 | Two or more meaningful functions | `calculate_metrics()`, `envelope_spectrum()`, `defect_frequencies()`, `extract_features()` (signal_analysis); `compute_reference_limits()`, `detect_fault()` (fault_detection); `train_and_evaluate()`, `cross_validate_by_load()` (ml_model); `load_core_recording()`, `resample_signal()` (data_io) |
| 3 | Two or more advanced libraries | **NumPy** (signals, FFT), **SciPy** (`loadmat`, `butter`/`sosfiltfilt`, `hilbert`, `resample_poly`, `kurtosis`), **pandas** (feature tables), **Matplotlib** (figures), **scikit-learn** (random forests, scaling, metrics) |
| 4 | Two or more exception scenarios, and two or more pytest tests | Missing file (`FileNotFoundError`), corrupt MATLAB file or missing/ambiguous channel (`DataLoadError`), invalid signal or labels (`InvalidSignalError`), impossible window/filter/model settings (`InvalidSettingError`), prediction before fitting (`NotFittedError`), training data without a class (`MissingClassError`), unknown record (`KeyError`). Demonstrated in notebook Section 9. **54 pytest tests** in `tests/`. |
| 5 | Meaningful data I/O | Reads CSV manifests and MATLAB `.mat` recordings (`data_io.py`). Writes CSV (`export_rows_csv`, `DataFrame.to_csv`), JSON (`save_json`), and PNG figures to `outputs/` |
| 6 | Two or more loops and two or more if statements | Loops: `while` in `VibrationRecord.iter_windows()`, `for` over records in `iter_feature_rows()`, over metrics in `compute_reference_limits()`, over loads in `cross_validate_by_load()`. Ifs: validation in `VibrationRecord.__init__`, `_select_channel()`, the gated type/diameter prediction in `FaultClassifier.predict()`, and the thresholds in `detect_fault()` and `StreamingMonitor.state` |
| 7 | Two or more mutable and two or more immutable types | Mutable: `list` (window rows, flags), `dict` (feature dictionaries, `BearingDataset._records`, `SAMPLING_RATES`), `set` (`record_ids`, `motor_loads`), `deque`. Immutable: `tuple` (`FAULT_TYPES`, `METRIC_NAMES`, `ENERGY_BANDS`, `TEST_LOADS`), `str` (record IDs, labels), numbers (`WINDOW_SIZE`, `SAFETY_MARGIN`, defect multipliers) |
| 8 | `__str__()` and one more operator overload | `__str__` in `VibrationRecord`, `BearingDataset`, `FaultClassifier`, `StreamingMonitor`; `__eq__` (`VibrationRecord`); `__add__`, `__len__`, `__contains__`, `__getitem__`, `__iter__` (`BearingDataset`); `__len__`, `__hash__`, `__repr__` (`VibrationRecord`) |
| 9 | Docstrings, headers, comments | Every module starts with a docstring header (purpose, course, author). Every class and function has a docstring directly below its definition. Comments explain units, the physics, and evaluation choices. |
| 10 | `__name__` | Every module has an `if __name__ == "__main__":` block (dataset summary, data audit, model run, demos) that does not run on import. See Step 7. |

### Part 2 (10 of the 10 components; at least 4 required)

| # | Component | Implementation |
| --- | --- | --- |
| 1 | Comprehension | List comprehensions in `select_core_rows()`, `BearingDataset.filter()`, `detect_fault()`; dictionary comprehensions in `calculate_metrics()`, `defect_frequencies()`, `band_energy_features()`; set comprehension in `BearingDataset.motor_loads` |
| 2 | Built-in modules | `pathlib`, `csv`, `json`, `collections`, `functools`, `time` |
| 3 | Generator | `VibrationRecord.iter_windows()` yields windows without building a list. `ml_model.iter_feature_rows()` and `StreamingMonitor.run()` are generators too. |
| 4 | Special functions | `zip()` pairs metric names with values (`calculate_metrics`); `lambda` sort key in `FaultClassifier.feature_importances()`; lambdas in the notebook's error-handling demo |
| 5 | Set operations | `BearingDataset.split_by_load()` checks `dev & test == ∅` and `dev \| test == all`; `__add__` refuses overlapping IDs; `test_loads - motor_loads` finds unknown loads; `FaultClassifier.fit()` finds missing classes with set difference |
| 6 | Recursion | Not used |
| 7 | Closure | `make_bandpass_filter()` designs the Butterworth coefficients once and returns `apply_filter`, which keeps them in its enclosing scope |
| 8 | Decorator | `@timed` in `ml_model.py` measures `build_feature_table()` and `train_and_evaluate()` |
| 9 | `getattr()` | `build_estimator()` picks the scikit-learn class with `getattr(sklearn.ensemble, model_name)`; `BearingDataset.filter()` reads record attributes with `getattr(record, key)` |
| 10 | Linear data structure | `collections.deque(maxlen=history)` is the queue in `StreamingMonitor`; NumPy arrays hold signals and spectra |

The four components we identify for grading are **#3 Generator, #5 Set operations, #7 Closure, and #10 Linear data structure (queue)**. Comprehension, built-in modules, special functions, the decorator, and `getattr()` are also included.

### Grading rubric checklist

| Rubric item | How it is addressed |
| --- | --- |
| Program correctness | The notebook runs top to bottom without errors. Results are validated on held-out motor loads. Edge cases are covered: the 48 kHz baselines, the two-test file `99.mat`, files without RPM, a value exactly on a limit, healthy predictions returning `n/a`. Invalid inputs raise clear exceptions (Section 9 of the notebook). |
| Part 1 / Part 2 | The tables above |
| Proper code structure | Main program in `main.ipynb`; one responsibility per module |
| Names and formatting | `snake_case` functions and variables, `PascalCase` classes, `UPPER_CASE` constants, PEP 8 layout |
| Docstrings and comments | Every module, class, and function |
| Logical flow | Data → records → features → Stage 1 → Stage 2 → diagnosis → exports. Shared code lives in one place, for example `iter_feature_rows()` is used for both training and diagnosis. |
| README and completeness | This file, `data/README.md`, `requirements.txt`, and all data committed |

---

## 6. Results

Results from a full run of `main.ipynb` (fixed random seed 42):

**Stage 1 (rules)** with limits learned on loads 0–2 and tested on 3 hp: recall 0.969, false-alarm rate 0.000, fault-type hint accuracy 0.602.

**Stage 2 (ML), leave-one-load-out:**

| Held-out load | Detection recall | False alarms | Type accuracy | Diameter accuracy | End-to-end | Recordings correct |
| --- | --- | --- | --- | --- | --- | --- |
| 0 hp | 1.000 | 0.000 | 0.969 | 0.992 | 0.965 | 10/10 |
| 1 hp | 1.000 | 0.000 | 1.000 | 0.983 | 0.984 | 10/10 |
| 2 hp | 1.000 | 0.000 | 1.000 | 0.973 | 0.976 | 10/10 |
| 3 hp | 1.000 | 0.000 | 0.977 | 0.998 | 0.979 | 10/10 |

**Interpretation and limitations.** Both detectors find faults on an unseen load without false alarms. The rules explain *why* a window is flagged, but a single envelope peak names the fault type correctly only about 60 % of the time; ball faults and the 0.014 in outer-race recordings have weak envelope peaks. The ML cascade combines all 16 features and diagnoses type and size reliably. CWRU has only four healthy recordings, and each fault was seeded once, so recordings at different loads share the same physical bearing. These scores are therefore optimistic for a new machine. Remaining-life prediction and field deployment are out of scope.

---

## 7. Data source

- **Dataset:** Case Western Reserve University Bearing Data Center, <https://engineering.case.edu/bearingdatacenter>. The pages used are the 12k Drive End Bearing Fault Data, the Normal Baseline Data, and Bearing Information. The 48k drive-end and 12k fan-end sets are included as optional extensions.
- **License / IP:** published openly by CWRU for research and education. The files are unmodified, and SHA-256 checksums are in each `manifest.csv`.
- **Synthetic data:** none. The project uses only real recordings. The unit tests generate small sine/noise test signals in code to check the math.
- Full details are in [`data/README.md`](data/README.md).
- Method references: SciPy documentation (`scipy.signal.hilbert`, `butter`, `resample_poly`); scikit-learn documentation (ensemble methods, preprocessing, model evaluation).

---

## 8. Group members and contributions

| Name | Email | Stevens ID |
| --- | --- | --- |
| Amir Khan | akhan40@stevens.edu | 20038622 |
| Shreyas Rajeev | srajeev@stevens.edu | 20040547 |

**Amir Khan** led the mechanical-engineering and signal-processing side:
- downloaded and documented the CWRU data (manifests, checksums, provenance);
- `data_io.py`: MATLAB loading and validation, channel selection for multi-test files, shaft-speed recovery, anti-alias resampling of the 48 kHz baselines, CSV/JSON export;
- `signal_analysis.py`: vibration metrics, FFT, band-pass filter, Hilbert envelope spectrum, bearing defect frequencies;
- `fault_detection.py`: healthy reference limits, rule-based detection and fault-type hints, the streaming monitor;
- tests for data loading, signal analysis, rule boundaries, and the real-data integration tests; `data/README.md`.

**Shreyas Rajeev** led the software design, machine-learning, and integration side:
- `errors.py` and `records.py`: exception hierarchy, `VibrationRecord` and `BearingDataset` classes with windowing, filtering, leakage-free splits, and operator overloads;
- `ml_model.py`: feature table, the three-stage `FaultClassifier`, held-out-load evaluation and cross-validation;
- `plots.py` and `main.ipynb`: all figures and the end-to-end notebook;
- tests for the classes and the ML cascade; `requirements.txt`, `pytest.ini`, and this README.

Both members reviewed each other's code, tested the setup on Windows and macOS, and prepared the video together.

---

## 9. Project video

**YouTube (Unlisted):** _add link here_

The 3–4 minute video contains a 1–2 minute pitch (problem, users, features, results) followed by a 2-minute live demonstration of `main.ipynb`.
