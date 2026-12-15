# Bearing Fault Detection and Diagnosis Using Vibration Signals

**AAI/CPE/EE 551 · Fall 2026 · Amir Khan and Shreyas Rajeev**

A damaged bearing can produce a small impact every time a rolling element passes over the defect. Those impacts repeat, but they can be hard to spot in raw vibration data. This project turns accelerometer recordings into plots and fault predictions that maintenance technicians and engineering students can inspect.

**See it in the notebook.** In Section 3, select the **0.007-inch outer-race fault at 1 HP** and click **Plot recording**. The measured envelope spectrum peaks near **106 Hz**, the expected rate at which rolling elements pass over the outer-race defect. The notebook also shows a healthy recording at the same load for comparison.

[Run the notebook](#run-the-notebook) · [Results](#results) · [Course requirements](#course-requirements) · [Project video](#project-video)

## What the program does

The notebook reads drive-end acceleration from Case Western Reserve University (CWRU) bearing recordings and uses recorded or nominal shaft speed. It brings the signals to a common sampling rate, divides them into short windows, and measures vibration strength, impulsiveness, and peaks near expected fault frequencies.

Two methods use those measurements:

- **Classical detection.** The program sets limits using healthy development recordings. If any monitored measurement exceeds its limit, the program flags the window and reports which measurement triggered the flag. A strong envelope peak can also suggest a fault type.
- **Machine learning.** A random forest predicts healthy or faulty. For windows predicted faulty, two more models predict the fault type and one of three diameter categories. The notebook combines votes across windows to display a diagnosis for the recording.

The notebook also replays windows through a rolling alarm monitor and exports its plots, measurements, and predictions to the generated output directory.

## Run the notebook

Install **Python 3.12** and **Git**, then clone the repository:

~~~bash
git clone https://github.com/Shreyas099/Bearing-Fault-Detection-and-Diagnosis-Using-Vibration-Signals.git
cd Bearing-Fault-Detection-and-Diagnosis-Using-Vibration-Signals
~~~

The recordings are included in the repository. Run the commands below from the folder containing main.ipynb.

**Windows PowerShell**

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m notebook main.ipynb
~~~

**macOS**

~~~bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m notebook main.ipynb
~~~

1. In Jupyter, select **Python 3 (ipykernel)** from the project environment and choose **Kernel → Restart Kernel and Run All Cells**.
2. In **Section 3**, choose **Outer-race fault (6 o’clock) | 0.007 in | 1 HP** from the dropdown and click **Plot recording**. Compare the spectra of the faulty and healthy recordings at the same load.
3. In **Section 7**, choose **Ball fault | 0.014 in | 3 HP** and click **Run diagnosis**. Compare the prediction with the known label. Then choose **Healthy | 3 HP** and run it again. The diagnosis dropdown lists only the held-out recordings.

The dropdowns and buttons require a live Jupyter kernel. If the notebook can’t find the recordings, launch Jupyter from the repository root. If imports fail or the controls do not appear, check that the kernel uses the virtual environment and that its dependencies are installed.

## Results

The main evaluation develops the detectors using recordings at **0–2 HP** and tests them at **3 HP**. All windows from a recording stay together. The notebook also evaluates the ML pipeline four times, holding out a different motor load each time.

| Held-out 3 HP result | Classical rules | Machine learning |
|---|---:|---:|
| Faulty windows detected | 96.9% | 100% |
| Healthy windows flagged | 0 observed | 0 observed |
| Fault-type identification | 60.2% type-hint accuracy | 97.7% on known-fault windows |
| Diameter category on known-fault windows | — | 99.8% |
| All applicable outputs correct per window | — | 97.9% |

The rules can tell the user why a window was flagged. The ML model combines several signal measurements and offers more detailed fault labels. Its type and diameter scores in the table use windows with known faults. The end-to-end score also accounts for healthy/faulty detection.

**Scope.** The core study contains **40 laboratory recordings**, including four healthy recordings. The same physical bearings can appear at different motor loads, so the evaluation measures performance on held-out loads within this experiment. Testing on different bearings or machines would require additional data. The model predicts one of three seeded diameter categories (**0.007, 0.014, or 0.021 inches**).

## Project structure

| File or directory | Role |
|---|---|
| main.ipynb | Runs the analysis, evaluation, and demo |
| data_io.py | Reads MATLAB recordings and manifests, resamples signals, and exports results |
| records.py | Defines recording and dataset classes, windowing, and test splits |
| signal_analysis.py | Computes vibration measurements, FFTs, envelope spectra, and expected defect frequencies |
| fault_detection.py | Sets healthy limits, flags faults, and runs the rolling alarm monitor |
| ml_model.py | Builds feature tables, trains the classifiers, and evaluates predictions |
| plots.py and errors.py | Produce figures and define readable project errors |
| tests/ | Contains 54 tests, including integration tests on CWRU recordings |
| data/ and outputs/ | Hold the source recordings and the results generated by the notebook |

The project uses **NumPy**, **SciPy**, **pandas**, **Matplotlib**, and **scikit-learn** for analysis and modeling. It uses **Jupyter** and **ipykernel** for the notebook, **ipywidgets** for the recording controls, and **pytest** for testing. Versions are pinned in [requirements.txt](requirements.txt).

## Data source

The recordings come from the CWRU Bearing Data Center. The core analysis uses the **12 kHz drive-end fault recordings** and the **normal baselines**, which the loader resamples to 12 kHz. The repository also includes the 48 kHz drive-end and 12 kHz fan-end datasets for optional exploration. [CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter/download-data-file)

Source links, file manifests, SHA-256 checksums, and bearing information are in the data documentation. The reported project results use measured recordings. Some unit tests generate simple signals with known answers to verify the calculations. [Data documentation](data/README.md)

## Course requirements

The project addresses an engineering problem using public experimental data, a Jupyter notebook, and reusable Python modules. The setup commands cover Windows and macOS. The repository includes the data, tests, contribution history, and unlisted video link.

### Part 1

| Requirement | Where to see it |
|---|---|
| **1. Related classes** | BearingDataset contains VibrationRecord objects. Both are used in main.ipynb. |
| **2. Meaningful functions** | calculate_metrics() computes vibration measurements. detect_fault() applies the healthy reference limits. |
| **3. Advanced libraries** | SciPy loads and filters signals, NumPy computes numerical features, and scikit-learn fits the models. |
| **4. Exceptions and tests** | Notebook Section 9 demonstrates missing files, invalid signals, and prediction before fitting. The tests check signal calculations, input validation, and real-data integration. |
| **5. Data I/O** | data_io.py reads MATLAB and CSV data and writes CSV and JSON results. |
| **6. Loops and conditionals** | iter_windows() loops through signal segments, and compute_reference_limits() loops over features. detect_fault() and FaultClassifier.predict() branch based on detection results. |
| **7. Mutable and immutable types** | Feature dictionaries and flag lists are mutable. Record IDs and window settings use strings, numbers, and tuples. |
| **8. Special methods** | VibrationRecord implements __str__() and __eq__(). BearingDataset implements __len__() and __getitem__(). |
| **9. Documentation** | Module headers describe their responsibilities. Docstrings and comments explain functions, units, and evaluation choices. |
| **10. Module entry points** | Modules such as data_io.py use an if __name__ == "__main__": guard to run a standalone check. |

### Part 2

| Component identified for grading | Where to see it |
|---|---|
| **Generator** | VibrationRecord.iter_windows() yields one window at a time. |
| **Set operations** | BearingDataset.split_by_load() checks that development and test recording IDs are disjoint. |
| **Closure** | make_bandpass_filter() returns a function that reuses the filter coefficients it computed. |
| **Linear data structure** | StreamingMonitor uses a fixed-length deque to track the most recent window decisions. |

The grading rubric is supported by the executable notebook, the reproducible setup, the held-out-load evaluation, and tests covering known signals, threshold boundaries, data loading, and the complete pipeline on real recordings.

## Team contributions

| Member | Stevens email | Stevens ID | Project responsibilities |
|---|---|---|---|
| Amir Khan | akhan40@stevens.edu | 20038622 | Dataset preparation and provenance, mechanical interpretation of vibration signals, and validation of data-loading and classical-detection behavior. |
| Shreyas Rajeev | srajeev@stevens.edu | 20040547 | Record and dataset classes, ML classifiers and evaluation, plots, notebook integration, and preparation of shared code and tests. |

The course requires at least five meaningful commits per member. [GitHub commit history](https://github.com/Shreyas099/Bearing-Fault-Detection-and-Diagnosis-Using-Vibration-Signals/commits/main/)

## Project video

The live demo shows a measured outer-race fault, explains the healthy reference limit, and runs the notebook on a selected recording. [Watch Bearing Fault Demo on YouTube (unlisted)](https://youtu.be/F1YPjUzXZ2k)
