# Data Sources

All vibration data come from the **Case Western Reserve University (CWRU) Bearing Data Center**:
<https://engineering.case.edu/bearingdatacenter>. CWRU publishes the data openly for research and teaching, and it is one of the most widely cited public benchmarks for bearing diagnostics. The files were downloaded unchanged on 25 October 2026 and their SHA-256 checksums are stored in each folder's `manifest.csv`.

**No data in this project was created synthetically or by AI.** (The unit tests build small synthetic sine/noise signals in code to check the calculations; those are not part of the dataset.)

## Test rig

A 2 hp Reliance Electric motor drives a shaft supported by SKF 6205-2RS JEM deep-groove ball bearings. Single-point faults of 0.007, 0.014, 0.021, and 0.028 in diameter were seeded by electro-discharge machining on the inner race, outer race, or a ball. Accelerometers on the motor housing record vibration while the motor runs at 0, 1, 2, and 3 hp (about 1797 to 1730 rpm).

## Folders

| Folder | Files | Sampling rate | Used in the core study |
| --- | --- | --- | --- |
| `cwru_normal_baseline/` | 4 | 48 kHz (resampled to 12 kHz) | Yes, all 4 |
| `cwru_12k_drive_end/` | 60 | 12 kHz | Yes: inner race, ball, and 6:00 outer race at 0.007/0.014/0.021 in (36 files) |
| `cwru_48k_drive_end/` | 52 | 48 kHz | No (optional extension) |
| `cwru_12k_fan_end/` | 45 | 12 kHz | No (optional extension) |

The core study therefore has **40 recordings**: 4 healthy and 36 faulty (3 fault types x 3 diameters x 4 motor loads). The 0.028 in faults and the 3:00 and 12:00 outer-race positions are left out so that every class has the same four loads.

## Bearing defect frequencies

From the CWRU "Bearing Information" page, as multiples of the shaft frequency `fr = rpm / 60`:

| Frequency | Multiple of `fr` | At 1797 rpm |
| --- | --- | --- |
| BPFI (inner race) | 5.4152 | 162.2 Hz |
| BPFO (outer race) | 3.5848 | 107.4 Hz |
| BSF (ball spin) | 2.3357 | 70.0 Hz |
| FTF (cage) | 0.39828 | 11.9 Hz |

## Re-downloading

The `.mat` files are committed to this repository, so **graders do not need to download anything**. Each folder's `download.ps1` (Windows PowerShell) only repeats the original download.

## Citation

Case Western Reserve University Bearing Data Center. *Download a Data File*, *Apparatus & Procedures*, and *Bearing Information*. <https://engineering.case.edu/bearingdatacenter>. Accessed 24-25 October 2026.
