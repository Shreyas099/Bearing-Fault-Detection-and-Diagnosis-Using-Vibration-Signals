# CWRU Normal Baseline Data

Source: https://engineering.case.edu/bearingdatacenter/normal-baseline-data

This folder contains all four MATLAB `.mat` files linked on the source page, retaining their original filenames and downloaded contents.

| File | Source label | Motor load (HP) | Approx. motor speed (rpm) |
| --- | --- | --- | --- |
| 97.mat | Normal_0 | 0 | 1797 |
| 98.mat | Normal_1 | 1 | 1772 |
| 99.mat | Normal_2 | 2 | 1750 |
| 100.mat | Normal_3 | 3 | 1730 |

`manifest.csv` records dataset labels, motor loads, source URLs, file sizes, local SHA-256 checksums, and UTC download times. Fault type is `normal`; fault diameter and outer-race position are blank.

Each download was checked for a MATLAB 5.0 file header. SHA-256 values record the local files for subsequent integrity checks; the source page does not provide reference checksums.

To repeat the download from PowerShell, run `& './download.ps1'` from this folder. This replaces local data files and the manifest with fresh downloads.

## Notes for the analysis

- **Sampling rate:** these baselines were recorded at **48 kHz**, not 12 kHz. Their sample counts and file sizes match the 48k drive-end fault files (for example, `97.mat` and the 48k file `109.mat` are both 3,903,344 bytes), and their spectra line up with the 48k data. `data_io.load_core_recording()` resamples them to 12 kHz with an anti-aliasing polyphase filter.
- **`99.mat` holds two tests:** it contains `X098_*` and `X099_*` variables. The loader uses the variable whose number matches the filename (`X099_DE_time`).
- **Shaft speed:** only `97.mat` and `100.mat` store an `RPM` variable. For `98.mat` and `99.mat` the nominal speeds in the table above are used.
