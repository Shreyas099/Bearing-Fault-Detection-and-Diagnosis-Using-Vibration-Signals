# CWRU Normal Baseline Data

Source: https://engineering.case.edu/bearingdatacenter/normal-baseline-data

This folder contains all four MATLAB `.mat` files linked on the source page, retaining their original filenames and downloaded contents.

| File | Source label | Motor load (HP) | Approx. motor speed (rpm) |
| --- | --- | --- | --- |
| 97.mat | Normal_0 | 0 | 1797 |
| 98.mat | Normal_1 | 1 | 1772 |
| 99.mat | Normal_2 | 2 | 1750 |
| 100.mat | Normal_3 | 3 | 1730 |

`manifest.csv` records dataset labels, motor loads, source URLs, file sizes, local SHA-256 checksums, and UTC download times. Fault type is `normal`; fault diameter and outer-race position are blank. `source_page.html` preserves the page used to discover the links.

Each download was checked for a MATLAB 5.0 file header. SHA-256 values record the local files for subsequent integrity checks; the source page does not provide reference checksums.

To repeat the download from PowerShell, run `& './download.ps1'` from this folder. This replaces local data files and the manifest with fresh downloads.
