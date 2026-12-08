# CWRU 48k Drive End Bearing Fault Data

Source: https://engineering.case.edu/bearingdatacenter/48k-drive-end-bearing-fault-data

This folder contains all 52 MATLAB `.mat` files linked in the source page's data table. Files retain their original numbered filenames and downloaded contents.

`manifest.csv` maps each filename to its source label, fault type, fault diameter (inches), motor load (HP), outer-race clock position when applicable, download URL, file size, SHA-256 checksum, and UTC download time. `source_page.html` records the page used to discover the links.

The source table marks some fault/load/position combinations as unavailable; those have no download links. Other Bearing Data Center categories, including normal baseline data, are on separate pages and are outside this download.

Each download was checked for a MATLAB 5.0 file header. SHA-256 values record the local files for subsequent integrity checks; the source page does not provide reference checksums.

To repeat the download from PowerShell, run `& './download.ps1'` from this folder. This replaces the local data files and manifest with fresh downloads.

