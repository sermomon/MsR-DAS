#%%
"""
Download the OOI RAPID DAS files used in the article.

All files come from the C1 configuration of the North cable (OptaSense, 200 Hz,
gauge length 50 m, 2 m channel spacing) of the public dataset by Wilcock (2023),
https://doi.org/10.58046/5J60-FJ89. Files are one minute long and are named after
their start time in UTC.

Two groups of files can be downloaded:

- Figure files: the single files used in Figs. 2, 3 and 6 (10 files; the Fig. 6
  recording is also one of the Fig. 3 panels).
- Experiment 3 files: the C1 subset from 2021-11-03 22:08:02 to 2021-11-05
  14:06:02 UTC, one file per minute (about 2400 files). This subset is very large;
  check the free disk space at RAW_DIR before enabling it.

Figs. 4 and 5 use recordings from 2021-11-02, before the C1 session started, so
they are not covered by this script (see 03_fig4_fig5_bluewhale.py).

Files already present are skipped, so the script can be re-run to resume an
interrupted download. Files that could not be downloaded (missing on the server
or network errors) are listed in missing_files.txt inside RAW_DIR.
"""

import os
import sys
from datetime import datetime

import requests

import config
sys.path.insert(0, config.REPO_DIR)

from src.data_io import OOI_C1_URL, c1_filename, c1_filenames
from src.download_url_file import download_url_file

#%% Parameters

# INPUTS
FIG2_TIME = datetime(2021, 11, 4, 19, 30, 2)
FIG3_TIMES = [datetime(2021, 11, 4, 1, m, 2) for m in range(55, 60)] + \
             [datetime(2021, 11, 4, 2, m, 2) for m in range(0, 3)] + \
             [datetime(2021, 11, 4, 2, 24, 2)]
FIG6_TIME = datetime(2021, 11, 4, 2, 0, 2)
EXP3_FIRST = datetime(2021, 11, 3, 22, 8, 2)
EXP3_LAST = datetime(2021, 11, 5, 14, 6, 2)

# OUTPUTS
RAW_DIR = config.RAW_DIR
MISSING_LOG = os.path.join(RAW_DIR, "missing_files.txt")

# CONFIG
DOWNLOAD_FIGURE_FILES = True
DOWNLOAD_EXP3_FILES = False

#%% Build the file list

figure_files = sorted({c1_filename(t) for t in [FIG2_TIME, FIG6_TIME] + FIG3_TIMES})
exp3_files = c1_filenames(EXP3_FIRST, EXP3_LAST)

to_download = []
if DOWNLOAD_FIGURE_FILES:
    to_download += figure_files
if DOWNLOAD_EXP3_FILES:
    to_download += [f for f in exp3_files if f not in to_download]

print(f"Figure files: {len(figure_files)}")
print(f"Experiment 3 files (expected, one per minute): {len(exp3_files)}")
print(f"Files to download: {len(to_download)}")
print(f"Destination: {RAW_DIR}")

#%% Download

os.makedirs(RAW_DIR, exist_ok=True)
missing = []

for i, name in enumerate(to_download, 1):
    print(f"[{i}/{len(to_download)}] {name}")
    try:
        download_url_file(OOI_C1_URL + name, RAW_DIR)
    except requests.RequestException as err:
        print(f"  Download failed: {err}")
        missing.append(name)

with open(MISSING_LOG, "w") as f:
    f.write("\n".join(missing))

print(f"\nDone. Missing files: {len(missing)} (listed in {MISSING_LOG})")
