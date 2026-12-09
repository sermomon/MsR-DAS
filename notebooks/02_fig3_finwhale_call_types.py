#%%
"""
Experiment 1, Fig. 3: discrimination of fin whale type-A and type-B calls.

Reproduces Fig. 3 of Morell-Monzó et al. (2026). Nine one-minute C1 recordings
(2021-11-04 01:55–02:02 UTC, plus 02:24 UTC) are shown as RGB composites with
R: 20–28 Hz (type-A), G: 16–20 Hz (type-B) and B: 3–15 Hz (low-frequency
background). Band energies are normalised with p = 95 (Eqs. 2–4). The panels are
cropped to 20–60 km and 0–60 s.

Input files: download them with 00_download_data.py.
Output: results/exp1_fig3/fig3.pdf and fig3.png.
"""

import os
import sys
import math
from datetime import datetime

import matplotlib.pyplot as plt

import config
sys.path.insert(0, config.REPO_DIR)

from src.data_io import c1_filename, load_das_file
from src.processing import multispectral_composite
from src.utils import filename_to_date
from figure_helpers import crop_time, distance_slice, rgb_legend, save_figure

#%% Parameters

EXPERIMENT = "exp1_fig3"

# INPUTS
FILE_TIMES = [datetime(2021, 11, 4, 1, m, 2) for m in range(55, 60)] + \
             [datetime(2021, 11, 4, 2, m, 2) for m in range(0, 3)] + \
             [datetime(2021, 11, 4, 2, 24, 2)]
FILES = [os.path.join(config.RAW_DIR, c1_filename(t)) for t in FILE_TIMES]

# OUTPUTS
OUTPUT_DIR = os.path.join(config.RESULTS_DIR, EXPERIMENT)

# CONFIG
RGB_BANDS = [[20, 28], [16, 20], [3, 15]]
FILTER_ORDER = 5
PERC = 95
T_MIN, T_MAX = 0, 60
D_MIN, D_MAX = 20e3, 60e3
CHANNEL_STRIDE = 1
N_COLS = 3
LABEL_SIZE = 15
TICK_SIZE = 14
TITLE_SIZE = 14
LEGEND_SIZE = 12

#%% Composite of one file


def process_file(filepath):
    """
    Load one file and return its cropped RGB composite.

    Parameters
    ----------
    filepath : str
        Path to the HDF5 file.

    Returns
    -------
    tuple
        RGB composite (n_channels, n_samples, 3), time axis [s], distance axis [m].
    """
    tr, time, dist, fs, _ = load_das_file(filepath, channel_stride=CHANNEL_STRIDE)
    d_slice = distance_slice(dist, D_MIN, D_MAX)
    rgb = multispectral_composite(tr[d_slice], fs, RGB_BANDS, order=FILTER_ORDER, perc=PERC)
    rgb, time_c = crop_time(rgb, time, T_MIN, T_MAX)
    return rgb, time_c, dist[d_slice]


#%% Plot all files

n_files = len(FILES)
n_cols = min(N_COLS, n_files)
n_rows = math.ceil(n_files / n_cols)
fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5.5 * n_rows), squeeze=False)

for idx, filepath in enumerate(FILES):
    row, col = divmod(idx, n_cols)
    ax = axes[row][col]
    print(f"[{idx + 1}/{n_files}] {os.path.basename(filepath)}")

    rgb, time_c, dist_c = process_file(filepath)
    ax.imshow(rgb, aspect="auto", origin="lower",
              extent=[time_c[0], time_c[-1], dist_c[0] / 1e3, dist_c[-1] / 1e3])
    ax.set_title(filename_to_date(filepath), fontsize=TITLE_SIZE, pad=6)
    ax.tick_params(axis="both", which="major", labelsize=TICK_SIZE)
    if col == 0:
        ax.set_ylabel("Distance [km]", fontsize=LABEL_SIZE)
    if row == n_rows - 1:
        ax.set_xlabel("Time [s]", fontsize=LABEL_SIZE)
    if idx == n_files - 1:
        ax.legend(handles=rgb_legend(RGB_BANDS), loc="lower right", framealpha=0.7, fontsize=LEGEND_SIZE)

for empty in range(n_files, n_rows * n_cols):
    axes[empty // n_cols][empty % n_cols].set_visible(False)

fig.tight_layout()

#%% Save

save_figure(fig, OUTPUT_DIR, "fig3", dpi=300)
plt.show()
