#%%
"""
Experiment 1, Fig. 2: single-band strain waterfall versus multispectral composite.

Reproduces Fig. 2 of Morell-Monzó et al. (2026). A 60 s C1 recording from
2021-11-04 19:30:02 UTC is shown in two ways:

- Left: strain band-pass filtered in 16–28 Hz (5th-order zero-phase Butterworth),
  with the colour scale clipped at the 95th percentile of |strain|.
- Right: RGB composite of the normalised band energies (Eqs. 2–4) with
  R: 16–28 Hz, G: 30–40 Hz and B: 40–60 Hz, normalised with p = 95.

The whole fibre is loaded. This needs several GB of RAM; CHANNEL_STRIDE can be
increased to reduce memory use at the cost of spatial resolution.

Input file: download it with 00_download_data.py.
Output: results/exp1_fig2/fig2.pdf and fig2.png.
"""

import os
import sys
from datetime import datetime

import matplotlib.pyplot as plt

import config
sys.path.insert(0, config.REPO_DIR)

from src.data_io import c1_filename, load_das_file
from src.processing import spectral_decomposition, multispectral_composite
from figure_helpers import crop_time, distance_slice, plot_strain_and_composites, save_figure

#%% Parameters

EXPERIMENT = "exp1_fig2"

# INPUTS
FILEPATH = os.path.join(config.RAW_DIR, c1_filename(datetime(2021, 11, 4, 19, 30, 2)))

# OUTPUTS
OUTPUT_DIR = os.path.join(config.RESULTS_DIR, EXPERIMENT)

# CONFIG
STRAIN_BAND = [16, 28]
RGB_BANDS = [[16, 28], [30, 40], [40, 60]]
FILTER_ORDER = 5
PERC = 95
T_MIN, T_MAX = 0, 60
D_MIN, D_MAX = None, None
CHANNEL_STRIDE = 1

#%% Load data

tr, time, dist, fs, begin_time = load_das_file(FILEPATH, channel_stride=CHANNEL_STRIDE)
d_slice = distance_slice(dist, D_MIN, D_MAX)
tr, dist = tr[d_slice], dist[d_slice]
print(f"Loaded {os.path.basename(FILEPATH)}: shape {tr.shape}, fs = {fs} Hz")

#%% Single-band strain and multispectral composite

strain = spectral_decomposition(tr, fs, [STRAIN_BAND], order=FILTER_ORDER)[0]
rgb = multispectral_composite(tr, fs, RGB_BANDS, order=FILTER_ORDER, perc=PERC)
del tr

strain, time_c = crop_time(strain, time, T_MIN, T_MAX)
rgb, _ = crop_time(rgb, time, T_MIN, T_MAX)

#%% Plot and save

fig = plot_strain_and_composites(strain, STRAIN_BAND, [rgb], [RGB_BANDS], time_c, dist,
                                 perc=PERC, figsize=(16, 8.2))
save_figure(fig, OUTPUT_DIR, "fig2")
plt.show()
