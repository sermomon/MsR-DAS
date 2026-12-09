#%%
"""
Experiment 1, Figs. 4 and 5: blue whale calls overlaid by fin whale 20 Hz notes.

Reproduces Figs. 4 and 5 of Morell-Monzó et al. (2026). Both recordings are from
2021-11-02 and contain a blue whale call whose nearest source is about 38 km
along the cable.

- Fig. 4 (10:36:14 UTC, type-A blue whale call): strain filtered in 16–28 Hz and
  an RGB composite with R: 16–28 Hz, G: 40–60 Hz, B: 10–16 Hz.
- Fig. 5 (10:33:14 UTC, type-B blue whale call): strain filtered in 12–28 Hz and
  two RGB composites. The first separates species (R: 16–28 Hz, G: 40–60 Hz,
  B: 12–16 Hz). The second assigns the first three harmonics of the call to the
  colour channels (R: 12–18 Hz, G: 26–32 Hz, B: 40–48 Hz).

All colour scales use p = 95. These recordings predate the C1 session covered by
00_download_data.py, so FILE_FIG4 and FILE_FIG5 must be set to the local paths
of the two files from the same public dataset (Wilcock, 2023).

Output: results/exp1_fig4_fig5/fig4 and fig5 (PDF and PNG).
"""

import os
import sys

import matplotlib.pyplot as plt

import config
sys.path.insert(0, config.REPO_DIR)

from src.data_io import load_das_file
from src.processing import spectral_decomposition, multispectral_composite
from figure_helpers import crop_time, distance_slice, plot_strain_and_composites, save_figure

#%% Parameters

EXPERIMENT = "exp1_fig4_fig5"

# INPUTS
FILE_FIG4 = None
FILE_FIG5 = None

# OUTPUTS
OUTPUT_DIR = os.path.join(config.RESULTS_DIR, EXPERIMENT)

# CONFIG
INTERROGATOR = "optasense"
FIG4_STRAIN_BAND = [16, 28]
FIG4_RGB_BANDS = [[16, 28], [40, 60], [10, 16]]
FIG5_STRAIN_BAND = [12, 28]
FIG5_RGB_BANDS = [[[16, 28], [40, 60], [12, 16]], [[12, 18], [26, 32], [40, 48]]]
FILTER_ORDER = 5
PERC = 95
T_MIN, T_MAX = 0, 60
D_MIN, D_MAX = None, None
CHANNEL_STRIDE = 1

#%% Helper


def strain_and_composites(filepath, strain_band, rgb_bands_list):
    """
    Compute the filtered strain and one RGB composite per band set.

    Parameters
    ----------
    filepath : str
        Path to the HDF5 file.
    strain_band : [f_low, f_high]
        Band for the single-band waterfall [Hz].
    rgb_bands_list : list of list of [f_low, f_high]
        One R, G, B band set per composite [Hz].

    Returns
    -------
    tuple
        Strain (n_channels, n_samples), list of RGB composites, time axis [s],
        distance axis [m].
    """
    if filepath is None or not os.path.isfile(filepath):
        raise FileNotFoundError(f"Set the path to the input file at the top of the script (got {filepath}).")

    tr, time, dist, fs, _ = load_das_file(filepath, interrogator=INTERROGATOR, channel_stride=CHANNEL_STRIDE)
    d_slice = distance_slice(dist, D_MIN, D_MAX)
    tr, dist = tr[d_slice], dist[d_slice]

    strain = spectral_decomposition(tr, fs, [strain_band], order=FILTER_ORDER)[0]
    strain, time_c = crop_time(strain, time, T_MIN, T_MAX)
    composites = []
    for bands in rgb_bands_list:
        rgb = multispectral_composite(tr, fs, bands, order=FILTER_ORDER, perc=PERC)
        composites.append(crop_time(rgb, time, T_MIN, T_MAX)[0])
    return strain, composites, time_c, dist


#%% Fig. 4

strain, composites, time_c, dist_c = strain_and_composites(FILE_FIG4, FIG4_STRAIN_BAND, [FIG4_RGB_BANDS])
fig4 = plot_strain_and_composites(strain, FIG4_STRAIN_BAND, composites, [FIG4_RGB_BANDS],
                                  time_c, dist_c, perc=PERC)
save_figure(fig4, OUTPUT_DIR, "fig4")
plt.show()

#%% Fig. 5

strain, composites, time_c, dist_c = strain_and_composites(FILE_FIG5, FIG5_STRAIN_BAND, FIG5_RGB_BANDS)
fig5 = plot_strain_and_composites(strain, FIG5_STRAIN_BAND, composites, FIG5_RGB_BANDS,
                                  time_c, dist_c, perc=PERC)
save_figure(fig5, OUTPUT_DIR, "fig5")
plt.show()
