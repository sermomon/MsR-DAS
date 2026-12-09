#%%
"""
Experiment 2, Fig. 6: unsupervised pixel-wise clustering with k-means.

Reproduces Fig. 6 of Morell-Monzó et al. (2026). The C1 recording from
2021-11-04 02:00:02 UTC is converted into a three-band multispectral composite
(R: 16–28 Hz, G: 30–40 Hz, B: 40–60 Hz, normalised with p = 95, Eqs. 2–4) and
cropped to 20–60 km and 0–60 s. Each pixel is a three-dimensional feature vector
of normalised band energies. k-means (scikit-learn) groups the pixels into four
clusters with no spatial regularisation.

Clusters are relabelled by ascending red-channel centroid, so the labels are
independent of the k-means initialisation order. With four clusters, D has the
lowest red centroid and A the highest (A: fin whale notes, B: structured
broadband noise, C and D: diffuse background, as interpreted in the article).

One channel out of every CHANNEL_STRIDE is used to keep the number of pixels
manageable for k-means.

Input file: download it with 00_download_data.py.
Outputs in results/exp2_fig6/: fig6 (PDF and PNG) and cluster_summary.csv with
the centroids and the percentage of pixels per cluster.
"""

import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from mpl_toolkits.axes_grid1 import make_axes_locatable
from sklearn.cluster import KMeans

import config
sys.path.insert(0, config.REPO_DIR)

from src.data_io import c1_filename, load_das_file
from src.processing import multispectral_composite
from src.utils import filename_to_date
from figure_helpers import crop_time, distance_slice, rgb_legend, save_figure

#%% Parameters

EXPERIMENT = "exp2_fig6"

# INPUTS
FILEPATH = os.path.join(config.RAW_DIR, c1_filename(datetime(2021, 11, 4, 2, 0, 2)))

# OUTPUTS
OUTPUT_DIR = os.path.join(config.RESULTS_DIR, EXPERIMENT)
SUMMARY_CSV = os.path.join(OUTPUT_DIR, "cluster_summary.csv")

# CONFIG
RGB_BANDS = [[16, 28], [30, 40], [40, 60]]
FILTER_ORDER = 5
PERC = 95
T_MIN, T_MAX = 0, 60
D_MIN, D_MAX = 20e3, 60e3
CHANNEL_STRIDE = 3
N_CLUSTERS = 4
KMEANS_SEED = 42
CLUSTER_NAMES = ["D", "C", "B", "A"]
CLUSTER_COLORS = ["#ffffff", "#1e1e1e", "#0717f7", "#EE0808"]
LABEL_SIZE = 18
TICK_SIZE = 16
TITLE_SIZE = 17
LEGEND_SIZE = 15

#%% Load data and build the composite

tr, time, dist, fs, _ = load_das_file(FILEPATH, channel_stride=CHANNEL_STRIDE)
d_slice = distance_slice(dist, D_MIN, D_MAX)
rgb = multispectral_composite(tr[d_slice], fs, RGB_BANDS, order=FILTER_ORDER, perc=PERC)
dist_c = dist[d_slice]
del tr
rgb, time_c = crop_time(rgb, time, T_MIN, T_MAX)
print(f"Composite shape: {rgb.shape}")

#%% k-means segmentation

n_dist, n_time, n_bands = rgb.shape
X = rgb.reshape(-1, n_bands)
print(f"Fitting k-means with {N_CLUSTERS} clusters on {X.shape[0]} pixels")
km = KMeans(n_clusters=N_CLUSTERS, random_state=KMEANS_SEED, n_init="auto")
raw_labels = km.fit_predict(X)

order = np.argsort(km.cluster_centers_[:, 0])
remap = np.empty_like(order)
remap[order] = np.arange(N_CLUSTERS)
labels = remap[raw_labels]
centers = km.cluster_centers_[order]

mask = labels.reshape(n_dist, n_time)
pixel_counts = np.bincount(labels, minlength=N_CLUSTERS)
pixel_pct = pixel_counts / pixel_counts.sum() * 100

summary = pd.DataFrame({
    "cluster": CLUSTER_NAMES[:N_CLUSTERS],
    "center_R": centers[:, 0],
    "center_G": centers[:, 1],
    "center_B": centers[:, 2],
    "n_pixels": pixel_counts,
    "pct_pixels": pixel_pct,
})
os.makedirs(OUTPUT_DIR, exist_ok=True)
summary.to_csv(SUMMARY_CSV, index=False)
print(summary.to_string(index=False))

#%% Plot

cmap_seg = mcolors.ListedColormap(CLUSTER_COLORS[:N_CLUSTERS])
extent = [time_c[0], time_c[-1], dist_c[0] / 1e3, dist_c[-1] / 1e3]

fig = plt.figure(figsize=(18, 7))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.35], wspace=0.08)
ax_rgb = fig.add_subplot(gs[0])
ax_seg = fig.add_subplot(gs[1], sharey=ax_rgb)
ax_bar = fig.add_subplot(gs[2])

ax_rgb.imshow(rgb, aspect="auto", origin="lower", extent=extent)
ax_rgb.set_title(filename_to_date(FILEPATH), fontsize=TITLE_SIZE, pad=8)
ax_rgb.set_xlabel("Time [s]", fontsize=LABEL_SIZE)
ax_rgb.set_ylabel("Distance [km]", fontsize=LABEL_SIZE)
ax_rgb.tick_params(axis="both", labelsize=TICK_SIZE)
ax_rgb.legend(handles=rgb_legend(RGB_BANDS), loc="lower right", framealpha=0.7, fontsize=LEGEND_SIZE)

ax_seg.imshow(mask, aspect="auto", origin="lower", extent=extent, cmap=cmap_seg,
              vmin=-0.5, vmax=N_CLUSTERS - 0.5, interpolation="nearest")
ax_seg.set_xlabel("Time [s]", fontsize=LABEL_SIZE)
ax_seg.tick_params(axis="both", labelsize=TICK_SIZE)
plt.setp(ax_seg.get_yticklabels(), visible=False)

norm_seg = mcolors.BoundaryNorm(boundaries=np.arange(-0.5, N_CLUSTERS), ncolors=N_CLUSTERS)
sm = plt.cm.ScalarMappable(cmap=cmap_seg, norm=norm_seg)
sm.set_array([])
cax = make_axes_locatable(ax_seg).append_axes("right", size="5%", pad=0.06)
cbar = fig.colorbar(sm, cax=cax, ticks=[])
cbar.ax.hlines(np.arange(0.5, N_CLUSTERS - 0.5), 0, 1, colors="white", linewidths=1.5,
               transform=cbar.ax.transData)

y_pos = np.arange(N_CLUSTERS)
bars = ax_bar.barh(y_pos, pixel_pct, color=CLUSTER_COLORS[:N_CLUSTERS],
                   edgecolor="black", linewidth=0.8, height=0.6)
for bar, pct in zip(bars, pixel_pct):
    ax_bar.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2, f"{pct:.1f}%",
                va="center", ha="left", fontsize=LEGEND_SIZE - 1, color="black")
ax_bar.set_yticks(y_pos)
ax_bar.set_yticklabels(CLUSTER_NAMES[:N_CLUSTERS], fontsize=LEGEND_SIZE)
ax_bar.set_xlabel("Pixels [%]", fontsize=LABEL_SIZE)
ax_bar.tick_params(axis="x", labelsize=TICK_SIZE)
ax_bar.set_xlim(0, pixel_pct.max() * 1.25)
ax_bar.spines[["top", "right"]].set_visible(False)

fig.tight_layout(pad=1.0)

#%% Save

save_figure(fig, OUTPUT_DIR, "fig6")
plt.show()
