"""
Plotting helpers shared by the figure scripts (Figs. 2 to 6 of the article).

They cover the steps common to several figures: cropping along time after
filtering, building the RGB legend, and drawing a single-band strain waterfall
next to one or more multispectral composites.
"""

import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from mpl_toolkits.axes_grid1 import make_axes_locatable

from src.processing import get_clim


def crop_time(data: np.ndarray, time: np.ndarray, t_min: float, t_max: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Crop an array along its time axis (axis 1).

    Cropping in time is done after filtering, so the band-pass filters never
    see the artificial edges of the cropped window.

    Parameters
    ----------
    data : np.ndarray
        Array of shape (n_channels, n_samples) or (n_channels, n_samples, n_bands).
    time : np.ndarray
        Time axis of shape (n_samples,) [s].
    t_min, t_max : float
        Time window [s], both inclusive.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Cropped data and cropped time axis.
    """

    mask = (time >= t_min) & (time <= t_max)
    if not mask.any():
        raise ValueError(f"No samples in the time window [{t_min}, {t_max}] s.")
    return data[:, mask], time[mask]


def distance_slice(dist: np.ndarray, d_min: float | None, d_max: float | None) -> slice:
    """
    Return the channel slice that covers a distance window.

    Cropping in distance can be done before filtering because each channel is
    filtered independently.

    Parameters
    ----------
    dist : np.ndarray
        Distance axis of shape (n_channels,) [m].
    d_min, d_max : float or None
        Distance window [m]. None means the start or the end of the fibre.

    Returns
    -------
    slice
        Slice over the channel axis.
    """

    lo = 0 if d_min is None else int(np.searchsorted(dist, d_min, side="left"))
    hi = len(dist) if d_max is None else int(np.searchsorted(dist, d_max, side="right"))
    if hi <= lo:
        raise ValueError(f"No channels in the distance window [{d_min}, {d_max}] m.")
    return slice(lo, hi)


def rgb_legend(bands: list[list[float]]) -> list[Patch]:
    """
    Build legend handles for an RGB composite.

    Parameters
    ----------
    bands : list of [f_low, f_high]
        Bands assigned to the R, G and B channels, in that order [Hz].

    Returns
    -------
    list of matplotlib.patches.Patch
        One handle per channel.
    """

    names = ["Red", "Green", "Blue"]
    colors = ["red", "green", "blue"]
    return [
        Patch(color=c, label=f"{n}: {b[0]:g}–{b[1]:g} Hz")
        for n, c, b in zip(names, colors, bands)
    ]


def plot_strain_and_composites(
    strain: np.ndarray,
    strain_band: list[float],
    composites: list[np.ndarray],
    composite_bands: list[list[list[float]]],
    time: np.ndarray,
    dist: np.ndarray,
    perc: float = 95,
    figsize: tuple[float, float] | None = None,
    label_size: float = 18,
    tick_size: float = 16,
    legend_size: float = 15,
    cbar_size: float = 15,
) -> plt.Figure:
    """
    Draw a single-band strain waterfall next to one or more RGB composites.

    Parameters
    ----------
    strain : np.ndarray
        Band-pass filtered strain of shape (n_channels, n_samples).
    strain_band : [f_low, f_high]
        Band used to filter the strain [Hz], shown in the colour bar label.
    composites : list of np.ndarray
        RGB composites of shape (n_channels, n_samples, 3) with values in [0, 1].
    composite_bands : list of list of [f_low, f_high]
        Bands of each composite, in R, G, B order [Hz].
    time : np.ndarray
        Time axis [s].
    dist : np.ndarray
        Distance axis [m].
    perc : float, optional
        Percentile used to clip the strain colour scale (default: 95).
    figsize : tuple of float or None, optional
        Figure size. If None, 8 inches per panel are used.
    label_size, tick_size, legend_size, cbar_size : float, optional
        Font sizes.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """

    n_panels = 1 + len(composites)
    if figsize is None:
        figsize = (8 * n_panels, 8.2)

    fig, axes = plt.subplots(1, n_panels, figsize=figsize, sharey=True)
    extent = [time[0], time[-1], dist[0] / 1e3, dist[-1] / 1e3]

    vmin, vmax = get_clim(strain, perc=perc)
    im = axes[0].imshow(strain, aspect="auto", origin="lower", cmap="seismic",
                        vmin=vmin, vmax=vmax, extent=extent)
    axes[0].set_xlabel("Time [s]", fontsize=label_size)
    axes[0].set_ylabel("Distance [km]", fontsize=label_size)
    axes[0].tick_params(axis="both", which="major", labelsize=tick_size)
    cax = make_axes_locatable(axes[0]).append_axes("right", size="5%", pad=0.04)
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label(f"Strain ({strain_band[0]:g}–{strain_band[1]:g} Hz)", fontsize=cbar_size)
    cbar.ax.tick_params(labelsize=cbar_size)

    for ax, rgb, bands in zip(axes[1:], composites, composite_bands):
        ax.imshow(rgb, aspect="auto", origin="lower", extent=extent)
        ax.set_xlabel("Time [s]", fontsize=label_size)
        ax.tick_params(axis="both", which="major", labelsize=tick_size)
        cax = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.04)
        cax.set_visible(False)
        ax.legend(handles=rgb_legend(bands), loc="lower right", framealpha=0.7, fontsize=legend_size)

    fig.tight_layout()
    return fig


def save_figure(fig: plt.Figure, output_dir: str, name: str, dpi: int = 600) -> None:
    """
    Save a figure as PDF and PNG.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save.
    output_dir : str
        Destination folder, created if needed.
    name : str
        File name without extension.
    dpi : int, optional
        Resolution (default: 600).
    """

    os.makedirs(output_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        path = os.path.join(output_dir, f"{name}.{ext}")
        fig.savefig(path, format=ext, dpi=dpi, bbox_inches="tight", pad_inches=0.1)
        print(f"Saved: {path}")
