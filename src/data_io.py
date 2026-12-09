"""
Data access helpers for the OOI RAPID DAS dataset (Wilcock, 2023).

The dataset is described in https://doi.org/10.58046/5J60-FJ89. Files of the C1
configuration (OptaSense, 200 Hz, gauge length 50 m, 2 m channel spacing) are stored
in one-minute HDF5 files named after their start time in UTC. Reading relies on
das4whales (Bouffaut and Taweesintananon, 2022).
"""

import os
from datetime import datetime, timedelta

import numpy as np
import das4whales as dw

OOI_C1_URL = (
    "http://piweb.ooirsn.uw.edu/das/data/Optasense/NorthCable/TransmitFiber/"
    "North-C1-LR-P1kHz-GL50m-Sp2m-FS200Hz_2021-11-03T15_06_51-0700/"
)
OOI_C1_PREFIX = "North-C1-LR-P1kHz-GL50m-Sp2m-FS200Hz_"
FILENAME_TIME_FORMAT = "%Y-%m-%dT%H%M%SZ"


def c1_filename(start_time: datetime) -> str:
    """
    Build the name of a C1 file from its start time.

    Parameters
    ----------
    start_time : datetime
        File start time in UTC.

    Returns
    -------
    str
        File name, e.g. 'North-C1-LR-P1kHz-GL50m-Sp2m-FS200Hz_2021-11-04T020002Z.h5'.
    """

    return f"{OOI_C1_PREFIX}{start_time.strftime(FILENAME_TIME_FORMAT)}.h5"


def c1_filenames(first: datetime, last: datetime) -> list[str]:
    """
    List the expected C1 file names between two start times, one per minute.

    Parameters
    ----------
    first : datetime
        Start time of the first file in UTC.
    last : datetime
        Start time of the last file in UTC (inclusive).

    Returns
    -------
    list of str
        File names in chronological order. Some of them may not exist on the
        server if the acquisition had gaps.
    """

    if last < first:
        raise ValueError(f"last ({last}) must not be earlier than first ({first}).")

    names = []
    t = first
    while t <= last:
        names.append(c1_filename(t))
        t += timedelta(minutes=1)
    return names


def filename_start_time(filepath: str) -> datetime | None:
    """
    Parse the start time encoded in a DAS file name.

    Parameters
    ----------
    filepath : str
        Path or name of the file. The name must contain a time stamp with the
        pattern YYYY-MM-DDTHHMMSSZ.

    Returns
    -------
    datetime or None
        Start time in UTC, or None if no time stamp is found.
    """

    name = os.path.splitext(os.path.basename(filepath))[0]
    stamp = name.rsplit("_", 1)[-1]
    try:
        return datetime.strptime(stamp, FILENAME_TIME_FORMAT)
    except ValueError:
        return None


def load_das_file(
    filepath: str,
    interrogator: str = "optasense",
    channel_stride: int = 1,
    max_channels: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, datetime]:
    """
    Load a DAS file as strain using das4whales.

    Parameters
    ----------
    filepath : str
        Path to the HDF5 file.
    interrogator : str, optional
        Interrogator name understood by das4whales (default: 'optasense').
    channel_stride : int, optional
        Keep one channel out of every channel_stride (default: 1, all channels).
    max_channels : int or None, optional
        If given, only the first max_channels channels of the fibre are read,
        before applying the stride (default: None, the whole fibre).

    Returns
    -------
    tuple
        - tr : np.ndarray of shape (n_channels, n_samples), strain.
        - time : np.ndarray of shape (n_samples,), time axis [s].
        - dist : np.ndarray of shape (n_channels,), distance along the fibre [m].
        - fs : float, sampling frequency [Hz].
        - begin_time : datetime, file start time in UTC.
    """

    if channel_stride < 1:
        raise ValueError(f"channel_stride must be >= 1, got {channel_stride}.")

    metadata = dw.data_handle.get_acquisition_parameters(filepath, interrogator=interrogator)
    nx = metadata["nx"]
    stop = nx if max_channels is None else min(max_channels, nx)
    selected_channels = [0, stop, channel_stride]

    tr, time, dist, begin_time = dw.data_handle.load_das_data(
        filepath, selected_channels, metadata, interrogator=interrogator
    )
    return tr, time, dist, float(metadata["fs"]), begin_time
