#%%
"""
Experiment 3, step 1: build the RGB image dataset for event detection.

Follows Section 2.4.4 of Morell-Monzó et al. (2026). Every one-minute C1 file
recorded between 2021-11-03 22:08:02 and 2021-11-05 14:06:02 UTC is converted
into one RGB image:

1. The first 16 300 channels (0–33.283 km) are kept, and one channel out of
   every CHANNEL_STRIDE is read.
2. The strain is decomposed into R: 16–28 Hz, G: 30–40 Hz and B: 40–60 Hz with
   5th-order zero-phase Butterworth filters, and each band energy is normalised
   with p = 95 (Eqs. 2–4).
3. The composite is encoded in 8 bits and rescaled with Lanczos resampling so
   that its longest axis is 1024 pixels, preserving the aspect ratio.
4. The image is saved as PNG with the name of the source file. Distance runs
   along the vertical axis and time along the horizontal axis.

Images that already exist are skipped, so the script can be resumed. A manifest
with the image size of every file is written next to the images. If the labels
file does not exist yet, a template with an empty class column is written, to be
filled with 0 (no whale vocalisation) or 1 (whale vocalisation present).

Input files: download them with 00_download_data.py (DOWNLOAD_EXP3_FILES = True).
"""

import os
import sys
import csv

from PIL import Image

import config
sys.path.insert(0, config.REPO_DIR)

from src.data_io import OOI_C1_PREFIX, filename_start_time, load_das_file
from src.processing import multispectral_composite, save_raw_image
from src.utils import log

#%% Parameters

EXPERIMENT = "exp3_dataset"

# INPUTS
RAW_DIR = config.RAW_DIR
FIRST_FILE_TIME = "2021-11-03T220802Z"
LAST_FILE_TIME = "2021-11-05T140602Z"

# OUTPUTS
IMAGE_DIR = config.EXP3_IMAGE_DIR
MANIFEST_CSV = os.path.join(IMAGE_DIR, "manifest.csv")
LABELS_TEMPLATE_CSV = os.path.join(config.DATA_DIR, "exp3_labels_template.csv")

# CONFIG
RGB_BANDS = [[16, 28], [30, 40], [40, 60]]
FILTER_ORDER = 5
PERC = 95
MAX_CHANNELS = 16300
CHANNEL_STRIDE = 2
MAX_SIZE = 1024

#%% Select the input files

first = filename_start_time(FIRST_FILE_TIME)
last = filename_start_time(LAST_FILE_TIME)
h5_files = sorted(
    os.path.join(RAW_DIR, f) for f in os.listdir(RAW_DIR)
    if f.startswith(OOI_C1_PREFIX) and f.endswith(".h5")
    and first <= filename_start_time(f) <= last
)
os.makedirs(IMAGE_DIR, exist_ok=True)
print(f"Found {len(h5_files)} C1 files between {first} and {last} UTC in {RAW_DIR}")

#%% Convert every file into an RGB image

done, skipped, failed = 0, 0, []

for i, filepath in enumerate(h5_files, 1):
    name = os.path.splitext(os.path.basename(filepath))[0]
    out_path = os.path.join(IMAGE_DIR, name + ".png")
    log(f"[{i}/{len(h5_files)}] {name}")

    if os.path.exists(out_path):
        skipped += 1
        continue

    try:
        tr, time, dist, fs, _ = load_das_file(filepath, channel_stride=CHANNEL_STRIDE, max_channels=MAX_CHANNELS)
        rgb = multispectral_composite(tr, fs, RGB_BANDS, order=FILTER_ORDER, perc=PERC)
        del tr
        save_raw_image(rgb, IMAGE_DIR, filepath, output_format="png", max_size=MAX_SIZE)
        del rgb
        done += 1
    except Exception as err:
        log(f"FAILED: {err}")
        failed.append(name)

print(f"\nCreated: {done} | Skipped (already present): {skipped} | Failed: {len(failed)}")
for name in failed:
    print(f"  {name}")

#%% Manifest and labels template

images = sorted(f for f in os.listdir(IMAGE_DIR) if f.endswith(".png"))
sizes = set()
with open(MANIFEST_CSV, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["filename", "width", "height"])
    for img in images:
        with Image.open(os.path.join(IMAGE_DIR, img)) as im:
            writer.writerow([img, im.width, im.height])
            sizes.add((im.width, im.height))

print(f"Images in dataset: {len(images)} | Distinct sizes (width, height): {sorted(sizes)}")

if not os.path.exists(config.EXP3_LABELS_CSV):
    with open(LABELS_TEMPLATE_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "class"])
        for img in images:
            writer.writerow([img, ""])
    print(f"Labels file not found. Template written to {LABELS_TEMPLATE_CSV}")
