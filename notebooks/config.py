"""
Shared paths for the experiment scripts in this folder.

Every script in notebooks/ imports this module, so the data and results
locations only need to be edited here. By default everything lives inside the
repository: raw HDF5 files in data/raw/, the Experiment 3 image dataset in
data/exp3_images/, and outputs in results/. The raw C1 subset used in
Experiment 3 is large, so RAW_DIR can be pointed to an external disk.
"""

import os

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(REPO_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
EXP3_IMAGE_DIR = os.path.join(DATA_DIR, "exp3_images")
EXP3_LABELS_CSV = os.path.join(DATA_DIR, "exp3_labels.csv")

RESULTS_DIR = os.path.join(REPO_DIR, "results")
