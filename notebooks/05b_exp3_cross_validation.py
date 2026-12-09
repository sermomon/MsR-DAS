#%%
"""
Experiment 3, step 2: ResNet-18 event detection with repeated stratified cross-validation.

Follows Section 2.4.4 of Morell-Monzó et al. (2026). A ResNet-18 (TorchVision,
He et al., 2015) classifies each RGB image as whale-absent (class 0) or
whale-present (class 1).

Validation protocol:

- 5-fold stratified cross-validation repeated 6 times (30 runs), using
  RepeatedStratifiedKFold from scikit-learn with random_state = BASE_SEED.
- In each run the test fold holds 20 % of the images. A stratified 25 % of the
  remaining images is used for validation, so the split is 60 / 20 / 20.
- Run r uses the seed BASE_SEED + r for the train/validation split, the model
  initialisation and the shuffling of the training data.

Training, identical in every run:

- ResNet-18 initialised with ImageNet weights. The final fully connected layer
  is replaced by a two-class layer trained from scratch. All parameters are
  trainable.
- AdamW, learning rate 1e-4, weight decay 1e-4. StepLR halves the learning rate
  every 7 epochs. Batch size 4. Cross-entropy loss.
- Early stopping on validation accuracy with a patience of 8 epochs and at most
  25 epochs. The weights of the best validation epoch are kept.
- Random horizontal and vertical flips on the training subset only. All images
  are normalised with the ImageNet mean and standard deviation expected by the
  pretrained weights.

Images are used at their native size (1024 pixels along the longest axis). The
dataset is ordered by class and then by file name, the same order used by
torchvision ImageFolder, so the fold assignment only depends on the labels file
and the seed.

Inputs: the images from 05a_exp3_build_dataset.py and a labels CSV with the
columns filename and class.

Outputs in results/exp3_cross_validation/:
- per_run_metrics.csv: metrics, sizes and stopping epochs of each run.
- predictions.csv: the test predictions of every run (run_id, repetition, fold,
  filename, true, pred).
- run_config.json: the parameters of this script.
- run_XX/best.pth: model weights of each run (if SAVE_CHECKPOINTS).
Tables 1 and 2 are computed from these files by 05c_exp3_tables.py.
"""

import os
import sys
import json
import time
import copy
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.optim import lr_scheduler
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

import config

#%% Parameters

EXPERIMENT = "exp3_cross_validation"

# INPUTS
IMAGE_DIR = config.EXP3_IMAGE_DIR
LABELS_CSV = config.EXP3_LABELS_CSV

# OUTPUTS
OUTPUT_DIR = os.path.join(config.RESULTS_DIR, EXPERIMENT)
PER_RUN_CSV = os.path.join(OUTPUT_DIR, "per_run_metrics.csv")
PREDICTIONS_CSV = os.path.join(OUTPUT_DIR, "predictions.csv")
CONFIG_JSON = os.path.join(OUTPUT_DIR, "run_config.json")

# CONFIG
N_SPLITS = 5
N_REPEATS = 6
VAL_FRACTION_OF_TRAIN_VAL = 0.25
BASE_SEED = 42
BATCH_SIZE = 4
MAX_EPOCHS = 25
PATIENCE = 8
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
STEP_SIZE = 7
GAMMA = 0.5
NUM_WORKERS = 4
SAVE_CHECKPOINTS = True
VERBOSE = True
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

#%% Dataset


class LabelledImageDataset(Dataset):
    """
    Images listed in a labels CSV, loaded as RGB.

    Parameters
    ----------
    image_dir : str
        Folder that contains the images.
    filenames : list of str
        Image file names.
    labels : list of int
        Class of each image.
    transform : callable or None, optional
        Transform applied to each PIL image.
    """

    def __init__(self, image_dir, filenames, labels, transform=None):
        self.image_dir = image_dir
        self.filenames = list(filenames)
        self.targets = [int(t) for t in labels]
        self.transform = transform

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        with Image.open(os.path.join(self.image_dir, self.filenames[idx])) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.targets[idx]


def read_labels(labels_csv, image_dir):
    """
    Read the labels CSV and check that every image exists.

    Parameters
    ----------
    labels_csv : str
        CSV with the columns filename and class (extra columns are ignored).
    image_dir : str
        Folder that contains the images.

    Returns
    -------
    pandas.DataFrame
        Columns filename and class, sorted by class and then by file name.
    """
    df = pd.read_csv(labels_csv, dtype={"filename": str})[["filename", "class"]]
    if df["class"].isna().any():
        raise ValueError(f"{int(df['class'].isna().sum())} rows of {labels_csv} have no class.")
    df["class"] = df["class"].astype(int)
    missing = [f for f in df["filename"] if not os.path.isfile(os.path.join(image_dir, f))]
    if missing:
        raise FileNotFoundError(f"{len(missing)} labelled images not found in {image_dir}, e.g. {missing[:3]}")
    return df.sort_values(["class", "filename"]).reset_index(drop=True)


train_transforms = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

eval_transforms = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

#%% Model, training and evaluation


def seed_everything(seed):
    """
    Seed Python, NumPy and PyTorch.

    Parameters
    ----------
    seed : int
        Seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(num_classes):
    """
    Build an ImageNet-pretrained ResNet-18 with a new classification layer.

    Parameters
    ----------
    num_classes : int
        Number of output classes.

    Returns
    -------
    torch.nn.Module
        Model with all parameters trainable.
    """
    model = models.resnet18(weights="IMAGENET1K_V1")
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def train_with_early_stopping(model, loaders, criterion, optimizer, scheduler, checkpoint_path):
    """
    Train with early stopping on validation accuracy.

    Parameters
    ----------
    model : torch.nn.Module
        Model to train.
    loaders : dict
        DataLoaders keyed by 'train' and 'val'.
    criterion : torch.nn.Module
        Loss function.
    optimizer : torch.optim.Optimizer
        Optimizer.
    scheduler : torch.optim.lr_scheduler.LRScheduler
        Learning rate scheduler, stepped once per epoch.
    checkpoint_path : str or None
        Where to save the best weights, or None.

    Returns
    -------
    tuple
        Model with the best weights loaded, and a dict with the training history,
        the best epoch and the stopping epoch (both counted from 1).
    """
    best_wts = copy.deepcopy(model.state_dict())
    best_acc, best_epoch, no_improve = -1.0, 0, 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, MAX_EPOCHS + 1):
        for phase in ["train", "val"]:
            model.train() if phase == "train" else model.eval()
            running_loss, running_correct = 0.0, 0

            for inputs, labels in loaders[phase]:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    if phase == "train":
                        loss.backward()
                        optimizer.step()
                running_loss += loss.item() * inputs.size(0)
                running_correct += (outputs.argmax(dim=1) == labels).sum().item()

            n = len(loaders[phase].dataset)
            history[f"{phase}_loss"].append(running_loss / n)
            history[f"{phase}_acc"].append(running_correct / n)

        val_acc = history["val_acc"][-1]
        if val_acc > best_acc:
            best_acc, best_epoch, no_improve = val_acc, epoch, 0
            best_wts = copy.deepcopy(model.state_dict())
            if checkpoint_path is not None:
                torch.save(best_wts, checkpoint_path)
        else:
            no_improve += 1

        scheduler.step()

        if VERBOSE:
            print(f"    epoch {epoch}/{MAX_EPOCHS} | "
                  f"train_loss={history['train_loss'][-1]:.4f} train_acc={history['train_acc'][-1]:.4f} | "
                  f"val_loss={history['val_loss'][-1]:.4f} val_acc={val_acc:.4f} | "
                  f"best={best_acc:.4f} (epoch {best_epoch}) no_improve={no_improve}/{PATIENCE}")

        if no_improve >= PATIENCE:
            break

    history["best_epoch"] = best_epoch
    history["stopped_epoch"] = epoch
    model.load_state_dict(best_wts)
    return model, history


def predict(model, loader):
    """
    Predict the class of every sample in a loader.

    Parameters
    ----------
    model : torch.nn.Module
        Trained model.
    loader : DataLoader
        Loader without shuffling.

    Returns
    -------
    tuple of np.ndarray
        True labels and predicted labels.
    """
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for inputs, labels in loader:
            y_pred.append(model(inputs.to(device)).argmax(dim=1).cpu().numpy())
            y_true.append(labels.numpy())
    return np.concatenate(y_true), np.concatenate(y_pred)


#%% Load labels and define the folds

labels_df = read_labels(LABELS_CSV, IMAGE_DIR)
filenames = labels_df["filename"].to_numpy()
targets = labels_df["class"].to_numpy()
classes = sorted(np.unique(targets).tolist())

print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
print(f"Images: {len(targets)} | " + " | ".join(
    f"class {c}: {int((targets == c).sum())} ({(targets == c).mean() * 100:.1f} %)" for c in classes))

train_set = LabelledImageDataset(IMAGE_DIR, filenames, targets, transform=train_transforms)
eval_set = LabelledImageDataset(IMAGE_DIR, filenames, targets, transform=eval_transforms)

cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=BASE_SEED)
folds = list(cv.split(np.zeros(len(targets)), targets))

os.makedirs(OUTPUT_DIR, exist_ok=True)
with open(CONFIG_JSON, "w") as f:
    json.dump({k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, str, list, bool))},
              f, indent=2)

#%% Run the 30 experiments

per_run_rows, prediction_rows = [], []
t_start = time.time()

for run_id, (train_val_idx, test_idx) in enumerate(folds):
    run_seed = BASE_SEED + run_id
    train_idx, val_idx = train_test_split(train_val_idx, test_size=VAL_FRACTION_OF_TRAIN_VAL,
                                          stratify=targets[train_val_idx], random_state=run_seed)
    seed_everything(run_seed)

    loaders = {
        "train": DataLoader(torch.utils.data.Subset(train_set, train_idx), batch_size=BATCH_SIZE, shuffle=True,
                            num_workers=NUM_WORKERS, pin_memory=True,
                            generator=torch.Generator().manual_seed(run_seed)),
        "val": DataLoader(torch.utils.data.Subset(eval_set, val_idx), batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=NUM_WORKERS, pin_memory=True),
        "test": DataLoader(torch.utils.data.Subset(eval_set, test_idx), batch_size=BATCH_SIZE, shuffle=False,
                           num_workers=NUM_WORKERS, pin_memory=True),
    }

    model = build_model(len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=STEP_SIZE, gamma=GAMMA)

    checkpoint_path = None
    if SAVE_CHECKPOINTS:
        run_dir = os.path.join(OUTPUT_DIR, f"run_{run_id:02d}")
        os.makedirs(run_dir, exist_ok=True)
        checkpoint_path = os.path.join(run_dir, "best.pth")

    print(f"\nRun {run_id:02d} | train={len(train_idx)} val={len(val_idx)} test={len(test_idx)} | seed={run_seed}")
    t0 = time.time()
    model, history = train_with_early_stopping(model, loaders, criterion, optimizer, scheduler, checkpoint_path)
    y_true, y_pred = predict(model, loaders["test"])
    elapsed = time.time() - t0

    row = {
        "run_id": run_id,
        "repetition": run_id // N_SPLITS,
        "fold": run_id % N_SPLITS,
        "seed": run_seed,
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "n_test": len(test_idx),
        "best_epoch": history["best_epoch"],
        "stopped_epoch": history["stopped_epoch"],
        "train_seconds": elapsed,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }
    for metric, fn in [("precision", precision_score), ("recall", recall_score), ("f1", f1_score)]:
        per_class = fn(y_true, y_pred, labels=classes, average=None, zero_division=0)
        for c, value in zip(classes, per_class):
            row[f"{metric}_class_{c}"] = value
    per_run_rows.append(row)

    for i, t, p in zip(test_idx, y_true, y_pred):
        prediction_rows.append({"run_id": run_id, "repetition": row["repetition"], "fold": row["fold"],
                                "filename": filenames[i], "true": int(t), "pred": int(p)})

    pd.DataFrame(per_run_rows).to_csv(PER_RUN_CSV, index=False)
    pd.DataFrame(prediction_rows).to_csv(PREDICTIONS_CSV, index=False)

    avg = (time.time() - t_start) / (run_id + 1)
    remaining = len(folds) - run_id - 1
    print(f"Run {run_id:02d} done | stopped at epoch {row['stopped_epoch']} (best {row['best_epoch']}) | "
          f"acc={row['accuracy']:.4f} f1={row['f1_weighted']:.4f} | {elapsed:.0f} s | "
          f"ETA {avg * remaining / 60:.1f} min")

print(f"\nSaved: {PER_RUN_CSV}\nSaved: {PREDICTIONS_CSV}")
