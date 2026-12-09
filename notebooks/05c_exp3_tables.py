#%%
"""
Experiment 3, step 3: Tables 1 and 2 and the training statistics of Section 3.3.

Reads the outputs of 05b_exp3_cross_validation.py and computes:

- Table 1: mean, standard deviation (ddof = 1) and 95 % confidence interval of
  each metric across the 30 runs. The interval uses the Student t distribution
  with n - 1 degrees of freedom: mean ± t(0.975, n - 1) · std / sqrt(n).
- Table 2: confusion matrix of each repetition of the 5-fold cross-validation.
  Each repetition is a complete pass over the dataset, so every image is tested
  once per repetition. The table reports the mean of the six matrices, which is
  the matrix summed over the 30 runs divided by the number of repetitions.
- The range and mean of the stopping epoch, counted from 1.

Outputs in results/exp3_tables/: table1_metrics.csv, table1_metrics.tex,
table2_confusion.csv, table2_confusion.tex and training_summary.json.
"""

import os
import json

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import confusion_matrix

import config

#%% Parameters

EXPERIMENT = "exp3_tables"

# INPUTS
CV_DIR = os.path.join(config.RESULTS_DIR, "exp3_cross_validation")
PER_RUN_CSV = os.path.join(CV_DIR, "per_run_metrics.csv")
PREDICTIONS_CSV = os.path.join(CV_DIR, "predictions.csv")

# OUTPUTS
OUTPUT_DIR = os.path.join(config.RESULTS_DIR, EXPERIMENT)
TABLE1_CSV = os.path.join(OUTPUT_DIR, "table1_metrics.csv")
TABLE1_TEX = os.path.join(OUTPUT_DIR, "table1_metrics.tex")
TABLE2_CSV = os.path.join(OUTPUT_DIR, "table2_confusion.csv")
TABLE2_TEX = os.path.join(OUTPUT_DIR, "table2_confusion.tex")
TRAINING_JSON = os.path.join(OUTPUT_DIR, "training_summary.json")

# CONFIG
CLASS_NAMES = {0: "absent", 1: "present"}
TABLE1_ROWS = [
    ("Accuracy", "accuracy"),
    ("Precision (weighted)", "precision_weighted"),
    ("Recall (weighted)", "recall_weighted"),
    ("F1-score (weighted)", "f1_weighted"),
    ("Precision (class 0)", "precision_class_0"),
    ("Recall (class 0)", "recall_class_0"),
    ("F1-score (class 0)", "f1_class_0"),
    ("Precision (class 1)", "precision_class_1"),
    ("Recall (class 1)", "recall_class_1"),
    ("F1-score (class 1)", "f1_class_1"),
]

#%% Load results

per_run = pd.read_csv(PER_RUN_CSV)
predictions = pd.read_csv(PREDICTIONS_CSV)
n_runs = len(per_run)
n_repeats = predictions["repetition"].nunique()
classes = sorted(CLASS_NAMES)
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"Runs: {n_runs} | Repetitions: {n_repeats}")

#%% Table 1


def mean_std_ci95(values):
    """
    Mean, sample standard deviation and t-based 95 % confidence interval.

    Parameters
    ----------
    values : array-like
        One value per run.

    Returns
    -------
    tuple of float
        (mean, std, ci_lower, ci_upper).
    """
    values = np.asarray(values, dtype=float)
    n = len(values)
    mean = values.mean()
    std = values.std(ddof=1)
    margin = stats.t.ppf(0.975, df=n - 1) * std / np.sqrt(n)
    return mean, std, mean - margin, mean + margin


rows = []
for label, column in TABLE1_ROWS:
    mean, std, lo, hi = mean_std_ci95(per_run[column])
    rows.append({"metric": label, "mean": mean, "std": std, "ci95_lower": lo, "ci95_upper": hi})
table1 = pd.DataFrame(rows)
table1.to_csv(TABLE1_CSV, index=False)

lines = [
    r"\begin{tabular}{lccc}",
    r"  \toprule",
    r"  Metric & Mean & Std & 95\% CI \\",
    r"  \midrule",
]
for i, r in table1.iterrows():
    if i == 4:
        lines.append(r"  \midrule")
    lines.append(f"  {r['metric']} & {r['mean']:.3f} & {r['std']:.3f} & "
                 f"[{r['ci95_lower']:.3f}, {r['ci95_upper']:.3f}] \\\\")
lines += [r"  \bottomrule", r"\end{tabular}"]
with open(TABLE1_TEX, "w") as f:
    f.write("\n".join(lines) + "\n")

print("\nTable 1")
print(table1.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

#%% Table 2

per_repetition = [
    confusion_matrix(g["true"], g["pred"], labels=classes)
    for _, g in predictions.groupby("repetition")
]
summed = np.sum(per_repetition, axis=0)
mean_cm = summed / n_repeats

index = [f"true {c} ({CLASS_NAMES[c]})" for c in classes]
columns = [f"pred {c} ({CLASS_NAMES[c]})" for c in classes]
table2 = pd.DataFrame(mean_cm, index=index, columns=columns)
table2.to_csv(TABLE2_CSV)

is_integer = np.allclose(mean_cm, np.round(mean_cm))
fmt = (lambda v: f"{int(round(v))}") if is_integer else (lambda v: f"{v:.1f}")
lines = [
    r"\begin{tabular}{llcc}",
    r"  \toprule",
    r"   & & \multicolumn{2}{c}{Predicted} \\",
    r"  \cmidrule(lr){3-4}",
    "   & & " + " & ".join(f"{c} ({CLASS_NAMES[c]})" for c in classes) + r" \\",
    r"  \midrule",
]
for k, c in enumerate(classes):
    first = r"\multirow{2}{*}{True}" if k == 0 else ""
    lines.append(f"  {first} & {c} ({CLASS_NAMES[c]}) & " + " & ".join(fmt(v) for v in mean_cm[k]) + r" \\")
lines += [r"  \bottomrule", r"\end{tabular}"]
with open(TABLE2_TEX, "w") as f:
    f.write("\n".join(lines) + "\n")

print("\nTable 2 (mean confusion matrix over repetitions)")
print(table2.to_string(float_format=fmt))
print(f"\nSummed over the {n_runs} runs:\n{summed}")

#%% Training statistics (Section 3.3)

training = {
    "n_runs": int(n_runs),
    "stopped_epoch_min": int(per_run["stopped_epoch"].min()),
    "stopped_epoch_max": int(per_run["stopped_epoch"].max()),
    "stopped_epoch_mean": float(per_run["stopped_epoch"].mean()),
    "best_epoch_mean": float(per_run["best_epoch"].mean()),
    "n_train_mean": float(per_run["n_train"].mean()),
    "n_val_mean": float(per_run["n_val"].mean()),
    "n_test_mean": float(per_run["n_test"].mean()),
}
with open(TRAINING_JSON, "w") as f:
    json.dump(training, f, indent=2)
print("\n" + json.dumps(training, indent=2))
