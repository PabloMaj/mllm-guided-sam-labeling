"""
Generates a two-panel figure:

  (top)    average AP50(B) vs. number of labeled objects (20/40/80/160)
           for YOLO-based methods: LB+YOLO, PPL+YOLO, PPL-KCG+YOLO,
           PPL-KD+YOLO, UTv2+YOLO, MG-SAM-AL+YOLO, with UB+YOLO drawn as
           a horizontal firebrick dashed reference line.

  (bottom) average AP50(B) vs. number of labeled objects for
           MG-SAM-AL+YOLO vs. MG-SAM (zero-shot SAM, no YOLO training).

The average is computed over all "object detection" datasets, i.e. all
datasets except crack-seg (which is an instance-segmentation task).
Per-dataset values are first averaged over repeats, then averaged with
equal weight across datasets, matching the methodology used elsewhere
in this repo (see ExperimentSummarizer.generate_article_table).

Data sources:
  - runs/<dataset>/<method>/obj_<n>/repeat_*/eval_test/test_metrics.json
      -> metrics/mAP50(B), for YOLO-trained methods (obj_10/20/40/80
         correspond to 20/40/80/160 labeled objects).
  - runs/<dataset>/<method>/repeat_*_seed_*/eval_test/test_metrics.json
      -> metrics/mAP50(B), for the UB+YOLO upper bound (trained on the
         full dataset, independent of the labeling budget).
  - runs/<dataset>/vanilla_sam/obj_<n>/repeat_*/eval_test/metrics.json
      -> AP50Box, for the zero-shot MG-SAM baseline.
  - results_summary_per_run-PPL-KD_UT.csv
      -> per-dataset AP50 (mean +/- std over repeats) for PPL-KD+YOLO
         and UTv2+YOLO. The pre-averaged
         results_summary_averaged_vs_no_labeled_objects.csv is NOT used
         because it averages over ALL datasets including crack-seg;
         using the per-run CSV lets us exclude crack-seg here too, so
         all seven methods in the top panel are averaged consistently.
"""

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator

ROOT_DIR = Path("runs")
CSV_PER_RUN = Path("results_summary_per_run-PPL-KD_UT.csv")
OUTPUT_FILE = "ap50_vs_labeled_objects.png"

DATASET_MAP = {
    "bee_subset_1": "bee",
    "african-wildlife_buffalo": "buffalo",
    "african-wildlife_elephant": "elephant",
    "african-wildlife_rhino": "rhino",
    "african-wildlife_zebra": "zebra",
    "construction-ppe_vest": "vest",
    "crack-seg": "crack",
    "wheat_arvalis_1": "wheat1",
    "wheat_arvalis_3": "wheat2",
    "wheat_ethz_1": "wheat3",
    "wheat_rres_1": "wheat4",
    "homeobjects_chair": "chair",
    "homeobjects_table": "table",
    "homeobjects_potted_plant": "plant",
    "homeobjects_lamp": "lamp",
}

# object-detection datasets only (crack-seg is instance segmentation -> excluded)
OD_DATASETS = {v for v in DATASET_MAP.values() if v != "crack"}

LABEL_COUNTS = [20, 40, 80, 160]

RUNS_METHOD_KEY = {
    "LB+YOLO": "only_labeled_v2",
    "PPL+YOLO": "weak_yolo_v2",
    "PPL-KCG+YOLO": "weak_yolo_al",
    "MG-SAM-AL+YOLO": "sam",
}
UB_LABEL, UB_METHOD_KEY = "UB+YOLO", "standard_yolo_v2"
VANILLA_SAM_LABEL, VANILLA_SAM_METHOD_KEY = "MG-SAM", "vanilla_sam"

CSV_METHOD_KEY = {
    "PPL-KD+YOLO": "weak_yolo_kd",
    "UTv2+YOLO": "weak_yolo_ub",
}

COLORS = {
    "LB+YOLO": "tab:gray",
    "PPL+YOLO": "tab:blue",
    "PPL-KCG+YOLO": "tab:orange",
    "PPL-KD+YOLO": "tab:green",
    "UTv2+YOLO": "tab:purple",
    "MG-SAM-AL+YOLO": "tab:red",
    "UB+YOLO": "firebrick",
    "MG-SAM": "tab:cyan",
}

MARKERS = {
    "LB+YOLO": "s",
    "PPL+YOLO": "o",
    "PPL-KCG+YOLO": "^",
    "PPL-KD+YOLO": "D",
    "UTv2+YOLO": "v",
    "MG-SAM-AL+YOLO": "P",
    "MG-SAM": "X",
}


def _extract_obj_n(name):
    m = re.search(r"obj_(\d+)", name)
    return int(m.group(1)) if m else None


def collect_runs_yolo_metric(method_keys):
    """metrics/mAP50(B) from obj_*/repeat_* runs (label-budget-dependent, YOLO-trained)."""
    rows = []
    for p in ROOT_DIR.glob("*/*/obj_*/repeat_*/eval_test/test_metrics.json"):
        dataset_raw, method, obj_dir, repeat = p.parts[-6], p.parts[-5], p.parts[-4], p.parts[-3]
        if method not in method_keys:
            continue
        dataset = DATASET_MAP.get(dataset_raw)
        if dataset is None or dataset not in OD_DATASETS:
            continue
        n_obj = _extract_obj_n(obj_dir)
        if n_obj is None:
            continue
        with open(p) as f:
            m = json.load(f)
        rows.append(
            {
                "dataset": dataset,
                "method": method,
                "n_labeled_objects": 2 * n_obj,
                "repeat": repeat,
                "AP50": m.get("metrics/mAP50(B)", np.nan),
            }
        )
    return pd.DataFrame(rows)


def collect_runs_vanilla_metric(method_key):
    """AP50Box from obj_*/repeat_* runs for zero-shot 'vanilla_*' methods."""
    rows = []
    for p in ROOT_DIR.glob("*/*/obj_*/repeat_*/eval_test/metrics.json"):
        dataset_raw, method, obj_dir, repeat = p.parts[-6], p.parts[-5], p.parts[-4], p.parts[-3]
        if method != method_key:
            continue
        dataset = DATASET_MAP.get(dataset_raw)
        if dataset is None or dataset not in OD_DATASETS:
            continue
        n_obj = _extract_obj_n(obj_dir)
        if n_obj is None:
            continue
        with open(p) as f:
            m = json.load(f)
        rows.append(
            {
                "dataset": dataset,
                "method": method,
                "n_labeled_objects": 2 * n_obj,
                "repeat": repeat,
                "AP50": m.get("AP50Box", np.nan),
            }
        )
    return pd.DataFrame(rows)


def collect_runs_upper_bound(method_key):
    """metrics/mAP50(B) for the full-data upper bound (no obj_* split)."""
    rows = []
    for p in ROOT_DIR.glob("*/*/repeat_*_seed_*/eval_test/test_metrics.json"):
        dataset_raw, method, repeat = p.parts[-5], p.parts[-4], p.parts[-3]
        if method != method_key:
            continue
        dataset = DATASET_MAP.get(dataset_raw)
        if dataset is None or dataset not in OD_DATASETS:
            continue
        with open(p) as f:
            m = json.load(f)
        rows.append(
            {
                "dataset": dataset,
                "method": method,
                "repeat": repeat,
                "AP50": m.get("metrics/mAP50(B)", np.nan),
            }
        )
    return pd.DataFrame(rows)


def collect_csv_metric(method_keys):
    """Per-dataset AP50 (already averaged over repeats) for CSV-only methods, OD-only."""
    df = pd.read_csv(CSV_PER_RUN)
    df = df[df["method"].isin(method_keys)].copy()
    df["dataset"] = df["dataset"].map(DATASET_MAP)
    df = df[df["dataset"].isin(OD_DATASETS)]
    df["AP50"] = df["AP50"].astype(str).str.split("±").str[0].astype(float)
    df = df.rename(columns={"n_labels": "n_labeled_objects"})
    return df[["dataset", "method", "n_labeled_objects", "AP50"]]


def average_over_od_datasets(df, group_cols):
    """Per-dataset mean over repeats, then equal-weighted mean across OD datasets.

    Groups that don't have data for all OD_DATASETS are dropped rather than
    silently averaged over a smaller (and likely non-representative) subset
    of datasets.
    """
    per_dataset = df.groupby(group_cols + ["dataset"])["AP50"].mean().reset_index()
    coverage = per_dataset.groupby(group_cols)["dataset"].nunique()
    complete_groups = coverage[coverage == len(OD_DATASETS)].index
    per_dataset = per_dataset.set_index(group_cols).loc[complete_groups].reset_index()
    return per_dataset.groupby(group_cols)["AP50"].mean().reset_index()


def build_series(df_avg, key_col, key_value, x_col="n_labeled_objects"):
    """Return (x, y) sorted by x, restricted to points that actually exist."""
    sub = df_avg[df_avg[key_col] == key_value].sort_values(x_col)
    return sub[x_col].tolist(), (sub["AP50"] * 100).tolist()


def plot_series(ax, x, y, label, color, marker):
    if not x:
        return
    ax.plot(x, y, marker=marker, linestyle="-", color=color, label=label, linewidth=1.8, markersize=6)


def main():
    # --- collect raw per-run rows ---
    df_runs = collect_runs_yolo_metric(set(RUNS_METHOD_KEY.values()))
    df_vanilla_sam = collect_runs_vanilla_metric(VANILLA_SAM_METHOD_KEY)
    df_ub = collect_runs_upper_bound(UB_METHOD_KEY)
    df_csv = collect_csv_metric(set(CSV_METHOD_KEY.values()))

    # --- average over OD datasets (crack excluded) ---
    avg_runs = average_over_od_datasets(df_runs, ["method", "n_labeled_objects"])
    avg_vanilla_sam = average_over_od_datasets(df_vanilla_sam, ["method", "n_labeled_objects"])
    avg_csv = average_over_od_datasets(df_csv, ["method", "n_labeled_objects"])
    avg_ub = average_over_od_datasets(df_ub, ["method"])  # single value, independent of n_labeled_objects

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.8, 5.2), sharex=True)

    # ------------------------------------------------------------------
    # Panel 1: YOLO-family methods
    # ------------------------------------------------------------------
    for label, method_key in RUNS_METHOD_KEY.items():
        x, y = build_series(avg_runs, "method", method_key)
        plot_series(ax1, x, y, label, COLORS[label], MARKERS[label])

    for label, method_key in CSV_METHOD_KEY.items():
        x, y = build_series(avg_csv, "method", method_key)
        plot_series(ax1, x, y, label, COLORS[label], MARKERS[label])

    ub_row = avg_ub[avg_ub["method"] == UB_METHOD_KEY]
    if not ub_row.empty:
        y_ub = ub_row["AP50"].values[0] * 100
        ax1.axhline(y=y_ub, color=COLORS[UB_LABEL], linestyle="--", linewidth=2, label=UB_LABEL)

    ax1.set_ylabel("Average AP50 bbox (%)")
    ax1.set_title("YOLO-based methods vs. labeling budget")
    ax1.yaxis.set_minor_locator(MultipleLocator(5))
    ax1.grid(True, which="major", alpha=0.4)
    ax1.grid(True, which="minor", axis="y", alpha=0.15)
    ax1.set_xticks(LABEL_COUNTS)
    ax1.legend(loc="lower right", ncol=2, fontsize=7, columnspacing=1.0, handletextpad=0.5)

    # ------------------------------------------------------------------
    # Panel 2: MG-SAM-AL+YOLO vs. MG-SAM
    # ------------------------------------------------------------------
    x, y = build_series(avg_runs, "method", RUNS_METHOD_KEY["MG-SAM-AL+YOLO"])
    plot_series(ax2, x, y, "MG-SAM-AL+YOLO", COLORS["MG-SAM-AL+YOLO"], MARKERS["MG-SAM-AL+YOLO"])

    x, y = build_series(avg_vanilla_sam, "method", VANILLA_SAM_METHOD_KEY)
    plot_series(ax2, x, y, VANILLA_SAM_LABEL, COLORS[VANILLA_SAM_LABEL], MARKERS[VANILLA_SAM_LABEL])

    ax2.set_xlabel("Number of labeled objects")
    ax2.set_ylabel("Average AP50 bbox (%)")
    ax2.set_title("MG-SAM-AL+YOLO vs. MG-SAM (zero-shot)")
    ax2.yaxis.set_minor_locator(MultipleLocator(5))
    ax2.grid(True, which="major", alpha=0.4)
    ax2.grid(True, which="minor", axis="y", alpha=0.15)
    ax2.set_xticks(LABEL_COUNTS)
    ax2.legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    plt.savefig(OUTPUT_FILE, dpi=300)
    print(f"Saved figure to {OUTPUT_FILE}")

    # quick coverage report, in case some (method, n_labeled_objects) points are missing
    for label, method_key in {**RUNS_METHOD_KEY, **CSV_METHOD_KEY}.items():
        src = avg_csv if method_key in CSV_METHOD_KEY.values() else avg_runs
        present = sorted(src[src["method"] == method_key]["n_labeled_objects"].tolist())
        missing = [n for n in LABEL_COUNTS if n not in present]
        if missing:
            print(f"  [warning] {label}: missing points for n_labeled_objects={missing}")
    present = sorted(avg_vanilla_sam[avg_vanilla_sam["method"] == VANILLA_SAM_METHOD_KEY]["n_labeled_objects"].tolist())
    missing = [n for n in LABEL_COUNTS if n not in present]
    if missing:
        print(f"  [warning] {VANILLA_SAM_LABEL}: missing points for n_labeled_objects={missing}")


if __name__ == "__main__":
    main()
