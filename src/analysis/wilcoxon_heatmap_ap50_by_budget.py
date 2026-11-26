"""
Pairwise Wilcoxon signed-rank tests on per-dataset AP50 (14 object-detection
datasets), for the five label-efficient auto-labeling methods, one 5x5 matrix
per manual labeling budget (20 / 40 / 80 / 160 labeled objects), laid out 2x2.

Each cell (row i, col j) tests  method_i  vs  method_j :
    * two-sided Wilcoxon signed-rank test on the 14 paired AP50 values
    * cell colour:  green  -> statistically significant (raw p < 0.05)
                    red    -> not significant
    * cell text: raw p, and the sign of the median AP50 difference
      (row > col: "+" ; row < col: "-"); a star (*) marks pairs still
      significant after Holm correction over the 10 comparisons in the panel.

Data sources (per-dataset AP50, averaged over the 3 repeats):
    results_summary.csv                    -> PPL / PPL-KCG / MG-SAM-AL
    results_summary_per_run-PPL-KD_UT.csv  -> PPL-KD / UTv2
crack-seg is excluded (instance segmentation) -> 14 datasets.
"""

import re
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

SUMMARY_CSV = Path("results_summary.csv")
PERRUN_CSV = Path("results_summary_per_run-PPL-KD_UT.csv")
OUT_PNG = Path("outputs/wilcoxon_heatmap_ap50_by_budget.png")
OUT_PNG_ROOT = Path("wilcoxon_heatmap_ap50_by_budget.png")
OUT_TEX = Path("outputs/wilcoxon_heatmap_ap50_by_budget.tex")
OUT_CSV = Path("outputs/wilcoxon_pairwise_ap50_by_budget.csv")

BUDGETS = [20, 40, 80, 160]
ALPHA = 0.05

# fixed order: overall (budget-averaged) mean rank, best first
METHODS = ["MG-SAM-AL+YOLO", "PPL-KD+YOLO", "PPL+YOLO", "PPL-KCG+YOLO", "UTv2+YOLO"]
SHORT = {
    "MG-SAM-AL+YOLO": "MG-SAM-AL",
    "PPL-KD+YOLO": "PPL-KD",
    "PPL+YOLO": "PPL",
    "PPL-KCG+YOLO": "PPL-KCG",
    "UTv2+YOLO": "UTv2",
}

DATASET_MAP = {
    "bee_subset_1": "bee",
    "african-wildlife_buffalo": "buffalo",
    "african-wildlife_elephant": "elephant",
    "african-wildlife_rhino": "rhino",
    "african-wildlife_zebra": "zebra",
    "construction-ppe_vest": "vest",
    "wheat_arvalis_1": "wheat1",
    "wheat_arvalis_3": "wheat2",
    "wheat_ethz_1": "wheat3",
    "wheat_rres_1": "wheat4",
    "homeobjects_chair": "chair",
    "homeobjects_table": "table",
    "homeobjects_potted_plant": "plant",
    "homeobjects_lamp": "lamp",
}
OD_DATASETS = sorted(DATASET_MAP.values())


def load_data():
    df = pd.read_csv(SUMMARY_CSV)
    name = {"PPL": "PPL+YOLO", "PPL+KCG": "PPL-KCG+YOLO", "SAM": "MG-SAM-AL+YOLO"}
    pat = re.compile(r"^(PPL\+KCG|PPL|SAM)\\_(20|40|80|160)$")
    rows = []
    for _, r in df.iterrows():
        m = pat.match(str(r["method"]))
        if m and r["dataset"] in OD_DATASETS:
            rows.append(
                dict(
                    dataset=r["dataset"],
                    method=name[m.group(1)],
                    budget=int(m.group(2)),
                    AP50=float(r["AP50_mean"]) * 100,
                )
            )
    dpr = pd.read_csv(PERRUN_CSV)
    name2 = {"weak_yolo_kd": "PPL-KD+YOLO", "weak_yolo_ub": "UTv2+YOLO"}
    for _, r in dpr.iterrows():
        if r["method"] in name2 and DATASET_MAP.get(r["dataset"]):
            rows.append(
                dict(
                    dataset=DATASET_MAP[r["dataset"]],
                    method=name2[r["method"]],
                    budget=int(r["n_labels"]),
                    AP50=float(str(r["AP50"]).split("±")[0]) * 100,
                )
            )
    return pd.DataFrame(rows)


def holm(pvals):
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(running, 1.0)
    return adj


C_SIG = "#66bd63"  # green  -> significant
C_NS = "#f46d43"  # red    -> not significant
C_DIAG = "#d9d9d9"


def panel(ax, wide, budget):
    k = len(METHODS)
    praw = np.full((k, k), np.nan)
    mdiff = np.full((k, k), np.nan)
    pairs = list(combinations(range(k), 2))
    plist = []
    for i, j in pairs:
        _, p = wilcoxon(wide[METHODS[i]].values, wide[METHODS[j]].values)
        plist.append(p)
    padj = holm(plist)

    padj_full, records = {}, []
    for (i, j), p, pa in zip(pairs, plist, padj):
        md = float(np.median(wide[METHODS[i]].values - wide[METHODS[j]].values))
        praw[i, j] = praw[j, i] = p
        mdiff[i, j] = md
        mdiff[j, i] = -md
        padj_full[(i, j)] = padj_full[(j, i)] = pa
        records.append(
            dict(
                budget=budget,
                method_row=METHODS[i],
                method_col=METHODS[j],
                median_AP50_diff=round(md, 2),
                wilcoxon_p=p,
                holm_p=pa,
                significant_raw=bool(p < ALPHA),
                significant_holm=bool(pa < ALPHA),
            )
        )

    rgb = np.zeros((k, k, 3))
    for i in range(k):
        for j in range(k):
            if i == j:
                rgb[i, j] = plt.matplotlib.colors.to_rgb(C_DIAG)
            else:
                rgb[i, j] = plt.matplotlib.colors.to_rgb(C_SIG if praw[i, j] < ALPHA else C_NS)
    ax.imshow(rgb)

    ax.set_xticks(range(k))
    ax.set_yticks(range(k))
    ax.set_xticklabels([SHORT[m] for m in METHODS], rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels([SHORT[m] for m in METHODS], fontsize=8)
    ax.set_xticks(np.arange(-0.5, k, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, k, 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.5)
    ax.tick_params(which="minor", length=0)

    for i in range(k):
        for j in range(k):
            if i == j:
                continue
            p = praw[i, j]
            star = "*" if padj_full[(i, j)] < ALPHA else ""
            sign = "+" if mdiff[i, j] > 0 else "−"
            ptxt = f"{p:.3f}" if p >= 5e-4 else f"{p:.0e}"
            ax.text(
                j,
                i,
                f"{sign}\n{ptxt}{star}",
                ha="center",
                va="center",
                fontsize=7.2,
                fontweight="bold" if star else "normal",
                color="black",
            )
    ax.set_title(f"Budget = {budget} labeled objects", fontsize=10.5, fontweight="bold")
    return records


def main():
    data = load_data()
    fig, axes = plt.subplots(2, 2, figsize=(9.8, 9.8))
    all_records = []
    for ax, budget in zip(axes.ravel(), BUDGETS):
        wide = data[data.budget == budget].pivot(index="dataset", columns="method", values="AP50")
        wide = wide[METHODS].dropna()
        assert wide.shape == (14, 5), f"budget {budget}: {wide.shape}"
        all_records += panel(ax, wide, budget)

    fig.suptitle(
        "Pairwise Wilcoxon signed-rank tests on AP50 (14 object-detection datasets)",
        fontsize=11.5,
        y=0.995,
        fontweight="bold",
    )
    handles = [
        plt.matplotlib.patches.Patch(facecolor=C_SIG, label="significant  (Wilcoxon $p < 0.05$)"),
        plt.matplotlib.patches.Patch(facecolor=C_NS, label="not significant  ($p \\geq 0.05$)"),
        plt.matplotlib.patches.Patch(
            facecolor="white",
            edgecolor="0.4",
            label="cell: sign of median $\\Delta$AP50 (row$-$col) and raw $p$;  * = significant after Holm correction",
        ),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=1, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 0.005))
    fig.tight_layout(rect=[0, 0.09, 1, 0.95])

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(OUT_PNG_ROOT, dpi=300, bbox_inches="tight")
    print(f"saved {OUT_PNG}")

    out = pd.DataFrame(all_records)
    out.to_csv(OUT_CSV, index=False)
    print(out.to_string(index=False))

    tex = r"""\begin{figure}[!h]
  \centering
  \includegraphics[width=\linewidth]{images/wilcoxon_heatmap_ap50_by_budget.png}
  \caption{Pairwise two-sided Wilcoxon signed-rank tests on AP50 between the
  five label-efficient auto-labeling methods, computed on the 14
  object-detection datasets (per-dataset AP50 averaged over the three repeats),
  shown separately for each manual labeling budget. Green cells mark pairs with
  a statistically significant AP50 difference (raw Wilcoxon $p < 0.05$), red
  cells non-significant pairs. Each cell shows the sign of the median AP50
  difference (row minus column) and the raw $p$-value; a star marks pairs that
  remain significant at $\alpha=0.05$ after Holm correction over the ten
  comparisons within the panel.}
  \label{fig:wilcoxon_heatmap_ap50_by_budget}
\end{figure}
"""
    OUT_TEX.write_text(tex, encoding="utf-8")
    print(f"saved {OUT_TEX}\n\n{tex}")


if __name__ == "__main__":
    main()
