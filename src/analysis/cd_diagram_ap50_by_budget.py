"""
Critical-difference (CD) diagrams (Demsar, 2006) for AP50 across the 14
object-detection datasets, one Friedman test per manual labeling budget
(20 / 40 / 80 / 160 labeled objects), laid out as a 2x2 matrix.

Methods compared (the five label-efficient auto-labelers):
    PPL+YOLO, PPL-KCG+YOLO, PPL-KD+YOLO, UTv2+YOLO, MG-SAM-AL+YOLO

Per budget:
    * omnibus Friedman test  (scipy.stats.friedmanchisquare)
    * Nemenyi post-hoc critical difference
          CD = q_alpha * sqrt(k (k + 1) / (6 N))
      with q_alpha the studentized-range value / sqrt(2) at alpha = 0.05.
    * methods whose mean ranks differ by < CD are joined by a bar.

Data sources (per-dataset AP50, already averaged over the 3 repeats):
    * results_summary.csv                       -> PPL / PPL-KCG / MG-SAM-AL
    * results_summary_per_run-PPL-KD_UT.csv     -> PPL-KD / UTv2
The crack-seg dataset is excluded (instance-segmentation task), leaving 14
object-detection datasets, matching src/analysis/plot_ap50_vs_labeled_objects.py.
"""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare

SUMMARY_CSV = Path("results_summary.csv")
PERRUN_CSV = Path("results_summary_per_run-PPL-KD_UT.csv")
OUT_PNG = Path("outputs/cd_diagram_ap50_by_budget.png")
OUT_PNG_ROOT = Path("cd_diagram_ap50_by_budget.png")
OUT_TEX = Path("outputs/cd_diagram_ap50_by_budget.tex")
OUT_STATS = Path("outputs/cd_diagram_ap50_by_budget_stats.csv")

BUDGETS = [20, 40, 80, 160]
ALPHA = 0.05

METHODS = ["PPL+YOLO", "PPL-KCG+YOLO", "PPL-KD+YOLO", "UTv2+YOLO", "MG-SAM-AL+YOLO"]

# long -> short dataset names (crack-seg deliberately absent -> dropped)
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
OD_DATASETS = sorted(DATASET_MAP.values())  # 14

# studentized range statistic / sqrt(2) for the two-tailed Nemenyi test,
# infinite degrees of freedom, alpha = 0.05  (Demsar 2006, Table 5)
NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def load_summary_methods():
    """PPL / PPL-KCG / MG-SAM-AL: per-dataset AP50 (%) from results_summary.csv."""
    df = pd.read_csv(SUMMARY_CSV)
    name = {"PPL": "PPL+YOLO", "PPL+KCG": "PPL-KCG+YOLO", "SAM": "MG-SAM-AL+YOLO"}
    rows = []
    pat = re.compile(r"^(PPL\+KCG|PPL|SAM)\\_(20|40|80|160)$")
    for _, r in df.iterrows():
        m = pat.match(str(r["method"]))
        if not m or r["dataset"] not in OD_DATASETS:
            continue
        rows.append(
            {
                "dataset": r["dataset"],
                "method": name[m.group(1)],
                "budget": int(m.group(2)),
                "AP50": float(r["AP50_mean"]) * 100.0,
            }
        )
    return pd.DataFrame(rows)


def load_perrun_methods():
    """PPL-KD / UTv2: per-dataset AP50 (%) from the per-run CSV (mean +/- std)."""
    df = pd.read_csv(PERRUN_CSV)
    name = {"weak_yolo_kd": "PPL-KD+YOLO", "weak_yolo_ub": "UTv2+YOLO"}
    rows = []
    for _, r in df.iterrows():
        if r["method"] not in name:
            continue
        ds = DATASET_MAP.get(r["dataset"])
        if ds is None:
            continue
        ap50 = float(str(r["AP50"]).split("±")[0].strip()) * 100.0
        rows.append({"dataset": ds, "method": name[r["method"]], "budget": int(r["n_labels"]), "AP50": ap50})
    return pd.DataFrame(rows)


def nemenyi_cd(k, n, alpha=0.05):
    q = NEMENYI_Q05[k]
    return q * np.sqrt(k * (k + 1) / (6.0 * n))


def cliques(avg_ranks, cd):
    """Maximal groups of methods (indices into a rank-sorted list) with
    max-min average rank <= CD; used to draw the horizontal bars."""
    order = np.argsort(avg_ranks)
    r = np.asarray(avg_ranks)[order]
    groups = []
    for i in range(len(r)):
        j = i
        while j + 1 < len(r) and r[j + 1] - r[i] <= cd:
            j += 1
        if j > i:
            groups.append((i, j))
    # drop groups fully contained in another
    maximal = [g for g in groups if not any(o != g and o[0] <= g[0] and g[1] <= o[1] for o in groups)]
    return order, maximal


def draw_cd(ax, names, avg_ranks, cd, title):
    k = len(names)
    order = np.argsort(avg_ranks)
    names_s = [names[i] for i in order]
    ranks_s = np.asarray(avg_ranks)[order]

    lo, hi = 1, k
    ax.set_xlim(lo - 0.5, hi + 0.5)
    ax.set_ylim(0.02, 1.12)
    ax.axis("off")

    axis_y = 0.66
    ax.plot([lo, hi], [axis_y, axis_y], "k-", lw=1.2, zorder=1)
    for x in range(lo, hi + 1):
        ax.plot([x, x], [axis_y, axis_y + 0.03], "k-", lw=1.2)
        ax.text(x, axis_y + 0.10, str(x), ha="center", va="center", fontsize=9)

    # CD ruler
    ax.plot([lo, lo + cd], [axis_y + 0.24, axis_y + 0.24], "k-", lw=1.6)
    for x in (lo, lo + cd):
        ax.plot([x, x], [axis_y + 0.21, axis_y + 0.27], "k-", lw=1.6)
    ax.text(lo + cd / 2, axis_y + 0.33, f"CD = {cd:.2f}", ha="center", va="center", fontsize=8.5)

    n_left = (k + 1) // 2
    label_fs = 8.5
    for rank_pos, (nm, rk) in enumerate(zip(names_s, ranks_s)):
        left_side = rank_pos < n_left
        row = rank_pos if left_side else (k - 1 - rank_pos)
        y_lab = axis_y - 0.14 - 0.135 * row
        x_end = lo - 0.45 if left_side else hi + 0.45
        ha = "right" if left_side else "left"
        ax.plot([rk, rk], [axis_y, y_lab], "k-", lw=1.0)
        ax.plot([rk, x_end], [y_lab, y_lab], "k-", lw=1.0)
        ax.text(
            x_end + (-0.08 if left_side else 0.08), y_lab, f"{nm}  ({rk:.2f})", ha=ha, va="center", fontsize=label_fs
        )

    _, groups = cliques(avg_ranks, cd)
    bar_y = axis_y - 0.055
    for gi, (a, b) in enumerate(groups):
        yy = bar_y - 0.028 * gi
        ax.plot([ranks_s[a] - 0.03, ranks_s[b] + 0.03], [yy, yy], "k-", lw=3.2, solid_capstyle="round")

    ax.text((lo + hi) / 2, 0.12, title, ha="center", va="center", fontsize=10.5, fontweight="bold")


def main():
    data = pd.concat([load_summary_methods(), load_perrun_methods()], ignore_index=True)

    stats_rows = []
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.0))

    for ax, budget in zip(axes.ravel(), BUDGETS):
        sub = data[data["budget"] == budget]
        wide = sub.pivot(index="dataset", columns="method", values="AP50")
        wide = wide[METHODS].dropna()
        assert wide.shape == (14, 5), f"budget {budget}: got {wide.shape}, expected (14, 5)"

        # rank per dataset: 1 = best (highest AP50)
        ranks = wide.rank(axis=1, ascending=False, method="average")
        avg_ranks = ranks.mean(axis=0).reindex(METHODS).values

        chi2, p = friedmanchisquare(*[wide[m].values for m in METHODS])
        k, n = 5, 14
        cd = nemenyi_cd(k, n, ALPHA)

        p_str = f"{p:.4f}" if p >= 1e-4 else f"{p:.1e}".replace("e-0", "e-")
        title = f"Budget = {budget} labeled objects\n$\\chi^2$({k - 1}) = {chi2:.2f},  p = {p_str}"
        draw_cd(ax, METHODS, avg_ranks, cd, title)

        stats_rows.append(
            {
                "budget": budget,
                "n_datasets": n,
                "k_methods": k,
                "friedman_chi2": round(chi2, 3),
                "friedman_df": k - 1,
                "friedman_p": p,
                "nemenyi_CD": round(cd, 3),
                **{f"rank_{m}": round(v, 3) for m, v in zip(METHODS, avg_ranks)},
            }
        )

    fig.suptitle(
        "Critical-difference diagrams — AP50 over 14 object-detection datasets (Friedman + Nemenyi, $\\alpha$ = 0.05)",
        fontsize=12,
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300)
    fig.savefig(OUT_PNG_ROOT, dpi=300)
    print(f"saved {OUT_PNG}")

    stats = pd.DataFrame(stats_rows)
    stats.to_csv(OUT_STATS, index=False)
    print(stats.to_string(index=False))

    tex = r"""\begin{figure}[!h]
  \centering
  \includegraphics[width=\linewidth]{images/cd_diagram_ap50_by_budget.png}
  \caption{Critical-difference diagrams of AP50 for the five label-efficient
  auto-labeling methods, computed per object-detection dataset and averaged
  over the 14 datasets, shown separately for each manual labeling budget
  (20/40/80/160 labeled objects). Each panel reports an omnibus Friedman test;
  methods connected by a horizontal bar are not significantly different under
  the Nemenyi post-hoc test ($\alpha = 0.05$, $\mathrm{CD} = %.2f$). Lower
  average rank (further left) is better.}
  \label{fig:cd_diagram_ap50_by_budget}
\end{figure}
""" % nemenyi_cd(5, 14, ALPHA)
    OUT_TEX.write_text(tex, encoding="utf-8")
    print(f"saved {OUT_TEX}")
    print("\n" + tex)


if __name__ == "__main__":
    main()
