"""
Bootstrap effect-size comparison of MG-SAM-AL+YOLO against each label-efficient
baseline (PPL, PPL-KCG, PPL-KD, UTv2), separately for every labeling budget.

For each budget and baseline, the paired per-dataset differences
    d_k = AP50(MG-SAM-AL, k) - AP50(baseline, k),   k = 1..14 OD datasets
(AP50 of each dataset averaged over the three repeats) are summarized by:

    * mean d with a 95% percentile bootstrap CI,
    * median d,
    * win / tie / loss counts (tie: |d| < TIE_PP AP50 points),
    * matched-pairs rank-biserial correlation (Kerby, 2014) with a 95% CI.

The bootstrap (Efron & Tibshirani, 1993) resamples the 14 datasets with replacement
N_BOOT times; the CI bounds are the 250th and 9750th of the 10000 sorted values.
Nothing is trained or inferred: only the tabulated per-dataset AP50 values are used.

The matched-pairs rank-biserial correlation is the simple difference formula
    r = (R+ - R-) / (R+ + R-),
where R+ (R-) is the sum of the ranks of |d| for positive (negative) differences;
zero differences are dropped and tied |d| receive average ranks (Wilcoxon convention).

Data sources:
    <runs-root>/<dataset>/{sam, weak_yolo_v2, weak_yolo_al}/obj_*/repeat_*/eval_test/test_metrics.json
        -> MG-SAM-AL / PPL / PPL-KCG (budget = 2 x obj_n)
    <kd-csv> (per-dataset mean +- std over 3 repeats)
        -> PPL-KD / UTv2

Usage:
    uv run python -m src.analysis.bootstrap_effect_size_by_budget \
        --runs-root C:/projects/labelcv/runs --kd-csv results_summary_per_run-PPL-KD_UT.csv
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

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
RUN_METHODS = {"sam": "MG-SAM-AL", "weak_yolo_v2": "PPL", "weak_yolo_al": "PPL-KCG"}
CSV_METHODS = {"weak_yolo_kd": "PPL-KD", "weak_yolo_ub": "UTv2"}
PROPOSED = "MG-SAM-AL"
BASELINES = ["PPL", "PPL-KCG", "PPL-KD", "UTv2"]
BUDGETS = [20, 40, 80, 160]

N_BOOT = 10_000
TIE_PP = 0.5  # |d| below this many AP50 points counts as a tie
SEED = 2026


def load_ap50(runs_root: Path, kd_csv: Path) -> pd.DataFrame:
    """Per-dataset AP50 (%) averaged over repeats -> long frame (dataset, method, budget, AP50)."""
    rows = []
    for folder, method in RUN_METHODS.items():
        for p in runs_root.glob(f"*/{folder}/obj_*/repeat_*/eval_test/test_metrics.json"):
            dataset = p.parts[-6]
            if dataset not in DATASET_MAP:
                continue
            n_obj = int(re.search(r"obj_(\d+)", p.parts[-4]).group(1))
            ap50 = json.loads(p.read_text())["metrics/mAP50(B)"]
            rows.append(dict(dataset=DATASET_MAP[dataset], method=method, budget=2 * n_obj, AP50=100 * ap50))
    df = pd.DataFrame(rows)
    counts = df.groupby(["dataset", "method", "budget"]).size()
    assert (counts == 3).all(), counts[counts != 3]
    df = df.groupby(["dataset", "method", "budget"], as_index=False)["AP50"].mean()

    kd = pd.read_csv(kd_csv)
    kd = kd[kd["method"].isin(CSV_METHODS) & kd["dataset"].isin(DATASET_MAP)]
    kd_rows = pd.DataFrame(
        dict(
            dataset=kd["dataset"].map(DATASET_MAP),
            method=kd["method"].map(CSV_METHODS),
            budget=kd["n_labels"].astype(int),
            AP50=100 * kd["AP50"].astype(str).str.split("±").str[0].astype(float),
        )
    )
    return pd.concat([df, kd_rows], ignore_index=True)


def rank_biserial(d: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation (simple difference formula)."""
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    ranks = rankdata(np.abs(d))
    r_plus, r_minus = ranks[d > 0].sum(), ranks[d < 0].sum()
    return float((r_plus - r_minus) / (r_plus + r_minus))


def summarize_pair(d: np.ndarray, rng: np.random.Generator) -> dict:
    n = d.size
    idx = rng.integers(0, n, size=(N_BOOT, n))
    boot = d[idx]
    boot_mean = np.sort(boot.mean(axis=1))
    boot_r = np.sort(np.array([rank_biserial(b) for b in boot]))
    lo, hi = int(0.025 * N_BOOT) - 1, int(0.975 * N_BOOT) - 1  # 250th and 9750th sorted values
    return dict(
        mean=d.mean(),
        mean_lo=boot_mean[lo],
        mean_hi=boot_mean[hi],
        median=float(np.median(d)),
        win=int((d >= TIE_PP).sum()),
        tie=int((np.abs(d) < TIE_PP).sum()),
        loss=int((d <= -TIE_PP).sum()),
        rbc=rank_biserial(d),
        rbc_lo=boot_r[lo],
        rbc_hi=boot_r[hi],
    )


def to_latex(res: pd.DataFrame) -> str:
    lines = [
        r"\begin{tabular}{@{}llcccc@{}}",
        r"\toprule",
        r"Budget & Baseline & Mean $\Delta$AP50 [95\% CI] & Median $\Delta$AP50 & W/T/L & $r_{rb}$ [95\% CI] \\",
        r"\midrule",
    ]
    for b in BUDGETS:
        sub = res[res.budget == b]
        for i, (_, r) in enumerate(sub.iterrows()):
            first = rf"\multirow{{{len(sub)}}}{{*}}{{{b}}}" if i == 0 else ""
            lines.append(
                f"{first} & {r.baseline} & ${r['mean']:+.1f}$ [{r.mean_lo:.1f}, {r.mean_hi:.1f}] & "
                f"${r['median']:+.1f}$ & {r.win}/{r.tie}/{r.loss} & "
                f"${r.rbc:.2f}$ [{r.rbc_lo:.2f}, {r.rbc_hi:.2f}] \\\\"
            )
        lines.append(r"\midrule" if b != BUDGETS[-1] else r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", type=Path, default=Path("runs"))
    ap.add_argument("--kd-csv", type=Path, default=Path("results_summary_per_run-PPL-KD_UT.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = ap.parse_args()

    data = load_ap50(args.runs_root, args.kd_csv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.out_dir / "ap50_per_dataset_by_budget.csv", index=False)

    rng = np.random.default_rng(SEED)
    records = []
    for b in BUDGETS:
        wide = data[data.budget == b].pivot(index="dataset", columns="method", values="AP50")
        assert wide.shape[0] == 14 and wide[[PROPOSED, *BASELINES]].notna().all().all(), wide
        for base in BASELINES:
            d = (wide[PROPOSED] - wide[base]).to_numpy()
            records.append(dict(budget=b, baseline=base, **summarize_pair(d, rng)))

    res = pd.DataFrame(records)
    res.to_csv(args.out_dir / "bootstrap_effect_size_by_budget.csv", index=False)
    tex = to_latex(res)
    (args.out_dir / "bootstrap_effect_size_by_budget.tex").write_text(tex, encoding="utf-8")
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))
    print("\nMean AP50 over 14 OD datasets:")
    print(data.groupby(["budget", "method"])["AP50"].mean().unstack().round(1))
    print("\n" + tex)


if __name__ == "__main__":
    main()
