"""
Summary of the DINOv2 diversity analysis (output of src.analysis.diversity_dino_embeddings).

To make datasets comparable, every diversity value is divided by the dataset-level reference:
    image level  - diversity of the labeled images / diversity of all train + val images,
    object level - diversity of the pseudo-labels  / diversity of the ground-truth objects
                   of the train split.
A ratio > 1 means a more diverse set than the dataset itself. Ratios are averaged over the
3 repeats per dataset and then reported as mean +- std over the 14 object-detection datasets.

    uv run python -m src.analysis.summarize_diversity
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

BUDGETS = [20, 40, 80, 160]


COLS = ["ratio", "ratio_tp", "precision", "recall", "diversity", "diversity_tp"]
KEYS = ["level", "source", "budget", "dataset"]
METHODS = ["PPL", "PPL-KCG", "MG-SAM-AL"]


def per_repeat_ratios(raw: pd.DataFrame) -> pd.DataFrame:
    ref_img = raw[(raw.level == "image") & (raw.source == "dataset")].set_index("dataset")["diversity"]
    ref_obj = raw[(raw.level == "object") & (raw.source == "GT")].set_index("dataset")["diversity"]
    d = raw[raw.budget.notna()].copy()
    ref = d.apply(lambda r: (ref_img if r.level == "image" else ref_obj)[r.dataset], axis=1)
    d["ratio"] = d["diversity"] / ref
    d["ratio_tp"] = d["diversity_tp"] / ref
    d["budget"] = d["budget"].astype(int)
    return d


def ratios(raw: pd.DataFrame) -> pd.DataFrame:
    # average repeats per dataset first
    return per_repeat_ratios(raw).groupby(KEYS, as_index=False)[COLS].mean()


def fmt(m, s, nd=2):
    return f"{m:.{nd}f}{{\\scriptsize$\\pm${s:.{nd}f}}}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("outputs/diversity_dino_raw.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = ap.parse_args()

    raw = pd.read_csv(args.raw)
    per_ds = ratios(raw)
    per_ds.to_csv(args.out_dir / "diversity_dino_per_dataset.csv", index=False)
    agg = per_ds.drop(columns="dataset").groupby(["level", "source", "budget"]).agg(["mean", "std"])
    pd.set_option("display.width", 250)
    print(agg.round(3).to_string())

    ref = raw[raw.budget.isna()].pivot(index="dataset", columns="level", values="diversity")
    print("\nDataset-level reference diversity (image: all images, object: GT objects):")
    print(ref.round(3).to_string())

    # LaTeX: both tables share one layout - one row per method, the same metric columns
    # (labeled-image diversity is that of random selection for PPL and MG-SAM-AL, KCG for PPL-KCG)
    def method_rows(stats: pd.DataFrame, key) -> list[str]:
        """stats indexed by (level, source, *key); returns the 3 method rows (without the group cells)."""
        out = []
        for m in METHODS:
            src = {"image": "PPL" if m == "MG-SAM-AL" else m, "object": m}  # MG-SAM-AL shares PPL's random selection

            def g(lvl, col, src=src):
                row = stats.loc[(lvl, src[lvl], *key)]
                return fmt(row[(col, "mean")], row[(col, "std")])
            cells = [m, g("image", "ratio")] + [g("object", c) for c in ("ratio", "ratio_tp", "precision", "recall")]
            out.append(" & ".join(cells) + r" \\")
        return out

    def grouped(groups: list[tuple[list[str], list[str]]]) -> str:
        """groups: (multirow cells, method rows) -> LaTeX body with a midrule between groups."""
        blocks = []
        for lead, rows in groups:
            first = " & ".join(rf"\multirow{{{len(rows)}}}{{*}}{{{c}}}" for c in lead)
            pad = " & ".join("" for _ in lead) + " "
            blocks.append("\n".join(["    " + first + " & " + rows[0]] + ["    " + pad + "& " + r for r in rows[1:]]))
        return "\n    \\midrule\n".join(blocks)

    # Table: mean +- std over the 14 datasets (repeats averaged per dataset first), all budgets
    tex = grouped([([str(b)], method_rows(agg, (b,))) for b in BUDGETS])
    (args.out_dir / "diversity_dino_table_rows.tex").write_text(tex, encoding="utf-8")
    print("\n" + tex)

    # Table: per dataset for the largest budget, mean +- std over the 3 repeats
    # (the reference is computed once per dataset, so it has no std)
    b = 160
    rep = per_repeat_ratios(raw)
    p_ds = rep[rep.budget == b].groupby(["level", "source", "dataset"])[COLS].agg(["mean", "std"])
    tex_ds = grouped([([ds, f"{ref.loc[ds, 'image']:.2f}", f"{ref.loc[ds, 'object']:.2f}"], method_rows(p_ds, (ds,)))
                      for ds in sorted(ref.index)])
    (args.out_dir / f"diversity_dino_per_dataset_{b}.tex").write_text(tex_ds, encoding="utf-8")
    print("\n" + tex_ds)


if __name__ == "__main__":
    main()
