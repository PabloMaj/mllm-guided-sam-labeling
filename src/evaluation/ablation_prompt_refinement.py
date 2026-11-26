"""
Ablation study for RQ3: is iterative refinement of the filtering prompt necessary?

Three variants of the filtering prompt are compared by direct (zero-shot) SAM
inference on the test set, using exactly the same evaluation pipeline as MG-SAM
(src/evaluation/foundation_model_evaluation.py: SAM3 with conf=0.01, bbox AP50 via
pycocotools):

  (a) class name   - name of the class from the dataset (e.g. "bee"); does not
                     depend on the labeling budget or repeat -> evaluated once
                     per dataset,
  (b) first prompt - description from the FIRST MLLM iteration, without any
                     refinement (history.json, entry "1.0"; if the first MLLM
                     call failed, e.g. "timeout"/"llm-error", the first valid
                     ".0" entry of a later iteration is taken),
  (c) refined      - best prompt after iterative refinement (= MG-SAM, already
                     computed in runs/<ds>/vanilla_sam/...).

Stages (--stage):
  prompts   - only print/save the selected prompts (no GPU needed),
  run       - evaluate (a) and (b) with SAM on the test sets (resumable),
  val       - score (a) on the validation subsets with the prompt-refinement
              procedure (run as a separate command, after/before 'run'),
  summarize - collect (a)/(b)/(c), write CSV + LaTeX tables + Wilcoxon tests,
  all       - prompts + run + summarize (default).

Usage (from the repository root):
  python -m src.evaluation.ablation_prompt_refinement --stage all
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "datasets"
RUNS_DIR = ROOT / "runs"
OUT_DIR = ROOT / "outputs" / "ablation_prompt_refinement"
SAM_WEIGHTS = ROOT / "resources" / "sam3.pt"

# (dataset dir, label used in the paper, task, class name used for variant (a))
DATASETS = [
    ("bee_subset_1", "bee", "OD", "bee"),
    ("african-wildlife_buffalo", "buffalo", "OD", "buffalo"),
    ("homeobjects_chair", "chair", "OD", "chair"),
    ("crack-seg", "crack", "IS", "crack"),
    ("african-wildlife_elephant", "elephant", "OD", "elephant"),
    ("homeobjects_lamp", "lamp", "OD", "lamp"),
    ("homeobjects_potted_plant", "plant", "OD", "potted plant"),
    ("african-wildlife_rhino", "rhino", "OD", "rhino"),
    ("homeobjects_table", "table", "OD", "table"),
    ("construction-ppe_vest", "vest", "OD", "vest"),
    # GWHD class name: "spike" in data.yaml, "wheat head" used as the class-name prompt
    ("wheat_arvalis_1", "wheat1", "OD", "wheat head"),
    ("wheat_arvalis_3", "wheat2", "OD", "wheat head"),
    ("wheat_ethz_1", "wheat3", "OD", "wheat head"),
    ("wheat_rres_1", "wheat4", "OD", "wheat head"),
    ("african-wildlife_zebra", "zebra", "OD", "zebra"),
]

# obj_<n> directory (objects per subset) -> total labeling budget (train + val)
BUDGETS = {10: 20, 20: 40, 40: 80, 80: 160}
REPEATS = [(0, 42), (1, 43), (2, 44)]

VARIANTS = {
    "a": ("Class name", "ablation_class_name"),
    "b": ("First MLLM prompt", "ablation_first_prompt"),
    "c": ("Refined prompt", "vanilla_sam"),
}
VARIANT_HEADERS = {
    "a": r"\makecell{(a) Class\\name}",
    "b": r"\makecell{(b) First MLLM\\prompt}",
    "c": r"\makecell{(c) Refined\\prompt}",
}

# outputs of a failed MLLM call (older runs wrote "timeout", newer "llm-error")
INVALID_DESCS = {"", "timeout", "llm-error", "error"}


# ------------------------------------------------------------------
# Prompt selection
# ------------------------------------------------------------------
def run_dir(ds, obj_n, rep, seed):
    return RUNS_DIR / ds / "sam" / f"obj_{obj_n}" / f"repeat_{rep}_seed_{seed}"


def is_valid_desc(desc):
    d = (desc or "").strip().lower()
    return d not in INVALID_DESCS and re.search(r"[a-z]", d) is not None


def select_first_prompt(history):
    """First full MLLM description (entries "<iter>.0"; ".1", ".2", ... are the
    nouns extracted from it), skipping failed MLLM calls."""
    for entry in history:
        if entry["iter"].endswith(".0") and is_valid_desc(entry["desc"]):
            return entry["desc"].strip(), entry["iter"], float(entry["iou"])
    raise ValueError("no valid MLLM description in history")


def read_best_prompt(path):
    """best_prompt.txt -> (prompt, validation AP50)."""
    lines = [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    prompt = next(ln for ln in lines if not ln.startswith("BEST PROMPT") and not ln.startswith("AP50"))
    ap = next((float(ln.split(":")[1]) for ln in lines if ln.startswith("AP50")), np.nan)
    return prompt, ap


def collect_prompts():
    rows = []
    for ds, label, task, class_name in DATASETS:
        for obj_n, budget in BUDGETS.items():
            for rep, seed in REPEATS:
                rd = run_dir(ds, obj_n, rep, seed)
                history = json.loads((rd / "prompt_optimizer" / "history.json").read_text(encoding="utf-8"))
                b_prompt, b_iter, b_val = select_first_prompt(history)
                c_prompt, c_val = read_best_prompt(rd / "best_prompt.txt")
                common = dict(dataset=ds, label=label, task=task, budget=budget, obj_n=obj_n, repeat=rep, seed=seed)
                rows.append({**common, "variant": "a", "prompt": class_name, "source_iter": "", "val_ap50": np.nan})
                rows.append({**common, "variant": "b", "prompt": b_prompt, "source_iter": b_iter, "val_ap50": b_val})
                rows.append({**common, "variant": "c", "prompt": c_prompt, "source_iter": "", "val_ap50": c_val})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------
# Paths of the test metrics
# ------------------------------------------------------------------
def metrics_path(variant, ds, obj_n, rep, seed):
    if variant == "a":  # budget/repeat independent
        return RUNS_DIR / ds / VARIANTS["a"][1] / "eval_test" / "metrics.json"
    return (
        RUNS_DIR
        / ds
        / VARIANTS[variant][1]
        / f"obj_{obj_n}"
        / f"repeat_{rep}_seed_{seed}"
        / "eval_test"
        / "metrics.json"
    )


# ------------------------------------------------------------------
# Stage: run (SAM inference on the test set)
# ------------------------------------------------------------------
def stage_run(prompts, force=False):
    # imported lazily: the other stages do not need torch / ultralytics
    from tqdm import tqdm

    from src.evaluation.foundation_model_evaluation import DatasetLoader, Evaluator, FullEvaluator
    from src.models.sam_model import SamSingleton

    model = SamSingleton(model_path=str(SAM_WEIGHTS), conf_thresh=0.01, save_flag=False)
    evaluator = Evaluator(model, "sam")

    todo = prompts[prompts["variant"].isin(["a", "b"])]
    for ds, df_ds in todo.groupby("dataset", sort=False):
        test_ds = DatasetLoader(str(DATA_DIR / ds / "images" / "test"), str(DATA_DIR / ds / "labels" / "test"))
        cache = {}  # prompt -> metrics (SAM inference is deterministic)

        for _, r in df_ds.iterrows():
            out = metrics_path(r["variant"], ds, r["obj_n"], r["repeat"], r["seed"])
            if out.exists() and not force:
                continue
            prompt = r["prompt"]
            if prompt not in cache:
                print(f"\n[{ds}] variant=({r['variant']}) prompt='{prompt}'")
                preds = {
                    img: evaluator.predict_once(img, prompt, base_conf=0.01)
                    for img in tqdm(test_ds.image_paths, desc=f"{ds} | {prompt}")
                }
                cache[prompt] = FullEvaluator(preds, test_ds).evaluate()
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(cache[prompt], indent=4), encoding="utf-8")
            info = {
                "prompt": prompt,
                "source_iter": r["source_iter"],
                "val_ap50": None if pd.isna(r["val_ap50"]) else r["val_ap50"],
            }
            (out.parent / "prompt.json").write_text(json.dumps(info, indent=4), encoding="utf-8")
            print(f"  -> AP50={cache[prompt]['AP50Box']:.4f}  saved {out.relative_to(ROOT)}")


# ------------------------------------------------------------------
# Stage: val (validation score of the class name, variant (a))
# ------------------------------------------------------------------
def val_metrics_path_a(ds, obj_n, rep, seed):
    return RUNS_DIR / ds / VARIANTS["a"][1] / "val" / f"obj_{obj_n}" / f"repeat_{rep}_seed_{seed}" / "metrics.json"


def stage_val(prompts, force=False):
    """Scores the class name on the labeled validation subset of every MG-SAM-AL
    run with exactly the procedure used during prompt refinement
    (SAM3PromptOptimizer: SAM conf=0.25, DetectionMatchScore / SegmentationMatchScore from
    src/labeling/match_score.py), so that it is comparable with the validation scores of
    (b) and (c) stored in history.json / best_prompt.txt.
    Must run in a separate process from 'run' (SamSingleton is created with a
    different confidence threshold there)."""
    from src.data.loaders import load_images_and_labels
    from src.labeling.prompt_optimizer import SAM3PromptOptimizer

    optimizers = {}  # task -> optimizer (only its SAM inference + metric are used)
    a_rows = prompts[prompts["variant"] == "a"]
    for _, r in a_rows.iterrows():
        out = val_metrics_path_a(r["dataset"], r["obj_n"], r["repeat"], r["seed"])
        if out.exists() and not force:
            continue
        task = "segment" if r["task"] == "IS" else "detect"
        if task not in optimizers:
            optimizers[task] = SAM3PromptOptimizer(sam_model_path=str(SAM_WEIGHTS), llm_model="unused", task=task)
        opt = optimizers[task]

        val_dir = run_dir(r["dataset"], r["obj_n"], r["repeat"], r["seed"]) / "val"
        val_images, val_labels = load_images_and_labels(val_dir / "images", val_dir / "labels")
        score = opt._evaluate(val_images, val_labels, opt._predict_masks(val_images, r["prompt"]))

        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"prompt": r["prompt"], "val_ap50": score}, indent=4), encoding="utf-8")
        print(f"[{r['label']} | budget={r['budget']} | repeat={r['repeat']}] '{r['prompt']}' -> val={score:.4f}")


# ------------------------------------------------------------------
# Stage: summarize
# ------------------------------------------------------------------
def load_results(prompts):
    df = prompts.copy()
    # validation score of (a), computed by the 'val' stage
    for i, r in df[df["variant"] == "a"].iterrows():
        p = val_metrics_path_a(r["dataset"], r["obj_n"], r["repeat"], r["seed"])
        if p.exists():
            df.at[i, "val_ap50"] = json.loads(p.read_text())["val_ap50"]
    aps = []
    for _, r in df.iterrows():
        p = metrics_path(r["variant"], r["dataset"], r["obj_n"], r["repeat"], r["seed"])
        aps.append(json.loads(p.read_text())["AP50Box"] * 100 if p.exists() else np.nan)
    df["ap50"] = aps
    return df


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (m - k) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def is_best(value, best):
    """Bold rule: compare the values as displayed (1 decimal), so that ties in
    the table are all bolded."""
    # compare the formatted strings, i.e. exactly what is printed in the table;
    # round() differs between Python floats and numpy floats at .x5 values
    return not np.isnan(value) and f"{float(value):.1f}" == f"{float(best):.1f}"


def fmt(mean, std, show_std=True, bold=False):
    if np.isnan(mean):
        return "N/A"
    s = f"{mean:.1f}"
    if bold:
        s = rf"\textbf{{{s}}}"
    return s + (rf"{{\scriptsize$\pm${std:.1f}}}" if show_std else "")


def latex_escape(s):
    for a, b in [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\~{}"),
        ("^", r"\^{}"),
    ]:
        s = s.replace(a, b)
    return s


def per_dataset_stats(res):
    """mean/std (ddof=1) over the 3 repeats for every dataset x budget x variant."""
    return (
        res.groupby(["dataset", "label", "task", "budget", "variant"], sort=False)["ap50"]
        .agg(["mean", "std"])
        .reset_index()
    )


def table_per_dataset(stats, budget):
    st = stats[stats["budget"] == budget]
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{Ablation of iterative filtering-prompt refinement (RQ3): test AP50 (\%) of direct SAM "
        rf"inference for a total labeling budget of {budget} manually annotated objects, using (a) the class name "
        r"from the dataset, (b) the description from the first MLLM iteration without refinement, and (c) the "
        r"prompt after iterative refinement (MG-SAM). Values for (b) and (c) are mean $\pm$ std over 3 repeats; "
        r"(a) does not depend on the labeled samples and is deterministic. For crack (IS), bounding-box AP50 is "
        r"reported. The best value per row is in bold.}",
        rf"\label{{tab:ablation_prompt_ap50_{budget}}}",
        r"\begin{tabular}{l" + "c" * len(VARIANTS) + "}",
        r"\hline",
        "Dataset & " + " & ".join(VARIANT_HEADERS[v] for v in VARIANTS) + r" \\",
        r"\hline",
    ]
    for ds, label, task, _ in DATASETS:
        vals = {v: st[(st["dataset"] == ds) & (st["variant"] == v)][["mean", "std"]].values[0] for v in VARIANTS}
        best = max(m for m, _ in vals.values())
        cells = [fmt(m, s, show_std=(v != "a"), bold=is_best(m, best)) for v, (m, s) in vals.items()]
        lines.append(f"{label} ({task}) & " + " & ".join(cells) + r" \\")
    lines.append(r"\hline")
    od = st[st["task"] == "OD"].groupby("variant")[["mean", "std"]].mean()
    best = od["mean"].max()
    cells = [
        fmt(od.loc[v, "mean"], od.loc[v, "std"], show_std=(v != "a"), bold=is_best(od.loc[v, "mean"], best))
        for v in VARIANTS
    ]
    lines.append(r"Avg AP50 (OD) & " + " & ".join(cells) + r" \\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def table_by_budget(stats):
    od = stats[stats["task"] == "OD"].groupby(["budget", "variant"])[["mean", "std"]].mean()
    n_od = sum(t == "OD" for _, _, t, _ in DATASETS)
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{Ablation of iterative filtering-prompt refinement (RQ3): test AP50 (\%) of direct SAM inference "
        rf"vs.\ the manual labeling budget, averaged over 3 repeats and the {n_od} object-detection datasets "
        r"(mean $\pm$ std). Best per row in bold.}",
        r"\label{tab:ablation_prompt_ap50_budget}",
        r"\begin{tabular}{c" + "c" * len(VARIANTS) + "}",
        r"\hline",
        r"\makecell{\# labeled\\objects} & " + " & ".join(VARIANT_HEADERS[v] for v in VARIANTS) + r" \\",
        r"\hline",
    ]
    for budget in BUDGETS.values():
        best = max(od.loc[(budget, v), "mean"] for v in VARIANTS)
        cells = [
            fmt(
                od.loc[(budget, v), "mean"],
                od.loc[(budget, v), "std"],
                show_std=(v != "a"),
                bold=is_best(od.loc[(budget, v), "mean"], best),
            )
            for v in VARIANTS
        ]
        lines.append(f"{budget} & " + " & ".join(cells) + r" \\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def table_prompts(res, budget, metric="val"):
    """metric='val': validation score from the prompt-refinement stage (the
    criterion used to select the prompt); metric='test': test AP50 of direct SAM
    inference."""
    st = res[res["budget"] == budget].copy()
    col = "val_ap50" if metric == "val" else "ap50"
    if metric == "val":
        st[col] = st[col] * 100
        score_txt = (
            r"The validation score (\%) used to select the prompt during iterative refinement is given "
            r"in parentheses. It is computed on the labeled validation subset of each repeat as follows: "
            r"SAM predictions (confidence threshold 0.25) are matched one-to-one with the ground-truth "
            r"objects of an image (Hungarian matching on IoU), matched pairs with IoU $\geq$ 0.5 count as "
            r"true positives, the product of precision and recall is computed per image, and the result is "
            r"averaged over all validation images. Bounding-box IoU is used for the object-detection "
            r"datasets and mask IoU for crack"
        )
    else:
        score_txt = (
            r"The test AP50 (\%) of direct SAM inference with each prompt is given in parentheses "
            r"(bounding-box AP50 for crack; for (a), the result does not depend on the repeat)"
        )
    a_txt = (
        r"For all variants, the three repeats are listed one per line (R1--R3, each with its own "
        r"random selection of labeled samples)"
    )
    lines = [
        r"\begin{table*}[ht]",
        r"\centering",
        r"\small",
        r"\caption{Filtering prompts used in the ablation study for a total labeling budget of "
        rf"{budget} manually annotated objects: (a) class name from the dataset, (b) description from the first "
        rf"MLLM iteration without refinement, and (c) prompt after iterative refinement. {a_txt}. "
        rf"{score_txt}. Within each repeat, the best value among (a)--(c) is in bold (all in case of a tie).}}",
        rf"\label{{tab:ablation_prompts_{metric}_{budget}}}",
        r"\begin{tabular}{l" + "l" * len(VARIANTS) + "}",
        r"\hline",
        "Dataset & " + " & ".join(VARIANT_HEADERS[v] for v in VARIANTS) + r" \\",
        r"\hline",
    ]

    def entry(prompt, value, bold):
        val = "N/A" if pd.isna(value) else f"{value:.1f}"
        return f"{latex_escape(prompt)} ({rf'\textbf{{{val}}}' if bold else val})"

    for ds, label, _task, _class_name in DATASETS:
        rows = {
            v: st[(st["dataset"] == ds) & (st["variant"] == v)].sort_values("repeat").reset_index(drop=True)
            for v in VARIANTS
        }
        # best value per repeat (row index i = repeat R(i+1))
        best_per_rep = [np.nanmax([rows[v].loc[i, col] for v in VARIANTS]) for i in range(len(REPEATS))]

        cells = []
        for v in VARIANTS:
            items = [
                f"R{int(r['repeat']) + 1}: " + entry(r["prompt"], r[col], is_best(r[col], best_per_rep[i]))
                for i, r in rows[v].iterrows()
            ]
            cells.append(r"\makecell[l]{" + r"\\".join(items) + "}")
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
        lines.append(r"\hline")
    lines += [r"\end{tabular}", r"\end{table*}"]
    out = "\n".join(lines)
    non_ascii = sorted({ch for ch in out if ord(ch) > 127})
    if non_ascii:
        print(
            f"[warning] prompt table for budget {budget} contains non-ASCII characters {ascii(non_ascii)} "
            f"(MLLM output) - check that they compile in LaTeX"
        )
    return out


def wilcoxon_tests(stats):
    from scipy.stats import wilcoxon

    rows = []
    od = stats[stats["task"] == "OD"]
    for budget in BUDGETS.values():
        piv = od[od["budget"] == budget].pivot(index="dataset", columns="variant", values="mean")
        budget_rows = []
        for v1, v2 in [("c", "a"), ("c", "b"), ("b", "a")]:
            d = piv[v1] - piv[v2]
            p = wilcoxon(piv[v1], piv[v2]).pvalue if (d != 0).any() else 1.0
            budget_rows.append(
                dict(
                    budget=budget,
                    comparison=f"({v1}) vs ({v2})",
                    mean_diff=d.mean(),
                    median_diff=d.median(),
                    wins=int((d > 0).sum()),
                    ties=int((d == 0).sum()),
                    losses=int((d < 0).sum()),
                    p_raw=p,
                )
            )
        for r, p_adj in zip(budget_rows, holm(np.array([r["p_raw"] for r in budget_rows]))):
            r["p_holm"] = p_adj
            r["significant_holm_0.05"] = p_adj < 0.05
        rows += budget_rows
    return pd.DataFrame(rows)


def consistency_check(res):
    """Where (b) used exactly the refined prompt (c), both test AP50s must match -
    validates that (b) is evaluated with the same pipeline as the MG-SAM results."""
    piv = res[res["variant"].isin(["b", "c"])].pivot_table(
        index=["dataset", "budget", "repeat"], columns="variant", values=["prompt", "ap50"], aggfunc="first"
    )
    same = piv[piv[("prompt", "b")] == piv[("prompt", "c")]]
    if same.empty:
        print("[check] no run where (b) == (c) prompt; pipeline consistency not verifiable this way")
        return
    diff = (same[("ap50", "b")] - same[("ap50", "c")]).abs()
    print(
        f"[check] {len(same)} runs where first prompt == refined prompt; max |AP50(b) - AP50(c)| = {diff.max():.4f} pp"
    )
    if diff.max() > 0.1:
        print("[warning] (b) and (c) disagree for identical prompts:\n" + same[diff > 0.1].to_string())


def stage_summarize(prompts):
    res = load_results(prompts)
    missing = res[res["ap50"].isna()]
    if not missing.empty:
        examples = missing[["dataset", "variant", "budget", "repeat"]].head(10).to_string()
        print(f"[warning] {len(missing)} missing results, e.g.:\n{examples}")
        print("Run the 'run' stage first. Summary is skipped.")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    consistency_check(res)

    res.to_csv(OUT_DIR / "ablation_ap50_per_run.csv", index=False)
    stats = per_dataset_stats(res)
    stats.to_csv(OUT_DIR / "ablation_ap50_per_dataset.csv", index=False)

    tex_parts = {
        "ablation_ap50_160_latex.txt": table_per_dataset(stats, 160),
        "ablation_ap50_by_budget_latex.txt": table_by_budget(stats),
    }
    for b in BUDGETS.values():
        if b != 160:
            tex_parts[f"ablation_ap50_{b}_latex.txt"] = table_per_dataset(stats, b)
        tex_parts[f"ablation_prompts_{b}_test_latex.txt"] = table_prompts(res, b, metric="test")
        if res[res["variant"] == "a"]["val_ap50"].notna().all():
            tex_parts[f"ablation_prompts_{b}_val_latex.txt"] = table_prompts(res, b, metric="val")
        else:
            print("[info] validation scores of (a) missing - run '--stage val' to get the validation prompt tables")
    for name, tex in tex_parts.items():
        (OUT_DIR / name).write_text(tex + "\n", encoding="utf-8")

    wt = wilcoxon_tests(stats)
    wt.to_csv(OUT_DIR / "ablation_wilcoxon.csv", index=False)

    od = stats[stats["task"] == "OD"].groupby(["budget", "variant"])["mean"].mean().unstack()
    od.columns = [f"({v}) {VARIANTS[v][0]}" for v in od.columns]
    md = [
        "# Ablation: iterative filtering-prompt refinement (RQ3)",
        "",
        "Direct SAM inference on the test set (same pipeline as MG-SAM), AP50 in %.",
        "",
        "## Average AP50 over the object-detection datasets",
        "",
        "```",
        od.round(1).to_string(),
        "```",
        "",
        "## Wilcoxon signed-rank tests (per-dataset means, OD datasets, Holm within budget)",
        "",
        "```",
        wt.round(4).to_string(index=False),
        "```",
        "",
    ]
    (OUT_DIR / "ablation_summary.md").write_text("\n".join(md), encoding="utf-8")

    print("\n" + "\n".join(md))
    print(f"Outputs written to {OUT_DIR}")


# ------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["prompts", "run", "val", "summarize", "all"], default="all")
    ap.add_argument("--force", action="store_true", help="re-evaluate (a)/(b) even if metrics.json exists")
    args = ap.parse_args()

    prompts = collect_prompts()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prompts.to_csv(OUT_DIR / "ablation_prompts.csv", index=False)

    if args.stage in ("prompts", "all"):
        b = prompts[prompts["variant"] == "b"]
        late = b[~b["source_iter"].eq("1.0")]
        print(f"Selected prompts saved to {OUT_DIR / 'ablation_prompts.csv'}")
        print(f"(b): {len(b)} runs, {len(late)} with a failed first MLLM call (taken from a later iteration):")
        if not late.empty:
            print(late[["label", "budget", "repeat", "source_iter", "prompt"]].to_string(index=False))
        n_unique = prompts[prompts["variant"].isin(["a", "b"])].groupby("dataset")["prompt"].nunique().sum()
        print(f"Unique (dataset, prompt) pairs to evaluate for (a)+(b): {n_unique}")

    if args.stage in ("run", "all"):
        stage_run(prompts, force=args.force)

    if args.stage == "val":  # separate process: SAM is used with a different confidence threshold
        stage_val(prompts, force=args.force)

    if args.stage in ("summarize", "all"):
        stage_summarize(prompts)


if __name__ == "__main__":
    main()
