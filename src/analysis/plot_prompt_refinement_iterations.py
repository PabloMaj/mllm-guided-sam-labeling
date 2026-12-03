"""Validation AP50 of the best filtering prompt found so far versus the iteration of the
prompt refinement, averaged over datasets and repeats, per labeling budget.
An inset zooms in on the first iterations.

The validation AP50 is the score stored in prompt_optimizer/history.json (key "iou", see
src/labeling/match_score.py): SAM predictions have a single operating point (no confidence
ranking), so AP50 reduces to precision x recall at IoU >= 0.5, computed per image and averaged.

    uv run python -m src.analysis.plot_prompt_refinement_iterations --runs-root C:/projects/labelcv/runs
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

RUNS_DIR = Path("runs")
OUT_DIR = Path("outputs")

DATASETS = ["bee_subset_1", "african-wildlife_buffalo", "african-wildlife_elephant", "african-wildlife_rhino",
            "african-wildlife_zebra", "construction-ppe_vest", "wheat_arvalis_1", "wheat_arvalis_3",
            "wheat_ethz_1", "wheat_rres_1", "homeobjects_chair", "homeobjects_table",
            "homeobjects_potted_plant", "homeobjects_lamp", "crack-seg"]
OBJ_LIST = [10, 20, 40, 80]  # labeled objects per subset; total budget = 2 * n
REPEATS = [(0, 42), (1, 43), (2, 44)]
N_ITERS = 50
INSET_ITERS = 5

# same colors as the original Fig. 8 (matplotlib default cycle C0-C3) + markers as secondary encoding
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
MARKERS = ["o", "s", "^", "D"]


def best_so_far(history):
    """Running maximum of the validation AP50 per iteration (iteration k includes candidates k.0, k.1, ...)."""
    per_iter, best = {}, 0.0
    for el in history:
        it = int(el["iter"].split(".")[0])
        best = max(best, el["iou"])
        per_iter[it] = best
    return per_iter


def curves():
    out = {}
    for n in OBJ_LIST:
        vals = {i: [] for i in range(1, N_ITERS + 1)}
        for ds in DATASETS:
            for r, s in REPEATS:
                path = RUNS_DIR / ds / "sam" / f"obj_{n}" / f"repeat_{r}_seed_{s}" / "prompt_optimizer" / "history.json"
                with open(path, encoding="utf-8") as f:
                    for it, v in best_so_far(json.load(f)).items():
                        vals[it].append(v)
        out[2 * n] = np.array([np.mean(vals[i]) * 100 for i in range(1, N_ITERS + 1)])
    return out


def main():
    global RUNS_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", type=Path, default=RUNS_DIR)
    RUNS_DIR = ap.parse_args().runs_root
    data = curves()
    x = np.arange(1, N_ITERS + 1)

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#888888", "axes.linewidth": 0.8})
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for (budget, y), c, m in zip(data.items(), COLORS, MARKERS):
        ax.plot(x, y, color=c, lw=1.8, marker=m, ms=4, markevery=list(range(9, N_ITERS, 10)),
                label=f"{budget} labeled objects", zorder=3)
    ax.set_xlim(0, N_ITERS + 1)
    ax.set_ylim(38, 74)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Validation AP50 (%)")
    ax.grid(color="#e3e3e3", lw=0.6, zorder=0)
    # legend spans exactly the width of the axes
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01, 1, 0.1), mode="expand", ncol=4, frameon=False,
              fontsize=7.5, handlelength=1.4, handletextpad=0.4, borderaxespad=0, borderpad=0)

    # inset: first iterations, with markers on each iteration
    axin = inset_axes(ax, width="46%", height="50%", loc="lower right",
                      bbox_to_anchor=(0, 0.06, 0.9, 1), bbox_transform=ax.transAxes)
    xi = x[:INSET_ITERS]
    for y, c, m in zip(data.values(), COLORS, MARKERS):
        axin.plot(xi, y[:INSET_ITERS], color=c, lw=1.5, marker=m, ms=3.5, zorder=3)
    lo = min(y[0] for y in data.values())
    hi = max(y[INSET_ITERS - 1] for y in data.values())
    axin.set_xlim(0.5, INSET_ITERS + 0.5)
    axin.set_ylim(np.floor(lo - 1), np.ceil(hi + 1))
    axin.set_xticks(range(1, INSET_ITERS + 1))
    axin.tick_params(labelsize=7)
    axin.grid(color="#e3e3e3", lw=0.5, zorder=0)
    axin.set_facecolor("white")
    mark_inset(ax, axin, loc1=2, loc2=3, fc="none", ec="#999999", lw=0.6, zorder=2)

    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"chart_iter_ap50.{ext}", dpi=300)

    for budget, y in data.items():
        print(f"{budget:>3}: iter1 {y[0]:.1f}, iter{INSET_ITERS} {y[INSET_ITERS - 1]:.1f}, iter{N_ITERS} {y[-1]:.1f}")


if __name__ == "__main__":
    main()
