"""
Separate experiment: measure the wall-clock cost of iterative prompt optimization
(SAM3PromptOptimizer) with the ministral MLLM.

For every run we record:
  * per-iteration time  -> mean +/- std (over the MAX_ITERS steps)
  * total process time  -> the whole optimization loop (MAX_ITERS steps)

Grid: datasets {elephant, table, wheat1} x 3 repeats x {20, 160} labeled objects
      = 18 runs. The labeled-object budget drives how many images are visualized
      for the MLLM and how many val images SAM is run on every iteration, so it
      directly affects timing.

Only the prompt-optimization part is executed (no pseudo-labeling, no YOLO training).
"""

import csv
import gc
import json
import os
import random
import statistics
from datetime import datetime
from pathlib import Path

import torch

from src.data.dataset_layout import DatasetLayout
from src.data.dataset_preparation import prepare_labeled_unlabeled_with_object_budget
from src.data.loaders import load_images_and_labels
from src.data.task_detection import detect_task_from_labels
from src.labeling.prompt_optimizer import SAM3PromptOptimizer
from src.models.sam_model import SamSingleton


def cuda_cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
_ALL_DATASETS = {
    "elephant": "african-wildlife_elephant"
    # "table": "homeobjects_table",
    # "wheat1": "wheat_arvalis_1",
}

REPEATS = int(os.environ.get("PT_REPEATS", 1))
RANDOM_STATE = 42

# labeled objects used to drive prompt optimization (override e.g. PT_BUDGETS=20)
OBJECT_BUDGETS = [int(x) for x in os.environ.get("PT_BUDGETS", "160").split(",")]

# optionally restrict to a subset of datasets, e.g. PT_DATASETS=elephant
_only = {x.strip() for x in os.environ.get("PT_DATASETS", "").split(",") if x.strip()}
DATASETS = {k: v for k, v in _ALL_DATASETS.items() if not _only or k in _only}
MAX_ITERS = 50  # iterative prompt-improvement steps
MAX_DESC_WORDS = 5
LLM_MODEL = "ministral-3:latest"
SAM_MODEL_PATH = "resources/sam3.pt"

DATA_DIR = Path("data/datasets")
OUTPUT_ROOT = Path("runs/prompt_timing")


def prepare_split(dataset_root: Path, task: str, work_dir: Path, seed: int, target_objects: int):
    """Replicate steps (1)-(2) of the SAM3 pseudo-labeling flow: build the small
    labeled train / val subsets that the prompt optimizer consumes."""
    layout = DatasetLayout(dataset_root)
    rng = random.Random(seed)

    labeled_img_train = work_dir / "labeled/images"
    labeled_lbl_train = work_dir / "labeled/labels"
    unlabeled_img_train = work_dir / "unlabeled/images"

    train_imgs = sorted(layout.images("train").glob("*.*"))
    prepare_labeled_unlabeled_with_object_budget(
        images=train_imgs,
        labels_dir=layout.labels("train"),
        labeled_img_dir=labeled_img_train,
        labeled_lbl_dir=labeled_lbl_train,
        unlabeled_img_dir=unlabeled_img_train,
        target_objects=target_objects,
        rng=rng,
        mask_mode="mean",
        task=task,
    )

    labeled_img_val = work_dir / "val/images"
    labeled_lbl_val = work_dir / "val/labels"
    unlabeled_img_val = work_dir / "_tmp_ignore"

    val_imgs = sorted(layout.images("val").glob("*.*"))
    prepare_labeled_unlabeled_with_object_budget(
        images=val_imgs,
        labels_dir=layout.labels("val"),
        labeled_img_dir=labeled_img_val,
        labeled_lbl_dir=labeled_lbl_val,
        unlabeled_img_dir=unlabeled_img_val,
        target_objects=target_objects,
        rng=rng,
        mask_mode="mean",
        task=task,
    )

    train_images, train_labels = load_images_and_labels(labeled_img_train, labeled_lbl_train)
    val_images, val_labels = load_images_and_labels(labeled_img_val, labeled_lbl_val)
    return train_images, train_labels, val_images, val_labels


def _ollama_ps():
    try:
        import subprocess

        out = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=15).stdout
        return " | ".join(line.strip() for line in out.strip().splitlines())
    except Exception as e:
        return f"(ollama ps failed: {e})"


def run_one(short_name: str, dataset_dir: str, repeat_idx: int, target_objects: int):
    seed = RANDOM_STATE + repeat_idx
    dataset_root = DATA_DIR / dataset_dir
    work_dir = OUTPUT_ROOT / f"obj_{target_objects}" / short_name / f"repeat_{repeat_idx}_seed_{seed}"
    work_dir.mkdir(parents=True, exist_ok=True)

    # resume: skip a run that already finished all iterations
    record_path = work_dir / "timing_record.json"
    if record_path.exists():
        prev = json.loads(record_path.read_text(encoding="utf-8"))
        if len(prev.get("iter_times_s", [])) >= MAX_ITERS:
            print(f"[skip] obj={target_objects} {short_name} r{repeat_idx} already done")
            return prev

    task = detect_task_from_labels(DatasetLayout(dataset_root).labels("train")).value

    print(
        f"\n=== PROMPT TIMING | obj={target_objects} | {short_name} ({dataset_dir}) | "
        f"repeat {repeat_idx + 1}/{REPEATS} | seed {seed} ==="
    )

    print(f"[ollama ps @ run start] {_ollama_ps()}")

    train_images, train_labels, val_images, val_labels = prepare_split(
        dataset_root, task, work_dir, seed, target_objects
    )

    optimizer = SAM3PromptOptimizer(
        sam_model_path=SAM_MODEL_PATH,
        llm_model=LLM_MODEL,
        task=task,
        max_iters=MAX_ITERS,
        max_desc_words=MAX_DESC_WORDS,
    )

    prompt_optimizer_dir = work_dir / "prompt_optimizer"
    best = optimizer.optimize(
        train_images=train_images,
        train_yolo_labels=train_labels,
        val_images=val_images,
        val_yolo_labels=val_labels,
        workdir=prompt_optimizer_dir,
    )

    iter_times = list(optimizer.iter_times)
    total_time = optimizer.total_time

    record = {
        "dataset": short_name,
        "dataset_dir": dataset_dir,
        "target_objects": target_objects,
        "repeat_idx": repeat_idx,
        "seed": seed,
        "task": task,
        "llm_model": LLM_MODEL,
        "max_iters": MAX_ITERS,
        "max_desc_words": MAX_DESC_WORDS,
        "n_train_images": len(train_images),
        "n_val_images": len(val_images),
        "total_time_s": total_time,
        "iter_time_mean_s": statistics.mean(iter_times) if iter_times else None,
        "iter_time_std_s": statistics.stdev(iter_times) if len(iter_times) > 1 else 0.0,
        "iter_time_min_s": min(iter_times) if iter_times else None,
        "iter_time_max_s": max(iter_times) if iter_times else None,
        "iter_times_s": iter_times,
        "best_desc": best["desc"],
        "best_ap50": best["iou"],
        "timestamp": datetime.now().isoformat(),
    }
    with open(work_dir / "timing_record.json", "w", encoding="utf-8") as f:
        json.dump(record, f, indent=4)

    print(
        f"[obj={target_objects} {short_name} r{repeat_idx}] total={total_time:.1f}s | "
        f"per-iter {record['iter_time_mean_s']:.2f} +/- {record['iter_time_std_s']:.2f}s "
        f"(min {record['iter_time_min_s']:.2f}, max {record['iter_time_max_s']:.2f})"
    )

    del optimizer
    SamSingleton.reset()  # frees SAM from VRAM so ollama keeps its GPU offload
    cuda_cleanup()
    print(f"[ollama ps @ run end]   {_ollama_ps()}")

    return record


def _agg(values):
    values = [v for v in values if v is not None]
    if not values:
        return {"mean": None, "std": None, "min": None, "max": None, "n": 0}
    return {
        "mean": statistics.mean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
        "n": len(values),
    }


def _block(records):
    pooled_iter = [t for r in records for t in r["iter_times_s"]]
    return {
        "n_runs": len(records),
        "total_process_time_s": _agg([r["total_time_s"] for r in records]),
        "per_iter_time_s": _agg(pooled_iter),
        "per_run_iter_mean_s": _agg([r["iter_time_mean_s"] for r in records]),
    }


def summarize(records):
    summary = {
        "config": {
            "datasets": DATASETS,
            "repeats": REPEATS,
            "object_budgets": OBJECT_BUDGETS,
            "max_iters": MAX_ITERS,
            "max_desc_words": MAX_DESC_WORDS,
            "llm_model": LLM_MODEL,
        },
        "by_budget": {},
    }

    for budget in OBJECT_BUDGETS:
        b_records = [r for r in records if r["target_objects"] == budget]
        if not b_records:
            continue
        per_dataset = {}
        for short_name in DATASETS:
            d_records = [r for r in b_records if r["dataset"] == short_name]
            if d_records:
                per_dataset[short_name] = _block(d_records)
        summary["by_budget"][str(budget)] = {
            "overall": _block(b_records),
            "per_dataset": per_dataset,
        }

    return summary


CSV_COLS = [
    "target_objects",
    "dataset",
    "repeat_idx",
    "seed",
    "n_train_images",
    "n_val_images",
    "total_time_s",
    "iter_time_mean_s",
    "iter_time_std_s",
    "iter_time_min_s",
    "iter_time_max_s",
    "best_ap50",
    "best_desc",
]


def flush_aggregates(records):
    """Rewrite the roll-up files. Called after every run so a later crash still
    leaves the aggregates in sync with whatever finished."""
    with open(OUTPUT_ROOT / "timing_runs.json", "w", encoding="utf-8") as f:
        json.dump(records, f, indent=4)

    with open(OUTPUT_ROOT / "timing_runs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS)
        w.writeheader()
        for r in records:
            w.writerow({k: r.get(k) for k in CSV_COLS})

    with open(OUTPUT_ROOT / "timing_summary.json", "w", encoding="utf-8") as f:
        json.dump(summarize(records), f, indent=4)


def main():
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    records = []
    for target_objects in OBJECT_BUDGETS:
        for short_name, dataset_dir in DATASETS.items():
            for repeat_idx in range(REPEATS):
                records.append(run_one(short_name, dataset_dir, repeat_idx, target_objects))
                flush_aggregates(records)

    summary = summarize(records)

    print("\n================ SUMMARY ================")
    for budget, s in summary["by_budget"].items():
        o = s["overall"]
        tp = o["total_process_time_s"]
        pit = o["per_iter_time_s"]
        print(f"\n--- {budget} labeled objects ({o['n_runs']} runs) ---")
        print(
            f"total process ({MAX_ITERS} steps): {tp['mean']:.1f} +/- {tp['std']:.1f} s "
            f"[{tp['min']:.1f}, {tp['max']:.1f}]"
        )
        print(f"per iteration (pooled): {pit['mean']:.2f} +/- {pit['std']:.2f} s [{pit['min']:.2f}, {pit['max']:.2f}]")
        for name, ds in s["per_dataset"].items():
            t = ds["total_process_time_s"]
            p = ds["per_iter_time_s"]
            print(
                f"  {name:9s} total {t['mean']:.1f} +/- {t['std']:.1f} s | "
                f"per-iter {p['mean']:.2f} +/- {p['std']:.2f} s"
            )
    print(f"\nWritten to: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
