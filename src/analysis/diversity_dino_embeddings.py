"""
Preliminary diversity analysis of datasets, manually labeled subsets and pseudo-labels
using DINOv2 embeddings and cosine distance.

Diversity of a set of items = mean pairwise cosine distance between their L2-normalized
DINOv2 ViT-S/14 CLS embeddings (1 - mean cosine similarity over all pairs i != j).

Two levels are analysed for the 14 object-detection datasets:

  * image level  - images selected for manual labeling (train + val labeled subsets):
        random selection (PPL; identical for MG-SAM-AL, same seeds) vs. k-Center Greedy
        selection (PPL-KCG), with all train + val images as the dataset-level reference;
  * object level - bounding-box crops of the ground-truth objects of the train split
        (dataset-level reference) vs. the pseudo-labels generated for the unlabeled pool
        by PPL, PPL-KCG and MG-SAM-AL.

Object crops are square windows (side = max(w, h)) centred on the box, clipped to the image
and resized to 224x224. At most MAX_OBJ objects are sampled per set (fixed seed). For each
pseudo-label set, the precision and recall of the pseudo-labels with respect to the hidden
ground truth (one-to-one Hungarian matching, IoU >= 0.5) are also stored, since false
positives (e.g., background crops) inflate and missed objects reduce the measured diversity;
`diversity_tp` is therefore also computed on the true-positive pseudo-labels only.

Usage:
    uv run python -m src.analysis.diversity_dino_embeddings \
        --runs-root C:/projects/labelcv/runs --data-root C:/projects/labelcv/data/datasets
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment

from src.analysis.bootstrap_effect_size_by_budget import DATASET_MAP

METHODS = {"weak_yolo_v2": "PPL", "weak_yolo_al": "PPL-KCG", "sam": "MG-SAM-AL"}
OBJ_DIRS = ["obj_10", "obj_20", "obj_40", "obj_80"]
REPEATS = ["repeat_0_seed_42", "repeat_1_seed_43", "repeat_2_seed_44"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
MAX_OBJ = 500
SEED = 2026
MODEL = "vit_small_patch14_dinov2.lvd142m"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class DinoEmbedder:
    def __init__(self, device: str | None = None, batch: int = 128):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = timm.create_model(MODEL, pretrained=True, num_classes=0, img_size=224).eval().to(self.device)
        self.batch = batch

    @torch.no_grad()
    def __call__(self, imgs: list[Image.Image]) -> np.ndarray:
        out = []
        for k in range(0, len(imgs), self.batch):
            arr = np.stack([(np.asarray(im.resize((224, 224), Image.BICUBIC), np.float32) / 255 - MEAN) / STD
                            for im in imgs[k:k + self.batch]])
            x = torch.from_numpy(arr).permute(0, 3, 1, 2).to(self.device)
            f = self.model(x).float()
            out.append(torch.nn.functional.normalize(f, dim=1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 384), np.float32)


def mean_cos_dist(x: np.ndarray) -> float:
    n = len(x)
    if n < 2:
        return float("nan")
    s = x @ x.T
    return float(1 - (s.sum() - np.trace(s)) / (n * (n - 1)))


def read_boxes(lbl: Path) -> np.ndarray:
    """YOLO label file -> (N, 4) normalized xyxy (polygons converted to their bounding box)."""
    boxes = []
    if lbl.is_file():
        for line in lbl.read_text().split("\n"):
            v = line.split()
            if len(v) == 5:
                cx, cy, w, h = map(float, v[1:])
                boxes.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
            elif len(v) > 5:
                p = np.array(v[1:], float).reshape(-1, 2)
                boxes.append([*p.min(0), *p.max(0)])
    return np.array(boxes, float).reshape(-1, 4)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-12)


def crop_objects(embed: DinoEmbedder, items: list[tuple]) -> tuple[np.ndarray, np.ndarray]:
    """items: (image path, normalized xyxy box, is_tp) -> (embeddings of square crops, is_tp flags)."""
    by_img: dict[Path, list] = {}
    for p, b, tp in items:
        by_img.setdefault(p, []).append((b, tp))
    crops, flags = [], []
    for p, boxes in by_img.items():
        im = Image.open(p).convert("RGB")
        W, H = im.size
        for (x1, y1, x2, y2), tp in boxes:
            cx, cy = (x1 + x2) / 2 * W, (y1 + y2) / 2 * H
            side = max((x2 - x1) * W, (y2 - y1) * H, 8)
            left, top = max(0, cx - side / 2), max(0, cy - side / 2)
            right, btm = min(W, cx + side / 2), min(H, cy + side / 2)
            if right - left < 2 or btm - top < 2:
                continue
            crops.append(im.crop((int(left), int(top), int(np.ceil(right)), int(np.ceil(btm)))))
            flags.append(tp)
    return embed(crops), np.array(flags, bool)


def sample(items: list, rng: np.random.Generator) -> list:
    if len(items) <= MAX_OBJ:
        return items
    return [items[i] for i in rng.choice(len(items), MAX_OBJ, replace=False)]


def list_images(d: Path) -> list[Path]:
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT)


def analyse_dataset(ds: str, runs_root: Path, data_root: Path, embed: DinoEmbedder) -> list[dict]:
    name = DATASET_MAP[ds]
    root = data_root / ds
    rows = []
    rng = np.random.default_rng(SEED)

    # ---- image level: embed every train + val image once
    split_imgs = {s: list_images(root / "images" / s) for s in ("train", "val")}
    all_imgs = split_imgs["train"] + split_imgs["val"]
    emb = embed([Image.open(p).convert("RGB") for p in all_imgs])
    key = {(s, p.name): i for i, (s, p) in enumerate([(s, p) for s in ("train", "val") for p in split_imgs[s]])}
    rows.append(dict(dataset=name, level="image", source="dataset", budget=None, repeat=None,
                     n=len(all_imgs), diversity=mean_cos_dist(emb)))

    # ---- object level: GT of the train split
    gt_items = [(p, b, True) for p in split_imgs["train"]
                for b in read_boxes(root / "labels" / "train" / f"{p.stem}.txt")]
    e, _ = crop_objects(embed, sample(gt_items, rng))
    rows.append(dict(dataset=name, level="object", source="GT", budget=None, repeat=None,
                     n=len(gt_items), diversity=mean_cos_dist(e)))

    for folder, method in METHODS.items():
        for od in OBJ_DIRS:
            budget = 2 * int(od.split("_")[1])
            for rep in REPEATS:
                run = runs_root / ds / folder / od / rep
                # labeled images (PPL and MG-SAM-AL share them -> computed for PPL and PPL-KCG only)
                if method != "MG-SAM-AL":
                    idx = [key[("train", p.name)] for p in list_images(run / "labeled" / "images")]
                    idx += [key[("val", p.name)] for p in list_images(run / "val" / "images")]
                    rows.append(dict(dataset=name, level="image", source=method, budget=budget, repeat=rep,
                                     n=len(idx), diversity=mean_cos_dist(emb[idx])))
                # pseudo-labels of the unlabeled pool
                items, tp, n_gt = [], 0, 0
                for p in list_images(run / "unlabeled" / "images"):
                    orig = root / "images" / "train" / p.name
                    pb = read_boxes(run / "pseudo" / "labels" / f"{p.stem}.txt")
                    gb = read_boxes(root / "labels" / "train" / f"{p.stem}.txt")
                    n_gt += len(gb)
                    is_tp = np.zeros(len(pb), bool)
                    if len(pb) and len(gb):
                        iou = box_iou(gb, pb)
                        r_, c_ = linear_sum_assignment(-iou)
                        is_tp[c_[iou[r_, c_] >= 0.5]] = True
                    tp += int(is_tp.sum())
                    items += [(orig, b, t) for b, t in zip(pb, is_tp)]
                e, f = crop_objects(embed, sample(items, rng))
                rows.append(dict(dataset=name, level="object", source=method, budget=budget, repeat=rep,
                                 n=len(items), n_gt_pool=n_gt,
                                 precision=tp / len(items) if items else np.nan,
                                 recall=tp / n_gt if n_gt else np.nan,
                                 diversity=mean_cos_dist(e), diversity_tp=mean_cos_dist(e[f])))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/diversity_dino_raw.csv"))
    ap.add_argument("--datasets", nargs="*", default=list(DATASET_MAP))
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    embed = DinoEmbedder()
    done = pd.read_csv(args.out) if args.out.is_file() else pd.DataFrame()
    for ds in args.datasets:
        if not done.empty and DATASET_MAP[ds] in set(done["dataset"]):
            print(f"skip {ds} (already in {args.out})")
            continue
        print(f"== {ds}", flush=True)
        rows = analyse_dataset(ds, args.runs_root, args.data_root, embed)
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        done.to_csv(args.out, index=False)  # checkpoint after every dataset


if __name__ == "__main__":
    main()
