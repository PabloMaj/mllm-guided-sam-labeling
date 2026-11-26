"""
Dataset preparation using Core-Set active learning selection.

Drop-in replacement for prepare_labeled_unlabeled_with_object_budget that
uses the greedy k-center algorithm (CoreSetSampler) to pick diverse labeled
images instead of random sampling.
"""

import gc
import random
import shutil
from pathlib import Path
from typing import List

import torch

from src.data.core_set_sampler import CoreSetSampler, EmbeddingExtractor
from src.data.label_budget import build_image_object_index, choose_boxes, mask_bboxes_or_polygons


def prepare_labeled_unlabeled_coreset(
    images: List[Path],
    labels_dir: Path,
    labeled_img_dir: Path,
    labeled_lbl_dir: Path,
    unlabeled_img_dir: Path,
    target_objects: int,
    rng: random.Random,
    mask_mode: str = "mean",
    task: str = "detect",
    seed: int = 42,
) -> dict:
    """
    Select diverse labeled images with Core-Set (greedy k-center on CNN
    embeddings) then fill remaining slots with unlabeled images, respecting
    an object-count budget.

    Behaviour mirrors prepare_labeled_unlabeled_with_object_budget, but the
    order in which candidate images are visited is determined by their
    diversity in embedding space rather than a random shuffle.

    Args:
        images:            all image paths (train or val split)
        labels_dir:        directory with corresponding YOLO label .txt files
        labeled_img_dir:   destination for selected labeled images
        labeled_lbl_dir:   destination for selected label files (masked)
        unlabeled_img_dir: destination for remaining unlabeled images
        target_objects:    annotation budget (max objects to keep)
        rng:               random.Random instance for box sub-sampling
        mask_mode:         how to mask removed bounding boxes ("mean"|"black"|None)
        task:              "detect" or "segment"
        seed:              random seed for CoreSetSampler

    Returns:
        dict with keys n_labeled_images, n_unlabeled_images, n_objects,
        target_objects.
    """
    labeled_img_dir.mkdir(parents=True, exist_ok=True)
    labeled_lbl_dir.mkdir(parents=True, exist_ok=True)
    unlabeled_img_dir.mkdir(parents=True, exist_ok=True)

    # Only images that actually contain labelled objects are candidates
    indexed = build_image_object_index(images, labels_dir)

    if not indexed:
        for img in images:
            shutil.copy(img, unlabeled_img_dir / img.name)
        return {
            "n_labeled_images": 0,
            "n_unlabeled_images": len(images),
            "n_objects": 0,
            "target_objects": target_objects,
        }

    candidate_imgs = [img for img, _lbl, _n in indexed]

    # --- Embedding extraction ---
    extractor = EmbeddingExtractor()
    embeddings = extractor.extract(candidate_imgs)
    del extractor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    # --- Core-Set ordering: select all candidates sorted by diversity ---
    sampler = CoreSetSampler(seed=seed)
    ordered_indices = sampler.select(embeddings, n_select=len(indexed))

    # --- Greedy selection respecting the object budget ---
    used_images: set[Path] = set()
    remaining = target_objects
    actual_objects = 0

    for idx in ordered_indices:
        if remaining <= 0:
            break

        img, lbl, _n = indexed[idx]

        with open(lbl) as f:
            lines = f.readlines()

        keep = choose_boxes(len(lines), remaining, rng)

        out_img = labeled_img_dir / img.name
        out_lbl = labeled_lbl_dir / lbl.name

        mask_bboxes_or_polygons(
            img_path=img,
            label_path=lbl,
            out_img_path=out_img,
            out_label_path=out_lbl,
            keep_indices=keep,
            mask_mode=mask_mode,
            task=task,
        )

        used_images.add(img)
        actual_objects += len(keep)
        remaining -= len(keep)

    # Remaining images (not selected as labeled) go to the unlabeled pool
    for img in images:
        if img not in used_images:
            shutil.copy(img, unlabeled_img_dir / img.name)

    return {
        "n_labeled_images": len(used_images),
        "n_unlabeled_images": len(images) - len(used_images),
        "n_objects": actual_objects,
        "target_objects": target_objects,
    }
