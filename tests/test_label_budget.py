"""Sampling a fixed budget of labeled objects and masking the remaining objects."""

import random

import cv2
import numpy as np
import pytest

from src.data.core_set_sampler import CoreSetSampler
from src.data.dataset_preparation import prepare_labeled_unlabeled_with_object_budget
from src.data.label_budget import mask_bboxes_or_polygons


def _count(lbl_dir):
    return sum(len([ln for ln in p.read_text().splitlines() if ln.strip()]) for p in lbl_dir.glob("*.txt"))


@pytest.mark.parametrize("dataset", ["det_dataset", "seg_dataset"])
@pytest.mark.parametrize("budget", [1, 4, 7])
def test_object_budget_split(request, tmp_path, dataset, budget):
    root = request.getfixturevalue(dataset)
    task = "detect" if dataset == "det_dataset" else "segment"
    images = sorted((root / "images" / "train").glob("*.jpg"))
    out = tmp_path / "split"

    stats = prepare_labeled_unlabeled_with_object_budget(
        images=images,
        labels_dir=root / "labels" / "train",
        labeled_img_dir=out / "labeled/images",
        labeled_lbl_dir=out / "labeled/labels",
        unlabeled_img_dir=out / "unlabeled/images",
        target_objects=budget,
        rng=random.Random(42),
        mask_mode="mean",
        task=task,
    )

    labeled = {p.name for p in (out / "labeled/images").iterdir()}
    unlabeled = {p.name for p in (out / "unlabeled/images").iterdir()}
    assert stats["n_objects"] == budget == _count(out / "labeled/labels")
    assert labeled.isdisjoint(unlabeled)
    assert labeled | unlabeled == {p.name for p in images}


def test_split_is_deterministic(det_dataset, tmp_path):
    images = sorted((det_dataset / "images" / "train").glob("*.jpg"))

    def run(name):
        out = tmp_path / name
        prepare_labeled_unlabeled_with_object_budget(
            images=list(images),
            labels_dir=det_dataset / "labels" / "train",
            labeled_img_dir=out / "li",
            labeled_lbl_dir=out / "ll",
            unlabeled_img_dir=out / "ui",
            target_objects=5,
            rng=random.Random(7),
        )
        return sorted(p.read_text() for p in (out / "ll").glob("*.txt"))

    assert run("a") == run("b")


@pytest.mark.parametrize("task", ["detect", "segment"])
def test_unlabeled_objects_are_masked(tmp_path, task):
    img = np.full((100, 100, 3), 120, np.uint8)
    img[10:30, 10:30] = (0, 0, 255)  # kept object
    img[60:90, 60:90] = (0, 0, 255)  # object to be masked
    cv2.imwrite(str(tmp_path / "a.png"), img)
    if task == "detect":
        lines = ["0 0.2 0.2 0.2 0.2", "0 0.75 0.75 0.3 0.3"]
    else:
        lines = ["0 0.1 0.1 0.3 0.1 0.3 0.3 0.1 0.3", "0 0.6 0.6 0.9 0.6 0.9 0.9 0.6 0.9"]
    (tmp_path / "a.txt").write_text("\n".join(lines))

    mask_bboxes_or_polygons(
        tmp_path / "a.png", tmp_path / "a.txt", tmp_path / "o.png", tmp_path / "o.txt", keep_indices=[0], task=task
    )
    out = cv2.imread(str(tmp_path / "o.png"))
    assert (tmp_path / "o.txt").read_text().strip() == lines[0]
    assert (out[15:25, 15:25] == (0, 0, 255)).all()  # kept object untouched
    patch = out[65:85, 65:85].reshape(-1, 3)
    assert (patch == patch[0]).all() and tuple(patch[0]) != (0, 0, 255)  # filled with the mean colour


def test_core_set_greedy_k_center():
    pts = np.array([[0, 0], [0.1, 0], [10, 0], [0, 10], [10, 10]], dtype=np.float32)
    order = CoreSetSampler(seed=0).select(pts, n_select=5)
    assert sorted(order) == list(range(5))
    # the two nearly identical points are never both among the first four picks
    assert not {0, 1} <= set(order[:4])
    assert CoreSetSampler(seed=0).select(pts, 3) == CoreSetSampler(seed=0).select(pts, 3)
