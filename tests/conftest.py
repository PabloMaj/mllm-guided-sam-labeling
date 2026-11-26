"""Shared fixtures: tiny synthetic YOLO datasets (no download needed).

Each image is a noisy grey background with 1-3 red squares; the squares are the
objects. Detection labels are ``cls cx cy w h``, segmentation labels are
``cls x1 y1 ... x4 y4`` (normalised), exactly like the datasets used in the paper.
"""

from __future__ import annotations

import random
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SAM_WEIGHTS = REPO_ROOT / "resources" / "sam3.pt"
IMG_SIZE = 128


def _cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


def _ollama_available() -> bool:
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2):
            return True
    except Exception:
        return False


def pytest_collection_modifyitems(config, items):
    skip_gpu = None
    if not _cuda_available():
        skip_gpu = pytest.mark.skip(reason="no CUDA GPU")
    elif not SAM_WEIGHTS.exists():
        skip_gpu = pytest.mark.skip(reason=f"SAM3 weights not found at {SAM_WEIGHTS}")
    skip_ollama = None if _ollama_available() else pytest.mark.skip(reason="Ollama server not running")
    has_84 = _ultralytics_version() >= (8, 4)
    skip_ssl = pytest.mark.skip(reason="needs ultralytics 8.4.x: run_ssl pytest -m ssl")
    skip_paper = pytest.mark.skip(reason="runs with the paper environment (ultralytics 8.3.246)")

    for item in items:
        if skip_gpu is not None and "gpu" in item.keywords:
            item.add_marker(skip_gpu)
        if skip_ollama is not None and "ollama" in item.keywords:
            item.add_marker(skip_ollama)
        if "ssl" in item.keywords and not has_84:
            item.add_marker(skip_ssl)
        # end-to-end runs of the paper's other methods are pinned to ultralytics 8.3.246
        if "ssl" not in item.keywords and "slow" in item.keywords and has_84:
            item.add_marker(skip_paper)


def _ultralytics_version() -> tuple[int, int]:
    import ultralytics

    return tuple(int(x) for x in ultralytics.__version__.split(".")[:2])


# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------
def make_image(rng: random.Random, n_objects: int, size: int = IMG_SIZE):
    """Returns (BGR image, list of boxes in pixels (x1, y1, x2, y2))."""
    np_rng = np.random.default_rng(rng.randint(0, 10_000))
    img = np_rng.integers(90, 140, size=(size, size, 3), dtype=np.uint8)
    boxes = []
    attempts = 0
    while len(boxes) < n_objects and attempts < 100:
        attempts += 1
        s = rng.randint(size // 6, size // 3)
        x1, y1 = rng.randint(2, size - s - 2), rng.randint(2, size - s - 2)
        box = (x1, y1, x1 + s, y1 + s)
        if any(not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3]) for b in boxes):
            continue
        boxes.append(box)
        img[y1 : y1 + s, x1 : x1 + s] = (0, 0, 230)
    return img, boxes


def det_line(box, size=IMG_SIZE, cls=0):
    x1, y1, x2, y2 = box
    return f"{cls} {(x1 + x2) / 2 / size:.6f} {(y1 + y2) / 2 / size:.6f} {(x2 - x1) / size:.6f} {(y2 - y1) / size:.6f}"


def seg_line(box, size=IMG_SIZE, cls=0):
    x1, y1, x2, y2 = box
    pts = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    return f"{cls} " + " ".join(f"{x / size:.6f} {y / size:.6f}" for x, y in pts)


def make_yolo_dataset(root: Path, task: str = "detect", n_images=(8, 6, 4), seed: int = 0) -> Path:
    """Creates root/{images,labels}/{train,val,test} + data.yaml (single class)."""
    rng = random.Random(seed)
    to_line = det_line if task == "detect" else seg_line
    for split, n in zip(("train", "val", "test"), n_images):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            img, boxes = make_image(rng, rng.randint(1, 3))
            name = f"{split}_{i:03d}"
            cv2.imwrite(str(root / "images" / split / f"{name}.jpg"), img)
            (root / "labels" / split / f"{name}.txt").write_text("\n".join(to_line(b) for b in boxes) + "\n")
    data = {
        "path": str(root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "square"},
    }
    (root / "data.yaml").write_text(yaml.safe_dump(data))
    return root


@pytest.fixture
def det_dataset(tmp_path) -> Path:
    return make_yolo_dataset(tmp_path / "toy-det", task="detect")


@pytest.fixture
def seg_dataset(tmp_path) -> Path:
    return make_yolo_dataset(tmp_path / "toy-seg", task="segment")


@pytest.fixture
def repo_root(monkeypatch) -> Path:
    """Run from the repository root (the code resolves resources/ relative to the CWD)."""
    monkeypatch.chdir(REPO_ROOT)
    return REPO_ROOT
