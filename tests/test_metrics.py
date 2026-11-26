"""AP50 used for prompt refinement (src/labeling/match_score.py) and for MG-SAM / MG-GD (pycocotools)."""

import numpy as np
import pytest

from src.evaluation.foundation_model_evaluation import compute_ap50
from src.labeling.match_score import DetectionMatchScore, SegmentationMatchScore, bbox_iou, mask_iou


def test_bbox_iou():
    assert bbox_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert bbox_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert bbox_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)


def test_mask_iou():
    a = np.zeros((10, 10), bool)
    b = np.zeros((10, 10), bool)
    a[:, :5] = True
    b[:, :5] = True
    assert mask_iou(a, b) == pytest.approx(1.0)
    b[:] = False
    b[:, 5:] = True
    assert mask_iou(a, b) == 0.0


def test_detection_ap50_per_image_precision_times_recall():
    metric = DetectionMatchScore()
    gt = [(0, 0, 10, 10), (20, 20, 30, 30)]
    assert metric.evaluate_image(gt, gt) == pytest.approx(1.0)
    assert metric.evaluate_image(gt, []) == 0.0
    # 1 TP + 1 FP, 1 FN  ->  P = 0.5, R = 0.5
    assert metric.evaluate_image(gt, [(0, 0, 10, 10), (50, 50, 60, 60)]) == pytest.approx(0.25)
    # dataset score = mean over images
    assert metric.evaluate_dataset([gt, gt], [gt, []]) == pytest.approx(0.5)


def test_segmentation_ap50():
    metric = SegmentationMatchScore()
    m = np.zeros((10, 10), bool)
    m[2:6, 2:6] = True
    assert metric.evaluate_image([m], [m]) == pytest.approx(1.0)
    assert metric.evaluate_image([m], [~m]) == 0.0


def test_coco_ap50_for_zero_shot_models():
    gt = {"a.jpg": [[0, 0, 10, 10]], "b.jpg": [[5, 5, 20, 20]]}
    perfect = {"a.jpg": ([[0, 0, 10, 10]], [0.9]), "b.jpg": ([[5, 5, 20, 20]], [0.8])}
    assert compute_ap50(perfect, gt) == pytest.approx(1.0)
    assert compute_ap50({"a.jpg": ([], []), "b.jpg": ([], [])}, gt) == 0.0
