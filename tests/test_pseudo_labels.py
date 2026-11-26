"""Pseudo-label writers (SAM3 and weak YOLO).

Includes a regression test for the instance-segmentation fix: YOLO-seg labels must
be ``cls x1 y1 x2 y2 ... xn yn`` - earlier versions of the weak-YOLO labeler wrote
``cls cx cy w h x1 y1 ...``, which Ultralytics silently parses as a corrupted polygon.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.data.loaders import load_yolo_bboxes, load_yolo_segment_masks
from src.data.mask_processing import mask_to_bbox, mask_to_polygon, polygon_to_bbox
from src.data.task_detection import TaskType, detect_task_from_labels
from src.labeling.match_score import mask_iou
from src.labeling.sam_auto_labeler import SAM3AutoLabeler
from src.labeling.yolo_weak_auto_labeler import YOLOWeakAutoLabeler
from tests.fakes import FakeSam, FakeWeakYolo


def _rect_mask(h=100, w=120, box=(10, 20, 50, 70)):
    m = np.zeros((h, w), bool)
    x1, y1, x2, y2 = box
    m[y1 : y2 + 1, x1 : x2 + 1] = True
    return m


def test_mask_to_polygon_and_bbox():
    m = _rect_mask()
    poly = mask_to_polygon(m)
    assert poly is not None and poly.ndim == 2 and poly.shape[1] == 2 and len(poly) >= 3
    assert polygon_to_bbox(poly) == (10, 20, 50, 70)
    assert tuple(int(v) for v in mask_to_bbox(m)) == (10, 20, 50, 70)
    assert mask_to_polygon(np.zeros((10, 10), bool)) is None


def _labels(path: Path) -> list[list[float]]:
    return [list(map(float, ln.split())) for ln in path.read_text().splitlines() if ln.strip()]


@pytest.mark.parametrize("task", ["detect", "segment"])
def test_sam_auto_labeler_roundtrip(seg_dataset, tmp_path, task):
    img_dir = seg_dataset / "images" / "train"
    lbl_dir = seg_dataset / "labels" / "train"
    gt_lookup = {str(p): lbl_dir / f"{p.stem}.txt" for p in img_dir.glob("*.jpg")}

    labeler = SAM3AutoLabeler(sam=FakeSam(gt_lookup), task=task, class_id=0)
    out_dir = tmp_path / "pseudo"
    labeler.label_folder(img_dir, out_dir, prompt_filter="red square")

    for img in img_dir.glob("*.jpg"):
        h, w = cv2.imread(str(img)).shape[:2]
        out = out_dir / f"{img.stem}.txt"
        rows = _labels(out)
        assert len(rows) == len(_labels(gt_lookup[str(img)]))
        if task == "detect":
            assert all(len(r) == 5 for r in rows)
            gt_boxes = load_yolo_bboxes(gt_lookup[str(img)], (h, w))
            pred_boxes = load_yolo_bboxes(out, (h, w))
            for g in gt_boxes:
                assert any(np.abs(np.subtract(g, p)).max() <= 2 for p in pred_boxes)
        else:
            assert all(len(r) >= 7 and (len(r) - 1) % 2 == 0 for r in rows)
            gt = load_yolo_segment_masks(gt_lookup[str(img)], (h, w))
            pred = load_yolo_segment_masks(out, (h, w))
            for g in gt:
                assert max(mask_iou(g, p) for p in pred) > 0.9

    assert detect_task_from_labels(out_dir) == (TaskType.DETECT if task == "detect" else TaskType.SEGMENT)


def test_weak_yolo_seg_labels_are_pure_polygons(tmp_path):
    """Regression test for the polygon fix used for instance-segmentation training."""
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    w, h = 200, 100
    cv2.imwrite(str(img_dir / "a.jpg"), np.zeros((h, w, 3), np.uint8))

    triangle = np.array([[20.0, 10.0], [80.0, 10.0], [50.0, 60.0]])
    degenerate = np.array([[5.0, 5.0], [6.0, 6.0]])  # < 3 points -> must be skipped
    detections = [
        (20, 10, 80, 60, 0.9, 0, triangle),
        (5, 5, 6, 6, 0.9, 0, degenerate),
        (0, 0, 10, 10, 0.1, 0, triangle),  # below the confidence threshold
    ]
    labeler = YOLOWeakAutoLabeler(FakeWeakYolo(detections), class_id=0, conf_thresh=0.5, task="segment")
    labeler.label_folder(img_dir, tmp_path / "labels")

    rows = _labels(tmp_path / "labels" / "a.txt")
    assert len(rows) == 1
    cls, *coords = rows[0]
    assert cls == 0
    assert len(coords) == 2 * len(triangle), "polygon must not be prefixed with a bbox"
    np.testing.assert_allclose(np.array(coords).reshape(-1, 2) * [w, h], triangle, atol=0.01)


def test_weak_yolo_det_labels(tmp_path):
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    cv2.imwrite(str(img_dir / "a.jpg"), np.zeros((100, 100, 3), np.uint8))
    labeler = YOLOWeakAutoLabeler(FakeWeakYolo([(10, 20, 30, 60, 0.9, 0, None)]), conf_thresh=0.5, task="detect")
    labeler.label_folder(img_dir, tmp_path / "labels")
    assert _labels(tmp_path / "labels" / "a.txt") == [[0, 0.2, 0.4, 0.2, 0.4]]
