"""Validation matching score used to rank filtering prompts during prompt refinement.

For one image with predictions P and ground-truth objects G, predictions are matched
one-to-one to ground truth with the Hungarian algorithm on IoU; a matched pair with
IoU >= 0.5 is a true positive (TP). With precision = TP / |P| and recall = TP / |G|,

    s_i = precision_i * recall_i = TP^2 / (|P| |G|)

i.e. the squared per-image Fowlkes-Mallows index. The dataset score S is the mean of
s_i over the validation images (an image without predictions or ground truth scores 0).
S is evaluated at the fixed SAM confidence threshold used for pseudo-labeling, so it
measures the quality of exactly the pseudo-labels a prompt would produce. Box IoU is
used for object detection, mask IoU for instance segmentation.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


def match_score(iou_mat: np.ndarray, iou_thresh: float = 0.5) -> float:
    """precision * recall of one image from its (n_gt x n_pred) IoU matrix."""
    n_gt, n_pred = iou_mat.shape
    if n_gt == 0 or n_pred == 0:
        return 0.0

    r, c = linear_sum_assignment(1.0 - iou_mat)
    tp = (iou_mat[r, c] >= iou_thresh).sum()

    precision = tp / n_pred
    recall = tp / n_gt
    return precision * recall


class DetectionMatchScore:
    """Matching score S with box IoU (object detection)."""

    def evaluate_image(self, gt_boxes, pred_boxes):
        iou_mat = np.zeros((len(gt_boxes), len(pred_boxes)))
        for i, g in enumerate(gt_boxes):
            for j, p in enumerate(pred_boxes):
                iou_mat[i, j] = bbox_iou(g, p)
        return match_score(iou_mat)

    def evaluate_dataset(self, gt_list, pred_list):
        scores = [self.evaluate_image(gt, pr) for gt, pr in zip(gt_list, pred_list)]
        return float(np.mean(scores))


class SegmentationMatchScore:
    """Matching score S with mask IoU (instance segmentation)."""

    def evaluate_image(self, gt_masks, pred_masks):
        iou_mat = np.zeros((len(gt_masks), len(pred_masks)))
        for i, g in enumerate(gt_masks):
            for j, p in enumerate(pred_masks):
                iou_mat[i, j] = mask_iou(g, p)
        return match_score(iou_mat)

    def evaluate_dataset(self, gt_list, pred_list):
        scores = [self.evaluate_image(gt, pr) for gt, pr in zip(gt_list, pred_list)]
        return float(np.mean(scores))


def bbox_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)

    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)

    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    if mask_a.shape != mask_b.shape:
        raise ValueError("Masks must have the same shape")

    mask_a = mask_a.astype(bool)
    mask_b = mask_b.astype(bool)

    intersection = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()

    if union == 0:
        return 0.0

    return float(intersection / union)
