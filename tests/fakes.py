"""Light-weight stand-ins for SAM3, the weak YOLO model and the MLLM, so that the
pipeline logic can be tested without GPUs, model weights or an Ollama server."""

from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import torch

from src.data.loaders import load_yolo_bboxes, load_yolo_segment_masks


class FakeMasks:
    """Mimics ``ultralytics.engine.results.Masks`` (``.data`` + ``.orig_shape``)."""

    def __init__(self, masks: list[np.ndarray], shape: tuple[int, int]):
        self.orig_shape = shape
        self.data = torch.from_numpy(np.stack(masks).astype(np.uint8)) if masks else torch.zeros((0, *shape))


class FakeSam:
    """Returns the ground-truth masks of an image when the prompt contains
    ``keyword``, otherwise nothing. ``gt_lookup`` maps image path -> label path."""

    def __init__(self, gt_lookup: dict[str, str], keyword: str = "red"):
        self.gt_lookup = gt_lookup
        self.keyword = keyword
        self.prompts: list[str] = []

    def predict(self, path_to_image: str, prompt_filter: str):
        self.prompts.append(prompt_filter)
        h, w = cv2.imread(path_to_image).shape[:2]
        masks = []
        if self.keyword in prompt_filter:
            label = self.gt_lookup[path_to_image]
            masks = load_yolo_segment_masks(label, (h, w))
            if not masks:  # detection labels -> filled boxes
                for x1, y1, x2, y2 in load_yolo_bboxes(label, (h, w)):
                    m = np.zeros((h, w), bool)
                    m[y1:y2, x1:x2] = True
                    masks.append(m)
        return [SimpleNamespace(masks=FakeMasks(masks, (h, w)))]


class FakeLLM:
    """Returns the scripted descriptions one after another."""

    def __init__(self, answers: list[str]):
        self.answers = list(answers)
        self.num_ctx = 16384
        self.calls = 0

    def inference(self, prompt: str, image_paths: list[str], max_words: int) -> str:
        assert image_paths, "the MLLM must receive the visualised training images"
        answer = self.answers[min(self.calls, len(self.answers) - 1)]
        self.calls += 1
        return " ".join(answer.split()[:max_words])


class FakeWeakYolo:
    """Returns fixed detections ``(x1, y1, x2, y2, conf, cls, polygon)``."""

    def __init__(self, detections):
        self.detections = detections

    def predict(self, path_to_image: str):
        return self.detections
