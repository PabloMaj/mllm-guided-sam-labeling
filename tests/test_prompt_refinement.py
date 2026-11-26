"""Iterative filtering-prompt refinement (MLLM + SAM3) with stand-in models."""

import json

import pytest

from src.data.loaders import load_images_and_labels
from src.labeling.match_score import DetectionMatchScore, SegmentationMatchScore
from src.labeling.prompt_generator import PromptGenerator
from src.labeling.prompt_optimizer import SAM3PromptOptimizer
from src.labeling.sam_auto_labeler import SAM3AutoLabeler
from tests.fakes import FakeLLM, FakeSam


def make_optimizer(task, sam, llm, max_iters=3, max_desc_words=5):
    """SAM3PromptOptimizer without loading SAM3 / connecting to Ollama."""
    opt = SAM3PromptOptimizer.__new__(SAM3PromptOptimizer)
    opt.task = task
    opt.sam = sam
    opt.llm = llm
    opt.metric = DetectionMatchScore() if task == "detect" else SegmentationMatchScore()
    opt.max_iters = max_iters
    opt.max_desc_words = max_desc_words
    opt.history_all, opt.history_topk, opt.iter_times, opt.total_time = [], [], [], None
    return opt


def test_prompt_templates():
    init = PromptGenerator.build_initial(["a.png"], max_words=5)
    history = [{"iter": "1.0", "desc": "red square", "iou": 0.5}]
    it = PromptGenerator.build_iterative(["a.png"], history, max_words=5)
    assert isinstance(init, str) and isinstance(it, str)
    assert "red square" in it


def test_noun_extraction():
    opt = SAM3PromptOptimizer.__new__(SAM3PromptOptimizer)
    assert opt.extract_all_nouns("Bright red squares on a grey background") == ["square", "background"]
    assert opt.clean_trailing_backticks("red square ```json") == "red square"


@pytest.mark.parametrize("dataset", ["det_dataset", "seg_dataset"])
def test_refinement_loop_selects_best_prompt(request, tmp_path, dataset):
    root = request.getfixturevalue(dataset)
    task = "detect" if dataset == "det_dataset" else "segment"
    tr_img, tr_lbl = load_images_and_labels(root / "images/train", root / "labels/train")
    va_img, va_lbl = load_images_and_labels(root / "images/val", root / "labels/val")
    sam = FakeSam({str(img): lbl for img, lbl in zip(va_img, va_lbl)}, keyword="red")
    llm = FakeLLM(["small grey object", "bright red square object", "blue thing"])

    best = make_optimizer(task, sam, llm).optimize(tr_img, tr_lbl, va_img, va_lbl, workdir=tmp_path / "po")

    assert best["desc"] == "bright red square object"
    assert best["iou"] == pytest.approx(1.0)
    assert llm.calls == 3
    history = json.loads((tmp_path / "po" / "history.json").read_text())
    # each MLLM answer is scored as a whole and noun by noun ("<iter>.0", "<iter>.1", ...)
    assert {"1.0", "2.0", "2.1", "3.0"} <= {h["iter"] for h in history}
    assert {h["desc"] for h in history} == set(sam.prompts)
    assert "object" in sam.prompts  # noun extracted from the answer and scored on its own
    timings = json.loads((tmp_path / "po" / "timings.json").read_text())
    assert timings["complete"] and timings["n_iters"] == 3
    # the MLLM saw the visualised training annotations
    assert len(list((tmp_path / "po").glob("train_vis_*.png"))) == len(tr_img)


def test_pseudo_labeling_with_refined_prompt(seg_dataset, tmp_path):
    img_dir, lbl_dir = seg_dataset / "images/test", seg_dataset / "labels/test"
    sam = FakeSam({str(p): lbl_dir / f"{p.stem}.txt" for p in img_dir.glob("*.jpg")})
    SAM3AutoLabeler(sam, task="segment").label_folder(img_dir, tmp_path / "pl", prompt_filter="red square")
    assert len(list((tmp_path / "pl").glob("*.txt"))) == len(list(img_dir.glob("*.jpg")))
