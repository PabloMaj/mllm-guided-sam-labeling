"""End-to-end smoke tests of every method of the paper on a tiny synthetic dataset.

YOLO is trained for a single epoch, so the tests check that each pipeline runs and
writes its outputs, not the accuracy.

    uv run pytest -m "not slow and not gpu and not ollama"   # fast unit tests (CPU)
    uv run pytest                                            # everything available on this machine
"""

import json

import cv2
import numpy as np
import pytest

from src.experiment import METHODS, ExperimentMode, VisionTaskExperiment
from src.models.sam_model import SamSingleton
from tests.conftest import make_image
from tests.fakes import FakeLLM

TRAIN = dict(epochs=1, imgsz=64, batch=4, workers=0, amp=False, plots=False, verbose=False)
TEST = dict(imgsz=64, workers=0, plots=False, verbose=False)


@pytest.fixture(autouse=True)
def _release_sam():
    yield
    SamSingleton.reset()


def run_method(dataset, tmp_path, method, budget=4, **train_overrides):
    exp = VisionTaskExperiment(
        dataset_root=dataset,
        data_yaml=str(dataset / "data.yaml"),
        output_root=tmp_path / "runs" / dataset.name,
        model_name="yolo11n",
        random_state=42,
    )
    kwargs = dict(train_kwargs=dict(TRAIN, **train_overrides), test_kwargs=dict(TEST), repeats=1)
    if METHODS[method] != ExperimentMode.STANDARD:
        kwargs.update(target_objects_train=budget // 2, target_objects_val=budget // 2)
    if METHODS[method] == ExperimentMode.SAM3_PSEUDO:
        kwargs.update(llm_model="unused", max_iters_prompt_optimizer=2, max_desc_words=5)
    results = exp.run(mode=METHODS[method], **kwargs)
    return results[0], tmp_path / "runs" / dataset.name


def _metrics(run_root, method_dir):
    files = list((run_root / method_dir).rglob("eval_test/test_metrics.json"))
    assert len(files) == 1
    return json.loads(files[0].read_text())


@pytest.mark.slow
def test_ub(repo_root, det_dataset, tmp_path):
    """Runs on the GPU if there is one, otherwise on the CPU."""
    result, root = run_method(det_dataset, tmp_path, "ub")
    assert "metrics/mAP50(B)" in result
    assert "metrics/mAP50(B)" in _metrics(root, "standard_yolo_v2")


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("dataset", ["det_dataset", "seg_dataset"])
@pytest.mark.parametrize("method", ["ppl", "ppl-kcg"])
def test_ppl_baselines(repo_root, request, tmp_path, dataset, method):
    ds = request.getfixturevalue(dataset)
    _, root = run_method(ds, tmp_path, method)
    out_dir = {"ppl": "weak_yolo_v2", "ppl-kcg": "weak_yolo_al"}[method]
    metrics = _metrics(root, out_dir)
    assert "metrics/mAP50(B)" in metrics
    if dataset == "seg_dataset":
        assert "metrics/mAP50(M)" in metrics
        # pseudo-labels must be valid YOLO-seg polygons (cls + even number of coordinates)
        for lbl in (root / out_dir).rglob("pseudo/labels/*.txt"):
            for line in filter(None, lbl.read_text().splitlines()):
                n = len(line.split()) - 1
                assert n >= 6 and n % 2 == 0


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("dataset", ["det_dataset", "seg_dataset"])
def test_mg_sam_al_with_real_sam3(repo_root, request, tmp_path, monkeypatch, dataset):
    """MG-SAM-AL with real SAM3 weights; the MLLM is replaced by scripted answers."""
    import src.labeling.prompt_optimizer as po

    monkeypatch.setattr(po, "OllamaVisionLLM", lambda *_a, **_k: FakeLLM(["red square", "red box"]))
    ds = request.getfixturevalue(dataset)
    _, root = run_method(ds, tmp_path, "mg-sam-al")

    run_dir = next((root / "sam").glob("obj_*/repeat_*"))
    history = json.loads((run_dir / "prompt_optimizer" / "history.json").read_text())
    assert [h["iter"] for h in history][:2] == ["1.0", "1.1"]
    assert (run_dir / "best_prompt.txt").read_text().startswith("BEST PROMPT")
    assert any((run_dir / "pseudo" / "labels").glob("*.txt"))
    assert "metrics/mAP50(B)" in _metrics(root, "sam")


@pytest.mark.gpu
def test_sam3_finds_red_squares(repo_root, tmp_path):
    img, boxes = make_image(__import__("random").Random(1), 2, size=256)
    cv2.imwrite(str(tmp_path / "a.png"), img)
    sam = SamSingleton(model_path="resources/sam3.pt", conf_thresh=0.25)
    res = sam.predict(path_to_image=str(tmp_path / "a.png"), prompt_filter="red square")
    assert res[0].masks is not None and len(res[0].masks.data) >= 1


@pytest.mark.gpu
@pytest.mark.slow
def test_zero_shot_baselines(repo_root, det_dataset):
    """MG-SAM and MG-GD evaluation (src/evaluation/foundation_model_evaluation.py)."""
    from src.evaluation.foundation_model_evaluation import DatasetLoader, Evaluator, FullEvaluator
    from src.models.grounding_dino_model import GroundingDinoSingleton

    test_ds = DatasetLoader(str(det_dataset / "images/test"), str(det_dataset / "labels/test"))
    models = {
        "sam": SamSingleton(model_path="resources/sam3.pt", conf_thresh=0.01),
        "grounding_dino": GroundingDinoSingleton(),
    }
    for model_type, model in models.items():
        ev = Evaluator(model, model_type)
        preds = {p: ev.predict_once(p, "red square", base_conf=0.01) for p in test_ds.image_paths}
        ap50 = FullEvaluator(preds, test_ds).evaluate()["AP50Box"]
        assert 0.0 <= ap50 <= 1.0


@pytest.mark.ollama
def test_ollama_mllm_description(tmp_path):
    from src.models.llm_model import OllamaVisionLLM

    img = np.full((128, 128, 3), 120, np.uint8)
    img[30:90, 30:90] = (0, 0, 230)
    cv2.imwrite(str(tmp_path / "a.png"), img)
    desc = OllamaVisionLLM("ministral-3:latest").inference(
        "Describe the main object in at most 3 words.", [str(tmp_path / "a.png")], max_words=3
    )
    assert desc and desc != "llm-error"
    assert len(desc.split()) <= 3
