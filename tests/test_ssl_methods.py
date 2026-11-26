"""PPL-KD+YOLO and UTv2+YOLO (ultralytics 8.4.x environment).

run_ssl pytest -m ssl   (Linux: ./run_ssl.sh pytest -m ssl)
"""

import json
import os
from pathlib import Path

import pytest

from src.experiment import METHODS, VisionTaskExperiment
from tests.test_pipeline import TEST, TRAIN

pytestmark = [pytest.mark.ssl, pytest.mark.gpu, pytest.mark.slow]


def make_exp(dataset, tmp_path):
    # relative output_root, as in the CLI (`runs/<dataset>`): ultralytics 8.4 puts a relative `project`
    # under runs/detect/, so the code must pass absolute paths
    try:
        output_root = Path(os.path.relpath(tmp_path / "runs" / dataset.name, Path.cwd()))
    except ValueError:  # tmp on another drive (Windows)
        output_root = tmp_path / "runs" / dataset.name
    return VisionTaskExperiment(
        dataset_root=dataset,
        data_yaml=str(dataset / "data.yaml"),
        output_root=output_root,
        model_name="yolo11n",
        random_state=42,
    )


def run(exp, method, budget=4, train=None):
    return exp.run(
        mode=METHODS[method],
        target_objects_train=budget // 2,
        target_objects_val=budget // 2,
        train_kwargs=dict(train or TRAIN),
        test_kwargs=dict(TEST),
        repeats=1,
    )[0]


def _metrics(root, method_dir):
    files = list((root / method_dir).rglob("eval_test/test_metrics.json"))
    assert len(files) == 1
    return json.loads(files[0].read_text())


@pytest.mark.parametrize("dataset", ["det_dataset", "seg_dataset"])
def test_ppl_kd(repo_root, request, tmp_path, dataset):
    ds = request.getfixturevalue(dataset)
    exp = make_exp(ds, tmp_path)
    result = run(exp, "ppl-kd")
    assert "metrics/mAP50(B)" in result
    run_dir = next((exp.output_root / "weak_yolo_kd").glob("obj_*/repeat_*"))
    args = (run_dir / "stage2" / "args.yaml").read_text()
    assert "distill_model:" in args and "stage1" in args  # distilled from the stage-1 model
    assert "metrics/mAP50(B)" in _metrics(exp.output_root, "weak_yolo_kd")


def test_utv2(repo_root, det_dataset, tmp_path):
    exp = make_exp(det_dataset, tmp_path)
    # UTv2 trains for `epochs` with its own loop; keep it tiny
    result = run(exp, "utv2", train=dict(TRAIN, epochs=1, batch=2))
    assert "metrics/mAP50(B)" in result
    run_dir = next((exp.output_root / "weak_yolo_ub").glob("obj_*/repeat_*"))
    history = json.loads((run_dir / "stage2" / "train_history.json").read_text())
    assert len(history) == 1 and {"sup_loss", "unsup_loss", "val_loss"} <= set(history[0])
    assert (run_dir / "stage2" / "weights" / "best.pt").exists()


def test_stage1_is_reused_from_ppl(repo_root, det_dataset, tmp_path):
    """PPL-KD / UTv2 start from the stage-1 model of the PPL run with the same budget and seed."""
    exp = make_exp(det_dataset, tmp_path)
    run(exp, "ppl")
    ppl_stage1 = next((exp.output_root / "weak_yolo_v2").glob("obj_*/repeat_*")) / "stage1"
    run(exp, "ppl-kd")
    kd_run = next((exp.output_root / "weak_yolo_kd").glob("obj_*/repeat_*"))
    assert not (kd_run / "stage1").exists()
    assert ppl_stage1.as_posix().split("runs/")[-1] in (kd_run / "stage2" / "args.yaml").read_text().replace("\\", "/")
    # the same labeled subset as PPL
    labeled = sorted(p.name for p in (kd_run / "labeled/labels").iterdir())
    assert labeled == sorted(p.name for p in (ppl_stage1.parent / "labeled/labels").iterdir())


def test_utv2_rejects_segmentation(repo_root, seg_dataset, tmp_path):
    with pytest.raises(ValueError, match="detection only"):
        run(make_exp(seg_dataset, tmp_path), "utv2")
