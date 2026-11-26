"""Conversion of the public datasets to single-class YOLO datasets and dataset statistics."""

import json

import cv2
import numpy as np
import yaml

from src.analysis.summarize_results import ExperimentSummarizer
from src.data.dataset_adapters import MultiSubsetYoloAdapter, YoloDatasetFilter
from src.data.task_detection import TaskType, detect_task_from_labels
from src.data.yolo_dataset_explorer import YOLODatasetExplorer


def test_single_class_filter(tmp_path):
    root = tmp_path / "multi"
    for split in ("train", "val", "test"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        for i in range(2):
            cv2.imwrite(str(root / "images" / split / f"{i}.jpg"), np.zeros((8, 8, 3), np.uint8))
        (root / "labels" / split / "0.txt").write_text("0 0.5 0.5 0.1 0.1\n1 0.2 0.2 0.1 0.1\n")
        (root / "labels" / split / "1.txt").write_text("0 0.5 0.5 0.1 0.1\n")  # no "vest" -> dropped
    data = {"train": "images/train", "val": "images/val", "test": "images/test", "names": {0: "person", 1: "vest"}}
    (root / "data.yaml").write_text(yaml.safe_dump(data))

    YoloDatasetFilter(str(root / "data.yaml"), ["vest"], str(tmp_path)).create_filtered_datasets()

    out = tmp_path / "multi_vest"
    assert yaml.safe_load((out / "data.yaml").read_text())["names"] == {0: "vest"}
    for split in ("train", "val", "test"):
        assert [p.name for p in (out / "images" / split).iterdir()] == ["0.jpg"]
        assert (out / "labels" / split / "0.txt").read_text() == "0 0.2 0.2 0.1 0.1\n"
    assert not (tmp_path / "multi_person").exists()


def test_gwhd_subset_split(tmp_path):
    src = tmp_path / "gwhd"
    (src / "images" / "arvalis_1").mkdir(parents=True)
    (src / "labels" / "arvalis_1").mkdir(parents=True)
    for i in range(10):
        cv2.imwrite(str(src / "images" / "arvalis_1" / f"{i}.png"), np.zeros((8, 8, 3), np.uint8))
        (src / "labels" / "arvalis_1" / f"{i}.txt").write_text("3 0.5 0.5 0.1 0.1\n")

    MultiSubsetYoloAdapter(
        str(src),
        ["arvalis_1"],
        str(tmp_path),
        split=(0.6, 0.2, 0.2),
        class_name="spike",
        random_state=42,
        prefix="wheat_",
    ).create_datasets()

    summary = YOLODatasetExplorer(str(tmp_path / "wheat_arvalis_1")).explore()
    assert {s: summary[s]["samples"] for s in ("train", "val", "test")} == {"train": 6, "val": 2, "test": 2}
    assert summary["data_leakage"] == {}
    lbl = next((tmp_path / "wheat_arvalis_1" / "labels" / "train").glob("*.txt"))
    assert lbl.read_text().startswith("0 ")  # remapped to a single class


def test_task_detection(det_dataset, seg_dataset):
    assert detect_task_from_labels(det_dataset / "labels" / "train") == TaskType.DETECT
    assert detect_task_from_labels(seg_dataset / "labels" / "train") == TaskType.SEGMENT


def test_results_collection(tmp_path):
    """summarize_results reads AP50 from runs/<dataset>/<method>/obj_<n>/repeat_*/eval_test/test_metrics.json."""
    metrics = {
        "metrics/precision(B)": 0.8,
        "metrics/recall(B)": 0.6,
        "metrics/mAP50(B)": 0.7,
        "metrics/mAP50-95(B)": 0.4,
    }
    for method, sub in [("sam", "obj_80/repeat_0_seed_42"), ("standard_yolo_v2", "repeat_0_seed_42")]:
        p = tmp_path / "african-wildlife_zebra" / method / sub / "eval_test"
        p.mkdir(parents=True)
        (p / "test_metrics.json").write_text(json.dumps(metrics))

    df = ExperimentSummarizer(str(tmp_path))._collect().set_index("method")
    assert set(df["dataset"]) == {"zebra"}
    assert df.loc["sam", "n_labels"] == 80 and df.loc["standard_yolo_v2", "n_labels"] == "all"
    assert df.loc["sam", "AP50"] == 0.7
