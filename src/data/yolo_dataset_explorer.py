from pathlib import Path
from typing import Dict, List, Set

import matplotlib.pyplot as plt
import numpy as np


class YOLODatasetExplorer:
    def __init__(self, dataset_path: str, task: str = "detection"):
        self.dataset_path = Path(dataset_path)
        assert task in ["detection", "segmentation"], "Task must be 'detection' or 'segmentation'"
        self.task = task
        self.splits = ["train", "val", "test"]
        self.summary: Dict[str, Dict[str, int]] = {}

    def _get_files(self, split: str) -> List[Path]:
        img_dir = self.dataset_path / "images" / split
        label_dir = self.dataset_path / "labels" / split
        if not img_dir.exists() or not label_dir.exists():
            return []
        img_files = sorted(img_dir.glob("*.*"))
        return img_files

    def _count_objects(self, label_file: Path) -> int:
        if not label_file.exists():
            return 0
        with open(label_file, "r") as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]
        return len(lines)

    def explore(self) -> Dict[str, Dict[str, int]]:
        all_file_sets: Dict[str, Set[str]] = {}

        for split in self.splits:
            img_files = self._get_files(split)
            if not img_files:
                continue

            total_objects = 0
            filenames_set = set()

            for img_file in img_files:
                label_file = self.dataset_path / "labels" / split / f"{img_file.stem}.txt"
                total_objects += self._count_objects(label_file)
                filenames_set.add(img_file.stem)

            self.summary[split] = {"samples": len(img_files), "objects": total_objects}
            all_file_sets[split] = filenames_set

        leakage_report = self._check_data_leakage(all_file_sets)
        self.summary["data_leakage"] = leakage_report

        return self.summary

    def _check_data_leakage(self, file_sets: Dict[str, Set[str]]) -> Dict[str, List[str]]:
        leakage = {}
        for i, split1 in enumerate(self.splits):
            for split2 in self.splits[i + 1 :]:
                if split1 in file_sets and split2 in file_sets:
                    intersection = file_sets[split1] & file_sets[split2]
                    if intersection:
                        leakage[f"{split1} & {split2}"] = list(intersection)
        return leakage


def generate_latex_table(all_summaries):
    splits = ["train", "val", "test"]

    header = ["Dataset", "T_I", "V_I", "Te_I", "T_O", "V_O", "Te_O"]

    dataset_map = {
        "bee_subset_1": "bee",
        "african-wildlife_buffalo": "buffalo",
        "african-wildlife_elephant": "elephant",
        "african-wildlife_rhino": "rhino",
        "african-wildlife_zebra": "zebra",
        "construction-ppe_vest": "vest",
        "crack-seg": "crack",
        "wheat_arvalis_1": "wheat1",
        "wheat_arvalis_3": "wheat2",
        "wheat_ethz_1": "wheat3",
        "wheat_rres_1": "wheat4",
        "homeobjects_chair": "chair",
        "homeobjects_table": "table",
        "homeobjects_potted_plant": "plant",
        "homeobjects_lamp": "lamp",
    }

    latex = "\\begin{table}[ht]\n\\centering\n"
    latex += "\\begin{tabular}{lccccccc}\n"
    latex += "\\hline\n"
    latex += " & ".join(header) + " \\\\\n"
    latex += "\\hline\n"

    no_obj_ratio_values = []
    dataset_names = []
    for dataset, summary in all_summaries.items():
        mapped_name = dataset_map.get(dataset, dataset)
        row = [mapped_name]
        for split in splits:
            row.append(str(summary[split]["samples"]))
        for split in splits:
            row.append(str(summary[split]["objects"]))

        latex += " & ".join(row) + " \\\\\n"

        total_labeled_objects = summary["train"]["objects"] + summary["val"]["objects"]
        dataset_names.append(mapped_name)
        no_obj_ratio_values.append(np.round(160 * 100 / total_labeled_objects, 1))

    plt.figure(figsize=(8, 8))
    bars = plt.bar(dataset_names, no_obj_ratio_values, width=0.9, zorder=3)
    for bar, value in zip(bars, no_obj_ratio_values):
        plt.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value}%", ha="center", va="bottom", fontsize=16
        )
    plt.xticks(rotation=90, fontsize=16)
    plt.yticks(fontsize=16)
    plt.ylabel("Ratio (%) of labeled objects per dataset", fontsize=18)
    plt.grid(zorder=0)
    plt.tight_layout()
    plt.savefig("ratio_labeled_obj.png", dpi=300)

    latex += "\\hline\n"
    latex += "\\end{tabular}\n"
    latex += "\\caption{Number of images (I) and objects (O) per split: Train (T), Val (V), Test (Te).}\n"
    latex += "\\label{tab:dataset_summary}\n"
    latex += "\\end{table}\n"

    return latex


if __name__ == "__main__":
    path_to_datasets = "data/datasets/"
    dataset_names = [
        "bee_subset_1",
        "african-wildlife_buffalo",
        "homeobjects_chair",
        "crack-seg",
        "african-wildlife_elephant",
        "homeobjects_lamp",
        "homeobjects_potted_plant",
        "african-wildlife_rhino",
        "homeobjects_table",
        "construction-ppe_vest",
        "wheat_arvalis_1",
        "wheat_arvalis_3",
        "wheat_ethz_1",
        "wheat_rres_1",
        "african-wildlife_zebra",
    ]
    all_summaries = {}
    for dataset_name in dataset_names:
        print(dataset_name)
        dataset_path = path_to_datasets + dataset_name
        explorer = YOLODatasetExplorer(dataset_path)
        summary = explorer.explore()
        print(summary)
        all_summaries[dataset_name] = summary

    latex_table = generate_latex_table(all_summaries)
    with open("dataset_summary_latex.txt", "w") as f:
        f.write(latex_table)
