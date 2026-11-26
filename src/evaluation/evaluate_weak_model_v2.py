import gc
import os
from pathlib import Path

import torch

from src.models.yolo_train_eval import YOLOEvaluator


def cuda_cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


if __name__ == "__main__":
    test_kwargs = dict(imgsz=640)

    path_to_read_results = "runs/"

    for dataset_name in os.listdir(path_to_read_results):
        source_root = Path(path_to_read_results) / dataset_name / "weak_yolo_v2"
        if not source_root.is_dir():
            continue

        for num_folder in os.listdir(source_root):
            for repeat_folder in os.listdir(source_root / num_folder):
                data_yaml = f"data/datasets/{dataset_name}/data.yaml"
                weights_path = source_root / num_folder / repeat_folder / "stage1" / "weights" / "best.pt"
                if not weights_path.exists():
                    print(f"SKIP (no stage1 weights): {weights_path}")
                    continue

                work_dir = Path(path_to_read_results) / dataset_name / "only_labeled_v2" / num_folder / repeat_folder

                print(f"Evaluating {weights_path} -> {work_dir / 'eval_test'}")

                evaluator = YOLOEvaluator(
                    weights_path=weights_path,
                    data_yaml=str(data_yaml),
                    output_dir=work_dir / "eval_test",
                )

                test_results = evaluator.test(**test_kwargs, project=work_dir, name="eval_test")

                del evaluator
                cuda_cleanup()
