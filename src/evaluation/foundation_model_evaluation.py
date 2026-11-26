import glob
import json
import os
import tempfile

import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm import tqdm

from src.models.sam_model import SamSingleton


# ---------------- Helper functions ----------------
def load_best_prompt(path_to_file):
    with open(path_to_file, "r") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("BEST PROMPT") and not line.startswith("AP50"):
                return line


def parse_label_line(line, img_w, img_h):
    parts = list(map(float, line.strip().split()))
    coords = parts[1:]

    # YOLO bbox format: cx, cy, w, h
    if len(coords) == 4:
        cx, cy, w, h = coords
        x1 = (cx - w / 2) * img_w
        y1 = (cy - h / 2) * img_h
        x2 = (cx + w / 2) * img_w
        y2 = (cy + h / 2) * img_h
        return [x1, y1, x2, y2]

    # Polygon format: x1 y1 x2 y2 x3 y3 ...
    xs = coords[0::2]
    ys = coords[1::2]
    xs = [x * img_w for x in xs]
    ys = [y * img_h for y in ys]
    return [min(xs), min(ys), max(xs), max(ys)]


# ---------------- Dataset Loader ----------------
class DatasetLoader:
    def __init__(self, images_dir, labels_dir):
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.image_paths = sorted(glob.glob(os.path.join(images_dir, "*.*")))

    def load_annotations(self, image_path):
        img_name = os.path.basename(image_path)
        label_file = os.path.join(self.labels_dir, os.path.splitext(img_name)[0] + ".txt")
        if not os.path.exists(label_file):
            return []
        img = Image.open(image_path)
        width, height = img.size
        with open(label_file, "r") as f:
            return [parse_label_line(line, width, height) for line in f.readlines()]


# ---------------- Post Processor ----------------
class ResultsPostProcessor:
    def process(self, results=None, model_type: str = None):
        if model_type in ["sam", "yolo"]:
            boxes_coords = []
            conf_values = []
            boxes_all = results[0].boxes
            for box in boxes_all:
                boxes_coords.append(box.xyxy.cpu().numpy().tolist()[0])
                conf_values.append(box.conf.cpu().numpy().tolist()[0])
        elif model_type == "grounding_dino":
            boxes_coords = results[0]["boxes"].cpu().numpy().tolist()
            conf_values = results[0]["scores"].cpu().numpy().tolist()
        return boxes_coords, conf_values


# ---------------- Evaluator ----------------
class Evaluator:
    def __init__(self, model, model_type):
        self.model = model
        self.model_type = model_type
        self.post_processor = ResultsPostProcessor()

    def predict_once(self, image_path, prompt_filter="crack", base_conf=0.01):
        """Single inference pass with a low confidence threshold."""
        if self.model_type == "sam":
            results = self.model.predict(path_to_image=image_path, prompt_filter=prompt_filter)
        elif self.model_type == "grounding_dino":
            results = self.model.predict(
                path_to_image=image_path, prompt_filter=[[prompt_filter]], conf_thresh=base_conf
            )
        elif self.model_type == "yolo":
            results = self.model.predict(source=image_path, save=False, conf=0.01)
        boxes_coords, conf_values = self.post_processor.process(results, self.model_type)
        return boxes_coords, conf_values


# ---------------- AP50 Calculator ----------------
def compute_ap50(pred_boxes_all, gt_boxes_all):
    """
    Compute AP50 using pycocotools COCOeval.
    """

    images = []
    annotations = []
    detections = []

    ann_id = 1
    img_id_map = {}

    # ---- Build COCO GT ----
    for i, (img_path, gt_boxes) in enumerate(gt_boxes_all.items()):
        img_id = i + 1
        img_id_map[img_path] = img_id

        images.append({"id": img_id, "file_name": os.path.basename(img_path)})

        for gt in gt_boxes:
            x1, y1, x2, y2 = gt
            w = x2 - x1
            h = y2 - y1

            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": 1,
                    "bbox": [x1, y1, w, h],
                    "area": w * h,
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    coco_gt_dict = {"images": images, "annotations": annotations, "categories": [{"id": 1, "name": "object"}]}

    # ---- Build detections ----
    for img_path, (boxes, confs) in pred_boxes_all.items():
        img_id = img_id_map[img_path]

        for box, score in zip(boxes, confs):
            x1, y1, x2, y2 = box
            w = x2 - x1
            h = y2 - y1

            detections.append({"image_id": img_id, "category_id": 1, "bbox": [x1, y1, w, h], "score": float(score)})

    # ---- No detections at all (e.g. prompt matched nothing) ----
    # pycocotools' loadRes crashes on an empty result list; with no predictions
    # every GT object is missed, so AP50 = 0.
    if not detections:
        print("[compute_ap50] no detections for the whole set -> AP50 = 0.0")
        return 0.0

    # ---- Write temporary json ----
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f_gt:
        json.dump(coco_gt_dict, f_gt)
        gt_path = f_gt.name

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f_dt:
        json.dump(detections, f_dt)
        dt_path = f_dt.name

    # ---- Run COCOeval ----
    coco_gt = COCO(gt_path)
    coco_dt = coco_gt.loadRes(dt_path)

    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")

    coco_eval.params.iouThrs = np.array([0.5])  # AP50 only
    coco_eval.params.maxDets = [100, 300, 1000]

    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    ap50 = coco_eval.stats[0]

    return float(ap50)


# ---------------- Full Evaluator ----------------
class FullEvaluator:
    def __init__(self, precomputed_preds, dataset_loader):
        self.preds = precomputed_preds
        self.dataset_loader = dataset_loader

    def evaluate(self):
        # Prepare GT and pred boxes
        gt_boxes_all = {img: self.dataset_loader.load_annotations(img) for img in self.dataset_loader.image_paths}
        pred_boxes_all = {}
        for img_path in tqdm(self.dataset_loader.image_paths):
            boxes, confs = self.preds[img_path]
            pred_boxes_all[img_path] = (boxes, confs)

        # Compute AP50
        ap50 = compute_ap50(pred_boxes_all, gt_boxes_all)

        return {"AP50Box": ap50}


# =======================
# MAIN LOOP - MULTIPLE DATASETS
# =======================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Zero-shot MG-SAM / MG-GD on the test split (needs MG-SAM-AL runs).")
    parser.add_argument("--datasets", nargs="+", default=None, help="default: all 15 datasets of the paper")
    parser.add_argument("--methods", nargs="+", default=["sam", "grounding_dino"], choices=["sam", "grounding_dino"])
    parser.add_argument("--budgets", nargs="+", type=int, default=[20, 40, 80, 160], help="total labeling budgets")
    parser.add_argument("--repeats", type=int, default=3, help="repeats 0..n-1 (seeds 42, 43, ...)")
    args = parser.parse_args()

    # imported here (not at module level) so that other scripts can reuse the
    # evaluation helpers above without triggering the HuggingFace login
    from src.models.grounding_dino_model import GroundingDinoSingleton

    DATASET_NAMES = [
        "bee_subset_1",
        "african-wildlife_buffalo",
        "african-wildlife_elephant",
        "african-wildlife_rhino",
        "african-wildlife_zebra",
        "construction-ppe_vest",
        "wheat_arvalis_1",
        "wheat_arvalis_3",
        "wheat_ethz_1",
        "wheat_rres_1",
        "homeobjects_chair",
        "homeobjects_table",
        "homeobjects_potted_plant",
        "homeobjects_lamp",
        "crack-seg",
    ]
    if args.datasets:
        DATASET_NAMES = args.datasets
    obj_list = [b // 2 for b in args.budgets]  # objects per subset -> total labeling budgets of 20/40/80/160
    repeat_seed_list = [(r, 42 + r) for r in range(args.repeats)]

    base_data_dir = "data/datasets"
    base_runs_dir = "runs"

    model_path_sam = "resources/sam3.pt"
    save_flag = False

    model_map = {}
    if "sam" in args.methods:
        model_map["sam"] = SamSingleton(model_path=model_path_sam, conf_thresh=0.01, save_flag=save_flag)
    if "grounding_dino" in args.methods:
        model_map["grounding_dino"] = GroundingDinoSingleton()

    for method_type in args.methods:
        for dataset_name in DATASET_NAMES:
            print(f"\n=== DATASET: {dataset_name} ===")
            test_images = os.path.join(base_data_dir, dataset_name, "images", "test")
            test_labels = os.path.join(base_data_dir, dataset_name, "labels", "test")

            for obj_n in obj_list:
                for repeat_x, seed_y in repeat_seed_list:
                    prompt_path = os.path.join(
                        base_runs_dir,
                        dataset_name,
                        "sam",
                        f"obj_{obj_n}",
                        f"repeat_{repeat_x}_seed_{seed_y}",
                        "best_prompt.txt",
                    )
                    prompt_filter = load_best_prompt(prompt_path)
                    print(
                        f"\nDataset={dataset_name}, obj={obj_n}, repeat={repeat_x}_seed={seed_y}, prompt='{prompt_filter}'"  # noqa: E501
                    )

                    evaluator = Evaluator(model_map[method_type], method_type)
                    test_dataset = DatasetLoader(test_images, test_labels)

                    print(f"prompt_filter={prompt_filter}")
                    precomputed_test = {
                        img: evaluator.predict_once(img, prompt_filter, base_conf=0.01)
                        for img in tqdm(test_dataset.image_paths)
                    }

                    full_eval = FullEvaluator(precomputed_test, test_dataset)
                    test_metrics = full_eval.evaluate()

                    path_to_save_results = f"{base_runs_dir}/{dataset_name}/vanilla_{method_type}/obj_{obj_n}/repeat_{repeat_x}_seed_{seed_y}/eval_test/"  # noqa: E501
                    os.makedirs(path_to_save_results, exist_ok=True)
                    file_path = os.path.join(path_to_save_results, "metrics.json")
                    with open(file_path, "w", encoding="utf-8") as f:
                        json.dump(test_metrics, f, ensure_ascii=False, indent=4)
