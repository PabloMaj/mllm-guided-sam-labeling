import gc
import random
import shutil
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import yaml
from ultralytics import YOLO

from src.data.dataset_layout import DatasetLayout
from src.data.dataset_preparation import prepare_labeled_unlabeled_with_object_budget
from src.data.dataset_preparation_coreset import prepare_labeled_unlabeled_coreset
from src.data.loaders import load_images_and_labels
from src.data.task_detection import TaskType, detect_task_from_labels
from src.experiment_logger import ExperimentLogger
from src.labeling.match_score import DetectionMatchScore, SegmentationMatchScore
from src.labeling.prompt_optimizer import SAM3PromptOptimizer
from src.labeling.sam_auto_labeler import SAM3AutoLabeler
from src.labeling.yolo_weak_auto_labeler import WeakYoloSingleton, YOLOWeakAutoLabeler
from src.models.sam_model import SamSingleton
from src.models.yolo_train_eval import YOLOEvaluator, YOLOTrainer


def cuda_cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


class ExperimentMode(Enum):
    STANDARD = "standard"
    WEAK_YOLO_PSEUDO = "weak_yolo_pseudo"
    SAM3_PSEUDO = "sam3_pseudo"
    WEAK_YOLO_PSEUDO_AL = "weak_yolo_pseudo_al"
    WEAK_YOLO_KD = "weak_yolo_kd"
    WEAK_YOLO_UNBIASED_TEACHER = "weak_yolo_unbiased_teacher"


# PPL-KD and UTv2 reuse the stage-1 model (trained on the labeled subset only) of an
# earlier run with the same budget and seed, which samples the same labeled subset.
SUBDIRS_SHARED_STAGE1 = ["weak_yolo_v2", "weak_yolo_kd", "weak_yolo_ub"]


def require_ultralytics_84(method: str):
    import ultralytics

    major, minor = (int(x) for x in ultralytics.__version__.split(".")[:2])
    if (major, minor) < (8, 4):
        raise RuntimeError(
            f"{method} needs ultralytics 8.4.x (found {ultralytics.__version__}). Run it with:\n"
            "  run_ssl python -m src.experiment ...   (Linux: ./run_ssl.sh ...)"
        )


class VisionTaskExperiment:
    def __init__(
        self,
        dataset_root: Path,
        data_yaml: str,
        output_root: Path,
        model_name: str,
        random_state: int = 42,
    ):
        # ------------------------------------------------------------------
        # Core configuration
        # ------------------------------------------------------------------
        self.dataset = DatasetLayout(dataset_root)
        self.data_yaml = data_yaml
        # absolute: ultralytics 8.4 places a relative `project` under runs/<task>/ (same location in 8.3)
        self.output_root = Path(output_root).resolve()
        self.model_name = model_name
        self.random_state = random_state
        self.rng = random.Random(random_state)

        # ------------------------------------------------------------------
        # Logging
        # ------------------------------------------------------------------
        self.logger = ExperimentLogger(self.output_root)

        # ------------------------------------------------------------------
        # Dataset metadata (classes, task type)
        # ------------------------------------------------------------------
        self.class_names, self.nc = self._load_class_metadata(self.data_yaml)
        self.task = detect_task_from_labels(self.dataset.labels("train"))

        # ------------------------------------------------------------------
        # Model resolution (task-aware)
        # ------------------------------------------------------------------
        self.model_weights = self._resolve_model_weights()

        # ------------------------------------------------------------------
        # Evaluation metric (task-aware)
        # ------------------------------------------------------------------
        self.metric = self._resolve_metric()

        # ------------------------------------------------------------------
        # Sanity logs
        # ------------------------------------------------------------------
        self.logger.info(f"Detected task: {self.task.value}")
        self.logger.info(f"Classes ({self.nc}): {self.class_names}")

    def _load_class_metadata(self, data_yaml: Path) -> tuple[dict[int, str], int]:
        with open(data_yaml, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        if "names" not in data:
            raise ValueError("data.yaml must contain 'names' field")

        class_names = {int(k): v for k, v in data["names"].items()}
        nc = len(class_names)

        return class_names, nc

    def _resolve_metric(self):
        if self.task == TaskType.DETECT:
            return DetectionMatchScore()
        if self.task == TaskType.SEGMENT:
            return SegmentationMatchScore()
        raise ValueError(f"Unsupported task: {self.task}")

    def _resolve_model_weights(self) -> str:
        if self.task == TaskType.DETECT:
            return f"{self.model_name}.pt"
        if self.task == TaskType.SEGMENT:
            return f"{self.model_name}-seg.pt"
        raise ValueError(f"Unsupported task: {self.task}")

    def _save_metadata(self, work_dir: Path, metadata: dict):
        metadata = dict(metadata)
        metadata["timestamp"] = datetime.now().isoformat()
        metadata["random_state"] = self.random_state

        meta_path = work_dir / "metadata.yaml"
        with open(meta_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(metadata, f, sort_keys=False)

    def _find_best_conf_threshold(self, weights: Path, data_yaml: Path, work_dir: Path) -> float:

        model = YOLO(weights)
        with torch.no_grad():
            results = model.val(
                data=str(data_yaml), save_json=True, plots=True, project=work_dir, name="stage1_conf_score_thresh"
            )
        f1_curve = results.box.f1_curve.flatten()
        best_idx = f1_curve.argmax()
        conf_thresholds = np.linspace(0, 1, len(f1_curve))
        best_conf = conf_thresholds[best_idx]
        self.logger.info(f"best_conf={best_conf}")

        del results
        del model
        cuda_cleanup()

        return best_conf

    def run(self, mode: ExperimentMode, repeats: int = 1, **kwargs):
        self.logger.info(f"Running mode: {mode.value}, repeats={repeats}")

        all_results = []

        for i in range(repeats):
            seed = self.random_state + i
            self.rng.seed(seed)

            self.logger.info(f"=== REPEAT {i + 1}/{repeats} (seed={seed}) ===")

            cuda_cleanup()

            if mode == ExperimentMode.STANDARD:
                result, work_dir = self._run_standard(repeat_idx=i, **kwargs)
            elif mode == ExperimentMode.WEAK_YOLO_PSEUDO:
                result, work_dir = self._run_weak_yolo_pseudo(repeat_idx=i, **kwargs)
            elif mode == ExperimentMode.SAM3_PSEUDO:
                result, work_dir = self._run_sam3_pseudo(repeat_idx=i, **kwargs)
            elif mode == ExperimentMode.WEAK_YOLO_PSEUDO_AL:
                result, work_dir = self._run_weak_yolo_pseudo_al(repeat_idx=i, **kwargs)
            elif mode == ExperimentMode.WEAK_YOLO_KD:
                result, work_dir = self._run_weak_yolo_kd(repeat_idx=i, **kwargs)
            elif mode == ExperimentMode.WEAK_YOLO_UNBIASED_TEACHER:
                result, work_dir = self._run_unbiased_teacher(repeat_idx=i, **kwargs)
            else:
                raise ValueError(f"Unsupported mode: {mode}")

            metadata = dict(mode=mode.value, repeat_idx=i, seed=seed, model_weights=self.model_weights, results=result)
            fields = [
                "target_objects_train",
                "target_objects_val",
                "llm_model",
                "max_iters_prompt_optimizer",
                "max_desc_words",
                "train_kwargs",
                "test_kwargs",
            ]
            for f in fields:
                if f in kwargs:
                    metadata[f] = (kwargs[f],)

            self._save_metadata(work_dir, metadata)
            all_results.append(result)

        return all_results

    def _run_standard(self, train_kwargs: dict, test_kwargs: dict, repeat_idx: int = 0):
        self.logger.info("STANDARD: training on full dataset")

        work_dir = self.output_root / "standard_yolo_v2" / f"repeat_{repeat_idx}_seed_{self.random_state + repeat_idx}"

        work_dir.mkdir(parents=True, exist_ok=True)

        # ----------------------------------------------------
        # (1) Training model on the fully labeled train split (val split used for model selection)
        # ----------------------------------------------------
        self.logger.info("(1) Training model on the fully labeled train split")

        trainer = YOLOTrainer(
            model_weights=self.model_weights, data_yaml=str(self.data_yaml), output_dir=work_dir / "train"
        )

        train_kwargs = dict(train_kwargs, seed=self.random_state + repeat_idx)
        _ = trainer.train(**train_kwargs, project=work_dir, name="train")
        final_weights = work_dir / "train/weights/best.pt"

        del trainer
        cuda_cleanup()

        # ----------------------------------------------------
        # (2) Final evaluation using test set
        # ----------------------------------------------------
        self.logger.info("(2) Final evaluation using test set")

        evaluator = YOLOEvaluator(
            weights_path=str(final_weights),
            data_yaml=str(self.data_yaml),
            output_dir=work_dir / "eval_test",
        )

        test_results = evaluator.test(**test_kwargs, project=work_dir, name="eval_test")

        del evaluator
        cuda_cleanup()

        return test_results.results_dict, work_dir

    def _run_weak_yolo_pseudo(
        self,
        target_objects_train: int,
        target_objects_val: int,
        train_kwargs: Dict,
        test_kwargs: Dict,
        repeat_idx: int = 0,
    ):
        self.logger.info("WEAK YOLO PSEUDO-LABELING")

        work_dir = (
            self.output_root
            / "weak_yolo_v2"
            / f"obj_{target_objects_train}"
            / f"repeat_{repeat_idx}_seed_{self.random_state + repeat_idx}"
        )
        work_dir.mkdir(parents=True, exist_ok=True)

        # ----------------------------------------------------
        # (1) Prepare sets of labeled and unlabeled samples for training
        # ----------------------------------------------------
        self.logger.info("(1) Prepare sets of labeled and unlabeled samples for training")

        labeled_img_dir_train = work_dir / "labeled/images"
        labeled_lbl_dir_train = work_dir / "labeled/labels"
        unlabeled_img_dir_train = work_dir / "unlabeled/images"

        train_imgs = sorted(self.dataset.images("train").glob("*.*"))

        stats_train = prepare_labeled_unlabeled_with_object_budget(
            images=train_imgs,
            labels_dir=self.dataset.labels("train"),
            labeled_img_dir=labeled_img_dir_train,
            labeled_lbl_dir=labeled_lbl_dir_train,
            unlabeled_img_dir=unlabeled_img_dir_train,
            target_objects=target_objects_train,
            rng=self.rng,
            mask_mode="mean",
            task=self.task.value,
        )
        print(stats_train)

        # ----------------------------------------------------
        # (2) Prepare set of labeled samples for validation
        # ----------------------------------------------------
        self.logger.info("(2) Prepare set of labeled samples for validation")

        labeled_img_dir_val = work_dir / "val/images"
        labeled_lbl_dir_val = work_dir / "val/labels"
        unlabeled_img_val = work_dir / "_tmp_ignore"

        val_imgs = sorted(self.dataset.images("val").glob("*.*"))

        stats_val = prepare_labeled_unlabeled_with_object_budget(
            images=val_imgs,
            labels_dir=self.dataset.labels("val"),
            labeled_img_dir=labeled_img_dir_val,
            labeled_lbl_dir=labeled_lbl_dir_val,
            unlabeled_img_dir=unlabeled_img_val,
            target_objects=target_objects_val,
            rng=self.rng,
            mask_mode="mean",
            task=self.task.value,
        )
        print(stats_val)

        # ----------------------------------------------------
        # (3) First train with small set of labeled samples
        # ----------------------------------------------------
        self.logger.info("(3) First train with small set of labeled samples")

        train_path = labeled_img_dir_train.relative_to(work_dir)
        val_path = labeled_img_dir_val.relative_to(work_dir)

        labeled_yaml = work_dir / "labeled.yaml"
        labeled_yaml.write_text(
            f"""
            train: {train_path.as_posix()}
            val: {val_path.as_posix()}

            nc: {self.nc}
            names: {self.class_names}
            """
        )

        trainer1 = YOLOTrainer(
            model_weights=self.model_weights, data_yaml=str(labeled_yaml), output_dir=work_dir / "stage1"
        )

        _ = trainer1.train(**train_kwargs, project=work_dir, name="stage1")
        weak_weights = work_dir / "stage1/weights/best.pt"

        del trainer1
        cuda_cleanup()

        # additional validation to extract optimal working point (maximizing F1-score)
        best_conf = self._find_best_conf_threshold(weights=weak_weights, data_yaml=labeled_yaml, work_dir=work_dir)

        # ----------------------------------------------------
        # (4) Pseudo labeling pool of unlabeled samples
        # ----------------------------------------------------
        self.logger.info("(4) Pseudo labeling pool of unlabeled samples")

        weak_yolo = WeakYoloSingleton(
            model_path=str(weak_weights),
            conf_thresh=best_conf,
        )

        labeler = YOLOWeakAutoLabeler(yolo=weak_yolo, class_id=0, conf_thresh=best_conf, task=self.task.value)

        pseudo_lbl_dir = work_dir / "pseudo/labels"
        pseudo_lbl_dir.mkdir(parents=True, exist_ok=True)

        labeler.label_folder(
            image_dir=unlabeled_img_dir_train,
            out_label_dir=pseudo_lbl_dir,
        )

        del labeler
        del weak_yolo
        WeakYoloSingleton._instance = None
        cuda_cleanup()

        # ----------------------------------------------------
        # (5) Mixed train with samples with labels and pseudo-labels
        # ----------------------------------------------------
        self.logger.info("(5) Mixed train with samples with labels and pseudo-labels")

        mixed_img_dir = work_dir / "mixed/images"
        mixed_lbl_dir = work_dir / "mixed/labels"
        mixed_img_dir.mkdir(parents=True, exist_ok=True)
        mixed_lbl_dir.mkdir(parents=True, exist_ok=True)

        for img in labeled_img_dir_train.glob("*"):
            shutil.copy(img, mixed_img_dir / img.name)
            shutil.copy(
                labeled_lbl_dir_train / f"{img.stem}.txt",
                mixed_lbl_dir / f"{img.stem}.txt",
            )

        for img in unlabeled_img_dir_train.glob("*"):
            lbl = pseudo_lbl_dir / f"{img.stem}.txt"
            if lbl.exists():
                shutil.copy(img, mixed_img_dir / img.name)
                shutil.copy(lbl, mixed_lbl_dir / lbl.name)

        mixed_path = mixed_img_dir.relative_to(work_dir)
        val_path = labeled_img_dir_val.relative_to(work_dir)

        mixed_yaml = work_dir / "mixed.yaml"
        mixed_yaml.write_text(
            f"""
            train: {mixed_path.as_posix()}
            val: {val_path.as_posix()}

            nc: {self.nc}
            names: {self.class_names}
            """
        )

        trainer2 = YOLOTrainer(
            model_weights=self.model_weights, data_yaml=str(mixed_yaml), output_dir=work_dir / "stage2"
        )

        _ = trainer2.train(**train_kwargs, project=work_dir, name="stage2")
        final_weights = work_dir / "stage2/weights/best.pt"

        del trainer2
        cuda_cleanup()

        # ----------------------------------------------------
        # (6) Final evaluation using test set
        # ----------------------------------------------------
        self.logger.info("(6) Final evaluation using test set")

        evaluator = YOLOEvaluator(
            weights_path=str(final_weights),
            data_yaml=str(self.data_yaml),
            output_dir=work_dir / "eval_test",
        )

        test_results = evaluator.test(**test_kwargs, project=work_dir, name="eval_test")

        del evaluator
        cuda_cleanup()

        return test_results.results_dict, work_dir

    def _run_sam3_pseudo(
        self,
        target_objects_train: int,
        target_objects_val: int,
        train_kwargs: Dict,
        test_kwargs: Dict,
        llm_model: str,
        max_iters_prompt_optimizer: int,
        max_desc_words: int,
        repeat_idx: int = 0,
    ):
        self.logger.info("SAM LABELING")

        work_dir = (
            self.output_root
            / "sam"
            / f"obj_{target_objects_train}"
            / f"repeat_{repeat_idx}_seed_{self.random_state + repeat_idx}"
        )
        work_dir.mkdir(parents=True, exist_ok=True)

        # ----------------------------------------------------
        # (1) Prepare sets of labeled and unlabeled samples for training
        # ----------------------------------------------------
        self.logger.info("(1) Prepare sets of labeled and unlabeled samples for training")

        train_imgs = sorted(self.dataset.images("train").glob("*.*"))

        labeled_img_dir_train = work_dir / "labeled/images"
        labeled_lbl_dir_train = work_dir / "labeled/labels"
        unlabeled_img_dir_train = work_dir / "unlabeled/images"

        stats_train = prepare_labeled_unlabeled_with_object_budget(
            images=train_imgs,
            labels_dir=self.dataset.labels("train"),
            labeled_img_dir=labeled_img_dir_train,
            labeled_lbl_dir=labeled_lbl_dir_train,
            unlabeled_img_dir=unlabeled_img_dir_train,
            target_objects=target_objects_train,
            rng=self.rng,
            mask_mode="mean",
            task=self.task.value,
        )
        print(stats_train)

        # ----------------------------------------------------
        # (2) Prepare set of labeled samples for validation
        # ----------------------------------------------------
        self.logger.info("(2) Prepare set of labeled samples for validation")

        val_imgs = sorted(self.dataset.images("val").glob("*.*"))

        labeled_img_dir_val = work_dir / "val/images"
        labeled_lbl_dir_val = work_dir / "val/labels"
        unlabeled_img_val = work_dir / "_tmp_ignore"

        stats_val = prepare_labeled_unlabeled_with_object_budget(
            images=val_imgs,
            labels_dir=self.dataset.labels("val"),
            labeled_img_dir=labeled_img_dir_val,
            labeled_lbl_dir=labeled_lbl_dir_val,
            unlabeled_img_dir=unlabeled_img_val,
            target_objects=target_objects_val,
            rng=self.rng,
            mask_mode="mean",
            task=self.task.value,
        )
        print(stats_val)

        # ----------------------------------------------------
        # (3) Determine best description for marked objects
        # ----------------------------------------------------
        train_images, train_labels = load_images_and_labels(labeled_img_dir_train, labeled_lbl_dir_train)
        val_images, val_labels = load_images_and_labels(labeled_img_dir_val, labeled_lbl_dir_val)

        optimizer = SAM3PromptOptimizer(
            sam_model_path="resources/sam3.pt",
            llm_model=llm_model,
            task=self.task.value,
            max_iters=max_iters_prompt_optimizer,
            max_desc_words=max_desc_words,
        )

        prompt_optimizer_dir = work_dir / "prompt_optimizer"
        prompt_optimizer_dir.mkdir(parents=True, exist_ok=True)

        best = optimizer.optimize(
            train_images=train_images,
            train_yolo_labels=train_labels,
            val_images=val_images,
            val_yolo_labels=val_labels,
            workdir=prompt_optimizer_dir,
        )

        del optimizer
        cuda_cleanup()

        self.logger.info(f"BEST PROMPT:\n{best['desc']}\nAP50: {best['iou']:.4f}")
        # "AP50:" line = validation matching score S (file format of the paper's runs)
        best_prompt_file = work_dir / "best_prompt.txt"
        with open(best_prompt_file, "w", encoding="utf-8") as f:
            f.write(f"BEST PROMPT:\n{best['desc']}\nAP50: {best['iou']:.4f}")

        prompt_filter = best["desc"]
        print(f"prompt_filter={prompt_filter}")

        # ----------------------------------------------------
        # (4) Pseudo labeling pool of unlabeled samples with SAM
        # ----------------------------------------------------
        self.logger.info("(4) Pseudo labeling pool of unlabeled samples with SAM")

        model_sam = SamSingleton(
            model_path="resources/sam3.pt",
        )
        labeler = SAM3AutoLabeler(sam=model_sam, task=self.task.value, class_id=0)

        pseudo_lbl_dir = work_dir / "pseudo/labels"
        pseudo_lbl_dir.mkdir(parents=True, exist_ok=True)

        labeler.label_folder(
            image_dir=unlabeled_img_dir_train,
            out_label_dir=pseudo_lbl_dir,
            prompt_filter=prompt_filter,
            visualize=False,
        )

        del labeler
        del model_sam
        SamSingleton.reset()
        cuda_cleanup()

        # ----------------------------------------------------
        # (5) Mixed train with samples with labels and pseudo-labels
        # ----------------------------------------------------
        self.logger.info("(5) Mixed train with samples with labels and pseudo-labels")

        mixed_img_dir = work_dir / "mixed/images"
        mixed_lbl_dir = work_dir / "mixed/labels"
        mixed_img_dir.mkdir(parents=True, exist_ok=True)
        mixed_lbl_dir.mkdir(parents=True, exist_ok=True)

        for img in labeled_img_dir_train.glob("*"):
            shutil.copy(img, mixed_img_dir / img.name)
            shutil.copy(
                labeled_lbl_dir_train / f"{img.stem}.txt",
                mixed_lbl_dir / f"{img.stem}.txt",
            )

        for img in unlabeled_img_dir_train.glob("*"):
            lbl = pseudo_lbl_dir / f"{img.stem}.txt"
            if lbl.exists():
                shutil.copy(img, mixed_img_dir / img.name)
                shutil.copy(lbl, mixed_lbl_dir / lbl.name)

        mixed_path = mixed_img_dir.relative_to(work_dir)
        val_path = labeled_img_dir_val.relative_to(work_dir)

        mixed_yaml = work_dir / "mixed.yaml"
        mixed_yaml.write_text(
            f"""
            train: {mixed_path.as_posix()}
            val: {val_path.as_posix()}

            nc: {self.nc}
            names: {self.class_names}
            """
        )

        trainer = YOLOTrainer(
            model_weights=self.model_weights, data_yaml=str(mixed_yaml), output_dir=work_dir / "yolo_train"
        )

        _ = trainer.train(**train_kwargs, project=work_dir, name="yolo_train")
        final_weights = work_dir / "yolo_train/weights/best.pt"

        del trainer
        cuda_cleanup()

        # ----------------------------------------------------
        # (6) Final evaluation using test set
        # ----------------------------------------------------
        self.logger.info("(6) Final evaluation using test set")

        evaluator = YOLOEvaluator(
            weights_path=str(final_weights),
            data_yaml=str(self.data_yaml),
            output_dir=work_dir / "eval_test",
        )

        test_results = evaluator.test(**test_kwargs, project=work_dir, name="eval_test")

        del evaluator
        cuda_cleanup()

        return test_results.results_dict, work_dir

    def _run_weak_yolo_pseudo_al(
        self,
        target_objects_train: int,
        target_objects_val: int,
        train_kwargs: Dict,
        test_kwargs: Dict,
        repeat_idx: int = 0,
    ):
        self.logger.info("WEAK YOLO PSEUDO-LABELING + ACTIVE LEARNING (Core-Set)")

        seed = self.random_state + repeat_idx
        work_dir = (
            self.output_root / "weak_yolo_al" / f"obj_{target_objects_train}" / f"repeat_{repeat_idx}_seed_{seed}"
        )
        work_dir.mkdir(parents=True, exist_ok=True)

        # ----------------------------------------------------
        # (1) Prepare labeled/unlabeled split for train via Core-Set
        # ----------------------------------------------------
        self.logger.info("(1) Core-Set selection of labeled train samples")

        labeled_img_dir_train = work_dir / "labeled/images"
        labeled_lbl_dir_train = work_dir / "labeled/labels"
        unlabeled_img_dir_train = work_dir / "unlabeled/images"

        train_imgs = sorted(self.dataset.images("train").glob("*.*"))

        stats_train = prepare_labeled_unlabeled_coreset(
            images=train_imgs,
            labels_dir=self.dataset.labels("train"),
            labeled_img_dir=labeled_img_dir_train,
            labeled_lbl_dir=labeled_lbl_dir_train,
            unlabeled_img_dir=unlabeled_img_dir_train,
            target_objects=target_objects_train,
            rng=self.rng,
            mask_mode="mean",
            task=self.task.value,
            seed=seed,
        )
        print(stats_train)

        # ----------------------------------------------------
        # (2) Prepare labeled val samples via Core-Set
        # ----------------------------------------------------
        self.logger.info("(2) Core-Set selection of labeled val samples")

        labeled_img_dir_val = work_dir / "val/images"
        labeled_lbl_dir_val = work_dir / "val/labels"
        unlabeled_img_val = work_dir / "_tmp_ignore"

        val_imgs = sorted(self.dataset.images("val").glob("*.*"))

        stats_val = prepare_labeled_unlabeled_coreset(
            images=val_imgs,
            labels_dir=self.dataset.labels("val"),
            labeled_img_dir=labeled_img_dir_val,
            labeled_lbl_dir=labeled_lbl_dir_val,
            unlabeled_img_dir=unlabeled_img_val,
            target_objects=target_objects_val,
            rng=self.rng,
            mask_mode="mean",
            task=self.task.value,
            seed=seed,
        )
        print(stats_val)

        # ----------------------------------------------------
        # (3) First train with small labeled set
        # ----------------------------------------------------
        self.logger.info("(3) First train with small set of labeled samples")

        train_path = labeled_img_dir_train.relative_to(work_dir)
        val_path = labeled_img_dir_val.relative_to(work_dir)

        labeled_yaml = work_dir / "labeled.yaml"
        labeled_yaml.write_text(
            f"""
            train: {train_path.as_posix()}
            val: {val_path.as_posix()}

            nc: {self.nc}
            names: {self.class_names}
            """
        )

        trainer1 = YOLOTrainer(
            model_weights=self.model_weights, data_yaml=str(labeled_yaml), output_dir=work_dir / "stage1"
        )

        _ = trainer1.train(**train_kwargs, project=work_dir, name="stage1")
        weak_weights = work_dir / "stage1/weights/best.pt"

        del trainer1
        cuda_cleanup()

        best_conf = self._find_best_conf_threshold(weights=weak_weights, data_yaml=labeled_yaml, work_dir=work_dir)

        # ----------------------------------------------------
        # (4) Pseudo-label unlabeled pool with weak YOLO
        # ----------------------------------------------------
        self.logger.info("(4) Pseudo labeling pool of unlabeled samples")

        weak_yolo = WeakYoloSingleton(
            model_path=str(weak_weights),
            conf_thresh=best_conf,
        )

        labeler = YOLOWeakAutoLabeler(yolo=weak_yolo, class_id=0, conf_thresh=best_conf, task=self.task.value)

        pseudo_lbl_dir = work_dir / "pseudo/labels"
        pseudo_lbl_dir.mkdir(parents=True, exist_ok=True)

        labeler.label_folder(
            image_dir=unlabeled_img_dir_train,
            out_label_dir=pseudo_lbl_dir,
        )

        del labeler
        del weak_yolo
        WeakYoloSingleton._instance = None
        cuda_cleanup()

        # ----------------------------------------------------
        # (5) Mixed train: labeled + pseudo-labeled
        # ----------------------------------------------------
        self.logger.info("(5) Mixed train with samples with labels and pseudo-labels")

        mixed_img_dir = work_dir / "mixed/images"
        mixed_lbl_dir = work_dir / "mixed/labels"
        mixed_img_dir.mkdir(parents=True, exist_ok=True)
        mixed_lbl_dir.mkdir(parents=True, exist_ok=True)

        for img in labeled_img_dir_train.glob("*"):
            shutil.copy(img, mixed_img_dir / img.name)
            shutil.copy(
                labeled_lbl_dir_train / f"{img.stem}.txt",
                mixed_lbl_dir / f"{img.stem}.txt",
            )

        for img in unlabeled_img_dir_train.glob("*"):
            lbl = pseudo_lbl_dir / f"{img.stem}.txt"
            if lbl.exists():
                shutil.copy(img, mixed_img_dir / img.name)
                shutil.copy(lbl, mixed_lbl_dir / lbl.name)

        mixed_path = mixed_img_dir.relative_to(work_dir)
        val_path = labeled_img_dir_val.relative_to(work_dir)

        mixed_yaml = work_dir / "mixed.yaml"
        mixed_yaml.write_text(
            f"""
            train: {mixed_path.as_posix()}
            val: {val_path.as_posix()}

            nc: {self.nc}
            names: {self.class_names}
            """
        )

        trainer2 = YOLOTrainer(
            model_weights=self.model_weights, data_yaml=str(mixed_yaml), output_dir=work_dir / "stage2"
        )

        _ = trainer2.train(**train_kwargs, project=work_dir, name="stage2")
        final_weights = work_dir / "stage2/weights/best.pt"

        del trainer2
        cuda_cleanup()

        # ----------------------------------------------------
        # (6) Final evaluation
        # ----------------------------------------------------
        self.logger.info("(6) Final evaluation using test set")

        evaluator = YOLOEvaluator(
            weights_path=str(final_weights),
            data_yaml=str(self.data_yaml),
            output_dir=work_dir / "eval_test",
        )

        test_results = evaluator.test(**test_kwargs, project=work_dir, name="eval_test")

        del evaluator
        cuda_cleanup()

        return test_results.results_dict, work_dir

    # ------------------------------------------------------------------
    # PPL-KD+YOLO and UTv2+YOLO
    # ------------------------------------------------------------------
    def _prepare_random_split(self, work_dir: Path, target_objects_train: int, target_objects_val: int) -> dict:
        """Steps (1)-(2) of PPL: the same random object-budget sampling (and the same RNG calls)."""
        dirs = dict(
            labeled_img_train=work_dir / "labeled/images",
            labeled_lbl_train=work_dir / "labeled/labels",
            unlabeled_img_train=work_dir / "unlabeled/images",
            labeled_img_val=work_dir / "val/images",
            labeled_lbl_val=work_dir / "val/labels",
        )
        self.logger.info("(1) Prepare sets of labeled and unlabeled samples for training")
        print(
            prepare_labeled_unlabeled_with_object_budget(
                images=sorted(self.dataset.images("train").glob("*.*")),
                labels_dir=self.dataset.labels("train"),
                labeled_img_dir=dirs["labeled_img_train"],
                labeled_lbl_dir=dirs["labeled_lbl_train"],
                unlabeled_img_dir=dirs["unlabeled_img_train"],
                target_objects=target_objects_train,
                rng=self.rng,
                mask_mode="mean",
                task=self.task.value,
            )
        )
        self.logger.info("(2) Prepare set of labeled samples for validation")
        print(
            prepare_labeled_unlabeled_with_object_budget(
                images=sorted(self.dataset.images("val").glob("*.*")),
                labels_dir=self.dataset.labels("val"),
                labeled_img_dir=dirs["labeled_img_val"],
                labeled_lbl_dir=dirs["labeled_lbl_val"],
                unlabeled_img_dir=work_dir / "_tmp_ignore",
                target_objects=target_objects_val,
                rng=self.rng,
                mask_mode="mean",
                task=self.task.value,
            )
        )
        return dirs

    def _write_data_yaml(self, path: Path, work_dir: Path, train_dir: Path, val_dir: Path):
        data = {
            "path": work_dir.resolve().as_posix(),
            "train": train_dir.relative_to(work_dir).as_posix(),
            "val": val_dir.relative_to(work_dir).as_posix(),
            "nc": self.nc,
            "names": self.class_names,
        }
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    def _stage1_weights(
        self, work_dir: Path, labeled_yaml: Path, train_kwargs: Dict, target_objects_train: int, repeat_idx: int
    ) -> Path:
        """(3) Model trained on the labeled subset only: reused from an earlier run if possible."""
        run_name = Path(f"obj_{target_objects_train}") / f"repeat_{repeat_idx}_seed_{self.random_state + repeat_idx}"
        for subdir in SUBDIRS_SHARED_STAGE1:
            stage1 = self.output_root / subdir / run_name / "stage1"
            if (stage1 / "weights/best.pt").exists() and (stage1 / "train_history.json").exists():
                self.logger.info(f"(3) Reusing stage-1 weights from {stage1}")
                return stage1 / "weights/best.pt"

        self.logger.info("(3) First train with small set of labeled samples")
        trainer1 = YOLOTrainer(
            model_weights=self.model_weights, data_yaml=str(labeled_yaml), output_dir=work_dir / "stage1"
        )
        _ = trainer1.train(**train_kwargs, project=work_dir, name="stage1")
        del trainer1
        cuda_cleanup()
        return work_dir / "stage1/weights/best.pt"

    def _evaluate_on_test(self, weights: Path, work_dir: Path, test_kwargs: Dict):
        self.logger.info("Final evaluation using test set")
        evaluator = YOLOEvaluator(
            weights_path=str(weights), data_yaml=str(self.data_yaml), output_dir=work_dir / "eval_test"
        )
        test_results = evaluator.test(**test_kwargs, project=work_dir, name="eval_test")
        del evaluator
        cuda_cleanup()
        return test_results.results_dict

    def _run_weak_yolo_kd(
        self,
        target_objects_train: int,
        target_objects_val: int,
        train_kwargs: Dict,
        test_kwargs: Dict,
        repeat_idx: int = 0,
        kd_weight: float = 6.0,
        max_det: int = 25,
    ):
        """PPL-KD+YOLO: PPL whose final model is trained with knowledge distillation from the stage-1 model."""
        require_ultralytics_84("PPL-KD")
        self.logger.info("WEAK YOLO PSEUDO-LABELING + KNOWLEDGE DISTILLATION")

        seed = self.random_state + repeat_idx
        work_dir = (
            self.output_root / "weak_yolo_kd" / f"obj_{target_objects_train}" / f"repeat_{repeat_idx}_seed_{seed}"
        )
        work_dir.mkdir(parents=True, exist_ok=True)

        dirs = self._prepare_random_split(work_dir, target_objects_train, target_objects_val)
        labeled_yaml = work_dir / "labeled.yaml"
        self._write_data_yaml(labeled_yaml, work_dir, dirs["labeled_img_train"], dirs["labeled_img_val"])

        weak_weights = self._stage1_weights(work_dir, labeled_yaml, train_kwargs, target_objects_train, repeat_idx)
        best_conf = self._find_best_conf_threshold(weights=weak_weights, data_yaml=labeled_yaml, work_dir=work_dir)

        self.logger.info("(4) Pseudo labeling pool of unlabeled samples")
        weak_yolo = WeakYoloSingleton(model_path=str(weak_weights), conf_thresh=best_conf, max_det=max_det)
        labeler = YOLOWeakAutoLabeler(yolo=weak_yolo, class_id=0, conf_thresh=best_conf, task=self.task.value)
        pseudo_lbl_dir = work_dir / "pseudo/labels"
        pseudo_lbl_dir.mkdir(parents=True, exist_ok=True)
        labeler.label_folder(image_dir=dirs["unlabeled_img_train"], out_label_dir=pseudo_lbl_dir)
        del labeler, weak_yolo
        WeakYoloSingleton._instance = None
        cuda_cleanup()

        self.logger.info("(5) Mixed train with knowledge distillation from the stage-1 model")
        mixed_img_dir = work_dir / "mixed/images"
        mixed_lbl_dir = work_dir / "mixed/labels"
        mixed_img_dir.mkdir(parents=True, exist_ok=True)
        mixed_lbl_dir.mkdir(parents=True, exist_ok=True)
        for img in dirs["labeled_img_train"].glob("*"):
            shutil.copy(img, mixed_img_dir / img.name)
            shutil.copy(dirs["labeled_lbl_train"] / f"{img.stem}.txt", mixed_lbl_dir / f"{img.stem}.txt")
        for img in dirs["unlabeled_img_train"].glob("*"):
            lbl = pseudo_lbl_dir / f"{img.stem}.txt"
            if lbl.exists():
                shutil.copy(img, mixed_img_dir / img.name)
                shutil.copy(lbl, mixed_lbl_dir / lbl.name)
        mixed_yaml = work_dir / "mixed.yaml"
        self._write_data_yaml(mixed_yaml, work_dir, mixed_img_dir, dirs["labeled_img_val"])

        trainer2 = YOLOTrainer(
            model_weights=self.model_weights, data_yaml=str(mixed_yaml), output_dir=work_dir / "stage2"
        )
        _ = trainer2.train_distill(
            distill_model=str(weak_weights), dis=kd_weight, **train_kwargs, project=work_dir, name="stage2"
        )
        del trainer2
        cuda_cleanup()

        return self._evaluate_on_test(work_dir / "stage2/weights/best.pt", work_dir, test_kwargs), work_dir

    def _run_unbiased_teacher(
        self,
        target_objects_train: int,
        target_objects_val: int,
        train_kwargs: Dict,
        test_kwargs: Dict,
        repeat_idx: int = 0,
    ):
        """UTv2+YOLO: semi-supervised Unbiased Teacher v2 initialised from the stage-1 model (detection only)."""
        require_ultralytics_84("UTv2")
        if self.task != TaskType.DETECT:
            raise ValueError("UTv2 is implemented for object detection only (no instance segmentation).")
        from src.models.utv2 import UnbiasedTeacherV2Trainer, cache_images_to_npy

        self.logger.info("UNBIASED TEACHER V2")

        seed = self.random_state + repeat_idx
        work_dir = (
            self.output_root / "weak_yolo_ub" / f"obj_{target_objects_train}" / f"repeat_{repeat_idx}_seed_{seed}"
        )
        work_dir.mkdir(parents=True, exist_ok=True)

        dirs = self._prepare_random_split(work_dir, target_objects_train, target_objects_val)
        for key in ("labeled_img_train", "labeled_img_val", "unlabeled_img_train"):
            cache_images_to_npy(dirs[key])
        labeled_yaml = work_dir / "labeled.yaml"
        self._write_data_yaml(labeled_yaml, work_dir, dirs["labeled_img_train"], dirs["labeled_img_val"])

        weak_weights = self._stage1_weights(work_dir, labeled_yaml, train_kwargs, target_objects_train, repeat_idx)

        self.logger.info("(4) Training with Unbiased Teacher v2")
        trainer2 = UnbiasedTeacherV2Trainer(
            model_weights=str(weak_weights), output_dir=work_dir / "stage2", config=None
        )
        _ = trainer2.train_from_dirs(
            labeled_yaml=str(labeled_yaml),
            unlabeled_images_dir=dirs["unlabeled_img_train"],
            epochs=train_kwargs.get("epochs"),
            batch_size=train_kwargs.get("batch"),
            val_batch_size=test_kwargs.get("batch"),
            img_size=train_kwargs.get("imgsz"),
            patience=train_kwargs.get("patience", 50),
        )
        final_weights = trainer2.final_weights_path
        del trainer2
        cuda_cleanup()

        return self._evaluate_on_test(final_weights, work_dir, test_kwargs), work_dir


# Method IDs used in the paper -> experiment mode
METHODS = {
    "ub": ExperimentMode.STANDARD,  # Fully Supervised Baseline (UB+YOLO)
    "ppl": ExperimentMode.WEAK_YOLO_PSEUDO,  # Progressive Pseudo-Labeling (PPL+YOLO); stage 1 = LB+YOLO
    "ppl-kcg": ExperimentMode.WEAK_YOLO_PSEUDO_AL,  # PPL with k-Center Greedy selection (PPL-KCG+YOLO)
    "mg-sam-al": ExperimentMode.SAM3_PSEUDO,  # proposed MLLM-Guided SAM-Assisted Labeling (MG-SAM-AL+YOLO)
    "ppl-kd": ExperimentMode.WEAK_YOLO_KD,  # PPL with knowledge distillation (PPL-KD+YOLO), ultralytics 8.4.x
    "utv2": ExperimentMode.WEAK_YOLO_UNBIASED_TEACHER,  # Unbiased Teacher v2 (UTv2+YOLO), ultralytics 8.4.x
}

# YOLO training settings used for the runs reported in the paper (as stored in
# runs/<dataset>/<method>/.../metadata.yaml)
TRAIN_DEFAULTS = {
    "ub": dict(epochs=200, imgsz=640, batch=8, patience=50),
    "ppl": dict(epochs=200, imgsz=640, batch=8, patience=50),
    "ppl-kcg": dict(epochs=200, imgsz=640, batch=8, patience=50),
    "mg-sam-al": dict(epochs=200, imgsz=640, batch=16, patience=20),
    # PPL-KD and UTv2 use the same YOLO settings as PPL
    "ppl-kd": dict(epochs=200, imgsz=640, batch=8, patience=50),
    "utv2": dict(epochs=200, imgsz=640, batch=8, patience=50),
}


if __name__ == "__main__":
    import argparse
    import os

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    parser = argparse.ArgumentParser(description="Run label-efficient training experiments (MG-SAM-AL and baselines).")
    parser.add_argument(
        "--dataset",
        required=True,
        nargs="+",
        help="dataset folder name(s) in data/datasets, e.g. african-wildlife_zebra",
    )
    parser.add_argument("--method", required=True, choices=sorted(METHODS), help="method ID (see README)")
    parser.add_argument(
        "--budgets",
        type=int,
        nargs="+",
        default=[20, 40, 80, 160],
        help="total labeling budgets (train + val, split equally); ignored for 'ub'",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42, help="base seed; repeat i uses seed + i")
    parser.add_argument("--epochs", type=int, help="override YOLO epochs")
    parser.add_argument("--batch", type=int, help="override YOLO batch size")
    parser.add_argument("--patience", type=int, help="override YOLO early-stopping patience")
    parser.add_argument("--llm", default="ministral-3:latest", help="Ollama vision model (mg-sam-al only)")
    parser.add_argument("--max-iters", type=int, default=50, help="prompt refinement iterations (mg-sam-al only)")
    parser.add_argument("--max-words", type=int, default=5, help="max words of the filtering prompt (mg-sam-al only)")
    args = parser.parse_args()

    train_kwargs = dict(TRAIN_DEFAULTS[args.method])
    for k in ("epochs", "batch", "patience"):
        if getattr(args, k) is not None:
            train_kwargs[k] = getattr(args, k)
    test_kwargs = dict(imgsz=640)
    mode = METHODS[args.method]

    for dataset_name in args.dataset:
        exp = VisionTaskExperiment(
            dataset_root=Path(f"data/datasets/{dataset_name}"),
            data_yaml=f"data/datasets/{dataset_name}/data.yaml",
            model_name="yolo11n",
            output_root=Path(f"runs/{dataset_name}"),
            random_state=args.seed,
        )

        if mode == ExperimentMode.STANDARD:
            exp.run(mode=mode, train_kwargs=train_kwargs, test_kwargs=test_kwargs, repeats=args.repeats)
            continue

        extra = {}
        if mode == ExperimentMode.SAM3_PSEUDO:
            extra = dict(llm_model=args.llm, max_iters_prompt_optimizer=args.max_iters, max_desc_words=args.max_words)

        for budget in args.budgets:
            per_subset = budget // 2  # budget is split equally between train and val
            print(f"\n=== {dataset_name} | {args.method} | budget={budget} ({per_subset} train + {per_subset} val) ===")
            exp.run(
                mode=mode,
                target_objects_train=per_subset,
                target_objects_val=per_subset,
                train_kwargs=train_kwargs,
                test_kwargs=test_kwargs,
                repeats=args.repeats,
                **extra,
            )
