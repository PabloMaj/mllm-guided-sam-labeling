# MLLM-Guided SAM-Assisted Labeling (MG-SAM-AL)

Code for the paper **"MLLM-Guided SAM-Assisted Labeling for Data-Efficient Object Detection"**
(P. Majewski, K. Marciniak, M. Woźniak).

MG-SAM-AL trains an object detector (or instance-segmentation model) from a very small
number of manually labeled objects (20–160) by turning SAM3 into an automatic labeler:

```
 labeled train images ──► MLLM (Ministral-3 8B) ──► object description ──┐
 (objects marked in red)        ▲                                          │ text prompt
                                │ AP50 feedback                            ▼
                                └──────────── SAM3 on labeled val images ◄─┘
                                                     │ best description
                                                     ▼
            unlabeled pool ──► SAM3 pseudo-labels ──► YOLO11n trained on labeled + pseudo-labeled data
```

1. **Filtering-prompt refinement.** A multimodal LLM sees the labeled training images
   and proposes a short description of the object. SAM3 segments the labeled validation images
   with this description as the text prompt. The validation AP50 is fed back to the MLLM, which
   proposes a better description. The best of all tried descriptions is kept.
2. **Pseudo-labeling.** SAM3 with the best description labels all unlabeled training images.
3. **Training.** YOLO11n is trained on the labeled and pseudo-labeled images together and evaluated
   on the untouched test split.

---

## Quick start

**Prerequisites:** Python 3.12, an NVIDIA GPU with CUDA 12.x drivers, [uv](https://docs.astral.sh/uv/),
[Ollama](https://ollama.com). The paper's experiments ran on an RTX 4060 Ti.

```bash
# 0. install uv (once), then open a new terminal
#    Windows:      powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
#    Linux/macOS:  curl -LsSf https://astral.sh/uv/install.sh | sh
#    or:           pip install uv

# 1. environment (PyTorch 2.5.1 + CUDA 12.1 and all pinned dependencies from uv.lock)
git clone https://github.com/PabloMaj/mllm-guided-sam-labeling.git
cd mllm-guided-sam-labeling
uv sync

# 2. model weights
#    SAM3 is gated: request access at https://huggingface.co/facebook/sam3 and put sam3.pt in resources/
#    YOLO11 weights are downloaded to resources/ automatically on first use
uv run python -c "import pathlib; print(pathlib.Path('resources/sam3.pt').is_file())"   # should print True

# 3. vision LLM used for prompt refinement
ollama pull ministral-3

# 4. smoke tests (synthetic data, ~1 min; GPU/Ollama tests are skipped if unavailable)
uv run pytest
```

Run MG-SAM-AL on one dataset (here: zebra, see [Data](#data)) with a budget of 160 labeled objects:

```bash
uv run python -m src.experiment --dataset african-wildlife_zebra --method mg-sam-al --budgets 160 --repeats 1
```

Results are written to `runs/african-wildlife_zebra/sam/obj_80/repeat_0_seed_42/`:

| File / folder | Content |
|---|---|
| `prompt_optimizer/history.json` | every description tried and its validation score |
| `best_prompt.txt` | the selected filtering prompt |
| `labeled/`, `val/`, `unlabeled/` | the sampled labeled subsets (unlabeled objects masked) and the unlabeled pool |
| `pseudo/labels/`, `mixed/` | SAM3 pseudo-labels and the final training set |
| `yolo_train/`, `eval_test/test_metrics.json` | trained YOLO11n and its test metrics |
| `metadata.yaml` | all settings of the run |

`obj_<n>` is the number of labeled objects **per subset** (train and val); the total budget is 2n.

---

## Data

All datasets are public. Download them into `data/datasets/` and convert them to the single-class
YOLO format used in the paper.

| Paper name | Folder in `data/datasets/` | Task | Source |
|---|---|---|---|
| buffalo, elephant, rhino, zebra | `african-wildlife_<class>` | OD | [African Wildlife](https://docs.ultralytics.com/datasets/detect/african-wildlife/) |
| chair, lamp, plant, table | `homeobjects_<class>` | OD | [HomeObjects-3K](https://docs.ultralytics.com/datasets/detect/homeobjects-3k/) |
| vest | `construction-ppe_vest` | OD | [Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/) |
| wheat1–4 | `wheat_arvalis_1`, `wheat_arvalis_3`, `wheat_ethz_1`, `wheat_rres_1` | OD | [Global Wheat Head Detection](https://www.global-wheat.com/) |
| bee | `bee_subset_1` | OD | [Bee detection dataset](https://data.mendeley.com/datasets/8gb9r2yhfc) (Sledevič & Matuzevičius, 2024) |
| crack | `crack-seg` | IS | [Crack-seg](https://docs.ultralytics.com/datasets/segment/crack-seg/) |

OD = object detection, IS = instance segmentation (detected automatically from the label format).

```bash
# expects data/datasets/{african-wildlife,homeobjects,construction-ppe,global-wheat-codalab-official}
uv run python -m src.data.dataset_adapters       # multi-class -> single-class; GWHD subsets split 60/20/20 (seed 42)
uv run python -m src.data.yolo_dataset_explorer  # dataset statistics (Table 2) + train/val/test leakage check
```

Every dataset folder must follow the Ultralytics layout and contain a `data.yaml`
(for `crack-seg` and `bee_subset_1`, rename the dataset YAML to `data.yaml` and set its `path`):

```
data/datasets/<name>/
  data.yaml
  images/{train,val,test}/
  labels/{train,val,test}/
```

---

## Methods

| Paper ID | Command | Output in `runs/<dataset>/` |
|---|---|---|
| **MG-SAM-AL+YOLO** (proposed) | `uv run python -m src.experiment --dataset <ds> --method mg-sam-al` | `sam/` |
| PPL+YOLO | `uv run python -m src.experiment --dataset <ds> --method ppl` | `weak_yolo_v2/` |
| LB+YOLO | stage 1 of PPL, evaluated with `uv run python -m src.evaluation.evaluate_weak_model_v2` | `only_labeled_v2/` |
| PPL-KCG+YOLO | `uv run python -m src.experiment --dataset <ds> --method ppl-kcg` | `weak_yolo_al/` |
| UB+YOLO | `uv run python -m src.experiment --dataset <ds> --method ub` | `standard_yolo_v2/` |
| MG-SAM, MG-GD (zero-shot) | `uv run python -m src.evaluation.foundation_model_evaluation --datasets <ds>` (needs MG-SAM-AL runs) | `vanilla_sam/`, `vanilla_grounding_dino/` |
| Ablation (RQ3) | `uv run python -m src.evaluation.ablation_prompt_refinement` (needs MG-SAM-AL and MG-SAM runs) | `ablation_class_name/`, `ablation_first_prompt/` |
| PPL-KD+YOLO ¹ | `run_ssl python -m src.experiment --dataset <ds> --method ppl-kd` | `weak_yolo_kd/` |
| UTv2+YOLO ¹ (detection only) | `run_ssl python -m src.experiment --dataset <ds> --method utv2` | `weak_yolo_ub/` |

`--budgets` defaults to `20 40 80 160` and `--repeats` to 3 (seeds 42, 43, 44). For the budget-based
methods the seed selects the labeled subset (images and objects); YOLO training itself runs with the
Ultralytics defaults (`seed=0`, `deterministic=True`), as in the paper's runs. For UB, which has no
subset to sample, the seed is passed to YOLO training. YOLO settings
default to the ones used in the paper and can be overridden with `--epochs`, `--batch`, `--patience`.
See `uv run python -m src.experiment --help`.

¹ **Two environments.** PPL-KD (Ultralytics knowledge distillation, `distill_model`) and UTv2
(`src/models/utv2.py`) need Ultralytics 8.4.x, while all other results were produced with 8.3.246.
Both are locked in `uv.lock`: plain `uv run` / `uv sync` uses the paper environment in `.venv`
(group `paper`), and `run_ssl …` (`./run_ssl.sh …` on Linux) runs a command with the group `ssl` in a
separate `.venv-ssl`, created on first use, so both environments can be used at the same time. PPL-KD and UTv2 reuse the stage-1 model of the PPL run
with the same budget and seed (`weak_yolo_v2/…/stage1`) and train it only if that run does not
exist.

### Evaluation

- **Reported results (all `…+YOLO` methods)** – AP50 of the trained YOLO11n on the test split,
  computed by Ultralytics (`model.val(split="test")`, key `metrics/mAP50(B)` in
  `eval_test/test_metrics.json`). For the crack dataset the box AP50 is reported as well; the mask
  AP50 is stored next to it as `metrics/mAP50(M)`.
- **MG-SAM / MG-GD** – COCO AP at IoU 0.5 (pycocotools, boxes) of SAM3 / Grounding DINO applied
  zero-shot to the test split with the refined prompt (`eval_test/metrics.json`, key `AP50Box`).
- **Prompt refinement: validation matching score S** (`src/labeling/match_score.py`) – used only to
  rank prompts on the labeled validation subset. SAM3 predictions at the pseudo-labeling confidence
  threshold (0.25) are matched one-to-one to the ground truth with the Hungarian algorithm; a pair with
  IoU ≥ 0.5 is a TP. Per image, s = precision × recall (the squared Fowlkes–Mallows index), and S is
  the mean over the validation images. Box IoU is used for detection, mask IoU for instance
  segmentation. In `history.json` and `best_prompt.txt` the score is stored under the historical names
  `iou` / `AP50`.

### Tables, figures and statistics

The scripts read the per-run test metrics from `runs/` (all 15 datasets, 4 budgets, 3 repeats) and the
PPL-KD / UTv2 results from `results_summary_per_run-PPL-KD_UT.csv` (mean ± std over the 3 repeats per
dataset and total budget, as reported in the paper). Run them from the repository root:

```bash
uv run python -m src.analysis.summarize_results                # AP50 tables (Tables 3, 6, 11)
uv run python -m src.analysis.plot_ap50_vs_labeled_objects     # AP50 vs. labeling budget (Figure 6)
uv run python -m src.analysis.wilcoxon_heatmap_ap50_by_budget  # pairwise Wilcoxon tests (Figure 7)
uv run python -m src.analysis.cd_diagram_ap50_by_budget        # average ranks (Table 4)
uv run python -m src.analysis.bootstrap_effect_size_by_budget  # effect sizes with bootstrap CIs (Table 5)
uv run python -m src.analysis.plot_prompt_refinement_iterations  # validation AP50 vs. iteration (Figure 8)
uv run python -m src.evaluation.experiment_prompt_timing       # runtime of the prompt refinement
```

Diversity analysis (Tables 9 and 10): DINOv2 ViT-S/14 embeddings of the labeled images and of the
pseudo-labels, compared with the ground truth. The first step needs a GPU (or a lot of patience on CPU)
and writes `outputs/diversity_dino_raw.csv`; the second step only summarizes it:

```bash
uv run python -m src.analysis.diversity_dino_embeddings --runs-root runs --data-root data/datasets
uv run python -m src.analysis.summarize_diversity              # Tables 9 and 10 (LaTeX rows in outputs/)
```

---

## Development

```bash
uv run pytest -m "not slow and not gpu and not ollama"  # unit tests only (CPU, seconds)
uv run pytest                                           # + end-to-end runs of every method
run_ssl pytest -m ssl                                   # PPL-KD and UTv2 (Ultralytics 8.4.x)
uv run ruff check .                                     # lint
uv run ruff format --check .                            # formatting
```

The end-to-end tests train YOLO11n for one epoch on a synthetic dataset for each method
(UB, PPL, PPL-KCG, MG-SAM-AL with real SAM3, PPL-KD, UTv2) and check the outputs, including that the
instance-segmentation pseudo-labels are valid YOLO-seg polygons. Tests marked `gpu` need CUDA and
`resources/sam3.pt`; tests marked `ollama` need a running Ollama server; tests marked `ssl` run
only in the Ultralytics 8.4.x environment.

## Repository structure

```
src/
  experiment.py              # entry point: all label-efficient training methods (UB, PPL, PPL-KCG, MG-SAM-AL, PPL-KD, UTv2)
  experiment_logger.py
  labeling/                  # automatic labeling
    prompt_optimizer.py      #   iterative filtering-prompt refinement (MLLM + SAM3)
    prompt_generator.py      #   MLLM instructions
    match_score.py           #   validation matching score S used to rank prompts
    sam_auto_labeler.py      #   SAM3 pseudo-labels (MG-SAM-AL)
    yolo_weak_auto_labeler.py  # weak-YOLO pseudo-labels (PPL baselines)
  models/                    # model wrappers
    sam_model.py, grounding_dino_model.py, llm_model.py (Ollama), yolo_train_eval.py
    utv2.py                  #   Unbiased Teacher v2 for YOLO11 (UTv2)
  data/                      # datasets and labeling budget
    dataset_adapters.py, yolo_dataset_explorer.py      # conversion of the public datasets, statistics
    label_budget.py, dataset_preparation*.py           # sampling a budget of labeled objects + masking the rest
    core_set_sampler.py      #   k-Center Greedy selection (PPL-KCG)
    loaders.py, mask_processing.py, task_detection.py, dataset_layout.py, yolo_bbox_visualizer.py
  evaluation/
    foundation_model_evaluation.py  # zero-shot MG-SAM / MG-GD
    evaluate_weak_model_v2.py       # LB (stage-1 model of PPL)
    ablation_prompt_refinement.py   # ablation: class name vs. first vs. refined prompt
    experiment_prompt_timing.py     # runtime of the prompt refinement
  analysis/                  # tables, figures and statistical tests of the paper
tests/                       # smoke tests on synthetic data
```

## License

Code: [Apache 2.0](LICENSE). The datasets and model weights (SAM3, YOLO11, Ministral-3,
Grounding DINO) are subject to their own licenses.
