# LightPestFormer: detect-then-classify pipeline for insect pests

Code, trained-model definitions, and result files for the manuscript
*"From Identification to Monitoring: A Detect-then-Classify Pipeline for Insect Pests,
a 204-Class Benchmark, and a Negative Result for Multi-Scale Attention"*
(Mageshkumar N, Saravanan Srinivasan, ArunPriya N; under review).

> **Correction.** An earlier version of this repository reported much higher accuracy (89.73%) for the
> classifier. Those numbers are withdrawn: the earlier classifier was trained on images that were silently
> loaded as blank gray frames (Windows paths in a CSV plus a `try/except` that returned a gray image).
> Everything in this repository has been rebuilt and re-run with the repaired pipeline.

## What is in the paper

* A **YOLO11n detector** (AgroPest-12, 12 coarse groups) and an **EfficientNet-B2 classifier**
  (INSECT204, 204 taxa) joined into a detect-then-classify pipeline.
* Three classifiers trained with the same schedule:
  * **A** - EfficientNet-B2 baseline, label-smoothed cross-entropy
  * **B** - MSSA (Multi-Scale Semantic Attention) head with the hybrid loss (supervised contrastive + mixup)
  * **C** - MSSA head with plain label-smoothed cross-entropy
* Result: the plain baseline is **not** beaten by MSSA (negative result).

## Results (INSECT204 test split, 15,880 images, one run per model)

| Model | Top-1 (%) | Top-5 (%) | Macro-F1 (%) | ECE | Params (M) | GFLOPs |
|---|---|---|---|---|---|---|
| A. EfficientNet-B2 baseline | **77.88** | **92.04** | **76.30** | 0.043 | 7.99 | 1.32 |
| B. MSSA + hybrid recipe | 77.15 | 91.98 | 75.56 | 0.054 | 8.27 | 1.27 |
| C. MSSA + plain CE | 76.91 | 91.07 | 75.29 | 0.040 | 8.27 | 1.27 |

Paired McNemar tests: A vs B p = 0.002, A vs C p = 2e-5, B vs C p = 0.32.
Detector (YOLO11n, AgroPest-12 test split): mAP@0.5 = 79.5%, mAP@0.5:0.95 = 46.5%.
Pipeline (model A): Top-1 77.9% on the full image vs 73.9% for detect -> crop -> classify.
All numbers are in `results/`; the notebooks regenerate them.

## Repository layout

```
src/lightpestformer.py     MSSA classifier (models B and C); loads the released checkpoints with strict=True
src/models_baseline.py     baseline classifier (model A)
src/e2e_pipeline_eval.py   detect -> crop -> classify evaluation
notebooks/                 Kaggle notebooks, run in numeric order (see below)
results/                   metrics, paired tests, per-class results, per-image pipeline predictions, training logs
weights/                   see weights/README.md
```

## Data

* **INSECT204**: https://data.mendeley.com/datasets/g7zs2wfmf3/1
* **AgroPest-12**: https://www.kaggle.com/datasets/rupankarmajumdar/crop-pests-dataset

Preparation (done in notebook 01): exact-duplicate removal by MD5 (108,270 -> 104,632 images), in-place
centre-crop to 224 x 224, per-class random 70/15/15 split with seed 42 (73,146 / 15,606 / 15,880).
AgroPest-12 evaluation removes 3 duplicate images and 3 empty-label pairs.

## Reproducing the experiments

The experiments were run in Kaggle notebooks (GPU T4 for training, CPU for the analysis notebooks).

| Notebook | Purpose |
|---|---|
| 01 | prepare INSECT204, train model B (MSSA + hybrid recipe) |
| 02 | train model A (baseline) |
| 03 | train model C (MSSA + plain CE) |
| 04 | detector evaluation on AgroPest-12, per-class and calibration analysis |
| 05 | compare A, B, C: bootstrap CIs, McNemar tests, efficiency |
| 06, 07 | end-to-end pipeline with model B / model A |
| 08 | qualitative demo panel |

The notebooks refer to Kaggle dataset paths of the authors; adjust the input paths to your own copies.

## Loading a model

```python
import torch
from src.lightpestformer import LightPestFormer

ckpt = torch.load("best_lightpestformer.pth", map_location="cpu")
model = LightPestFormer(num_classes=204, embed_dim=512, dropout=0.4, pretrained=False)
model.load_state_dict(ckpt["state_dict"])      # class order is in ckpt["class_to_idx"]
model.eval()
```

Preprocessing at test time: resize to 255, centre-crop 224, ImageNet mean/std normalisation.

## Known limitations

One training run per model (no seed variance); exact-hash de-duplication only (near-duplicates may span splits);
INSECT204 labels mix taxonomic ranks; the pipeline was not validated on field photographs with species labels.
See the paper for details.

## Citation

Please cite the paper once it is published. [Citation to be added.]

## License

This project is released under the MIT License (see `LICENSE`)
