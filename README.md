# Generalisation Under Distribution Shift in Echocardiography LVEF Regression

**CV703 Final Project — MBZUAI**  
Mashrafi Monon · Mohammad Anas · Nabeel Jamshed

---

## Overview

We benchmark four LVEF regression models—two task-specific and two foundation models—across three datasets representing mild and severe distribution shift, and systematically evaluate six adaptation strategies.

**Key findings:**
- Foundation models do not outperform task-specific models zero-shot; the gap lies in their original task heads, not their representations.
- Appearance shift (EchoNet-Pediatric) is fixable with domain randomisation; label-distribution shift (CAMUS) is not correctable zero-shot.
- Replacing FM task heads with a fresh linear probe trained on source data achieves the best zero-shot CAMUS result (9.87 MAE).
- Five labelled target examples are sufficient for reliable bias calibration on CAMUS (−2.6 MAE).

---

## Repository Structure

```
.
├── EchoCoTr/                   # EchoCoTr training, DR retraining, TTA eval
│   ├── main.py                 # baseline training
│   ├── train_dr_echocotr.py    # domain-randomisation retraining
│   ├── eval_dr_echocotr.py     # evaluate DR model
│   ├── eval_tta_echocotr.py    # feature-space TTA evaluation
│   ├── eval_camus_only.py      # CAMUS zero-shot eval
│   ├── datasets/               # EchoNet-Dynamic dataset loader
│   ├── models/                 # UniFormer-Small backbone
│   └── output_echocotr*/       # training logs and prediction CSVs
│
├── EchoNet-Dynamic-Model/      # EchoNet R(2+1)D inference + segmentation-based EF
│   ├── infer_camus_ef.py       # zero-shot inference on CAMUS
│   ├── infer_pediatric_ef.py   # zero-shot inference on Pediatric
│   ├── seg_ef_ood.py           # segmentation-based EF on OOD targets
│   ├── echonet/                # upstream model package
│   └── seg_ef_results/         # segmentation EF prediction CSVs
│
├── PanEcho/                    # PanEcho probing, DR-probe, few-shot calibration
│   ├── evaluate_ef.py          # zero-shot evaluation
│   ├── infer_camus_ef.py       # CAMUS inference
│   ├── train_linear_probe.py   # frozen backbone + single Linear(768→1) head
│   ├── train_dr_probe.py       # DR-augmented linear probe training
│   ├── fewshot_camus.py        # few-shot bias calibration experiment
│   └── output_*/               # training logs and prediction CSVs
│
├── EchoPrime/                  # EchoPrime kNN inference + linear probe
│   ├── infer_ef.py             # kNN-retrieval inference on all datasets
│   ├── train_linear_probe.py   # frozen MViT backbone + Linear(512→1) head
│   ├── train_dr_probe.py       # DR-augmented probe (incomplete, compute-limited)
│   └── output_*/               # prediction CSVs and probe checkpoints
│
├── analysis/                   # Cross-model analysis scripts
│   ├── posthoc_tta_analysis.py # prediction-space calibration (all models)
│   ├── make_figures.py         # reproduce paper figures
│   ├── posthoc_tta_results.csv # raw TTA results
│   └── fewshot_results.csv     # few-shot calibration results (all models × k values)
│
├── results/                    # Organised prediction CSVs by experiment type
│   ├── baselines/              # zero-shot predictions for all models × datasets
│   ├── domain_randomisation/   # EchoCoTr+DR and PanEcho DR-probe predictions
│   ├── probing/                # PanEcho+Probe and EchoPrime+Probe predictions
│   ├── tta/                    # feature-space and prediction-space TTA results
│   └── fewshot/                # few-shot bias calibration results
│
└── figures/                    # Generated paper figures (PDF + PNG)
    ├── pred_scatter.pdf        # predicted vs GT scatter (CAMUS and Pediatric)
    └── fewshot_camus.pdf       # MAE vs k for few-shot calibration
```

---

## Datasets

Datasets are **not included** in this repo. Download and place them as follows:

| Dataset | Source | Expected path |
|---|---|---|
| EchoNet-Dynamic | [echonet.github.io/dynamic](https://echonet.github.io/dynamic/) | `/data/echonet_dynamic/` |
| EchoNet-Pediatric | [echonet.github.io/pediatric](https://echonet.github.io/pediatric/) | `/data/echonet_pediatric/` |
| CAMUS | [humanheart-project.fr/camus](https://www.creatis.insa-lyon.fr/Challenge/camus/) | `/data/camus/` |

Data paths are configured at the top of each evaluation script.

---

## Model Weights

Model weights are **not included** due to file size. Obtain pretrained checkpoints from:

| Model | Source |
|---|---|
| EchoNet R(2+1)D | Released with [EchoNet-Dynamic](https://github.com/echonet/dynamic) |
| EchoCoTr | Released with [EchoCoTr](https://github.com/leonardtd/EchoCoTr) · place at `EchoCoTr/output_echocotr/best.pt` |
| PanEcho | `torch.hub.load('cardiomatics/panecho', 'panecho')` |
| EchoPrime | Released at [EchoPrime GitHub](https://github.com/CarDS-Yale/EchoPrime) · place weights in `EchoPrime/model_data/weights/` |

---

## Reproducing Experiments

All scripts default to the data paths above. Adjust `DATA_ROOT` at the top of each file if needed.

### Baseline zero-shot evaluation

```bash
# EchoNet R(2+1)D
python EchoNet-Dynamic-Model/infer_pediatric_ef.py
python EchoNet-Dynamic-Model/infer_camus_ef.py

# EchoCoTr
python EchoCoTr/eval_camus_only.py

# PanEcho
python PanEcho/evaluate_ef.py
python PanEcho/infer_camus_ef.py

# EchoPrime
python EchoPrime/infer_ef.py --dataset dynamic
python EchoPrime/infer_ef.py --dataset pediatric
python EchoPrime/infer_ef.py --dataset camus
```

### Domain randomisation (EchoCoTr)

```bash
python EchoCoTr/train_dr_echocotr.py      # retrain with DR augmentation
python EchoCoTr/eval_dr_echocotr.py       # evaluate on all three datasets
```

### Feature-space TTA

```bash
python EchoCoTr/eval_tta_echocotr.py      # mean-shift, whitening, BN-adapt
```

### Prediction-space calibration (all models)

```bash
python analysis/posthoc_tta_analysis.py   # reads saved prediction CSVs
```

### Segmentation-based EF

```bash
python EchoNet-Dynamic-Model/seg_ef_ood.py
```

### Linear probe on FM backbones

```bash
# PanEcho
python PanEcho/train_linear_probe.py      # plain probe
python PanEcho/train_dr_probe.py          # DR-augmented probe

# EchoPrime
python EchoPrime/train_linear_probe.py
```

### Few-shot bias calibration

```bash
python PanEcho/fewshot_camus.py           # k=1,5,10,20,50 over 500 random seeds
```

### Figures

```bash
python analysis/make_figures.py           # requires matplotlib, pandas
```

---

## Results Summary

### Baseline zero-shot (MAE / R²)

| Model | EchoNet-Dynamic | EchoNet-Pediatric | CAMUS 4CH |
|---|---|---|---|
| EchoNet R(2+1)D | **4.10** / **0.810** | 6.00 / 0.573 | **10.12** / −0.251 |
| EchoCoTr | 4.08 / 0.807 | 6.27 / 0.488 | 12.51 / −0.687 |
| PanEcho (multi-task head) | 5.64 / 0.573 | 6.57 / 0.439 | 11.08 / −0.189 |
| EchoPrime (kNN retrieval) | 7.79 / 0.210 | **6.00** / 0.447 | 16.58 / −1.515 |

### After adaptation (CAMUS MAE)

| Method | CAMUS MAE |
|---|---|
| EchoNet R(2+1)D (baseline) | 10.12 |
| PanEcho + DR-Probe | **9.87** (best zero-shot) |
| EchoPrime + Linear Probe | 9.02 |
| EchoPrime + Probe + bias calib (k=50) | **8.81** (best overall) |

### Few-shot bias calibration on CAMUS

| Model | k=0 | k=5 | k=10 | k=50 |
|---|---|---|---|---|
| EchoCoTr+DR | 13.18 | 10.62 ± 1.0 | 10.32 ± 0.6 | 9.96 ± 0.1 |
| EchoPrime+Probe | 9.02 | 9.71 ± 1.4 | 9.31 ± 0.9 | **8.81 ± 0.3** |
| PanEcho+DR-Probe | 9.87 | 10.70 ± 1.2 | 10.37 ± 0.8 | 10.00 ± 0.2 |

*Note: k=50 uses 50 examples from the CAMUS training split (n=450), which is ~11% of that split. Practically useful few-shot results are at k=5–10.*

---

## Dependencies

Each model subdirectory contains its own `requirements.txt`. Core dependencies:

```
torch>=2.0
torchvision
numpy
pandas
scikit-learn
nibabel          # for CAMUS NIfTI loading
opencv-python
matplotlib
```

---

## Acknowledgements

We thank the authors of EchoNet-Dynamic, EchoNet-Pediatric, EchoCoTr, PanEcho, EchoPrime, and CAMUS for releasing their datasets and model weights publicly.
