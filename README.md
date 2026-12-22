# Cross-Day DDoS Detection with Lightweight Transfer Learning

Code and results for *Lightweight Transfer Learning with Source Replay for Cross-Day DDoS Detection Under a Per-Class Chronological Protocol* (BTS-I2C 2026).

ImageNet-pretrained CNNs (MobileNetV3-Small, EfficientNet-B0, ResNet18) are trained on one capture day of CIC-DDoS2019 and adapted to another, then compared with Decision Tree, AdaBoost, and SVM.

## Protocol

- **Source:** day 01-12. **Target:** day 03-11.
- **Task:** binary, benign vs DDoS (LDAP, MSSQL, NetBIOS, SYN), 65 flow features.
- **Target split:** chronological within each class: 15% training, 5% validation, 80% test.
- **Selection:** configurations, thresholds, and early stopping use validation data only.
- **Evaluation:** 10 seeds (42-51), paired comparisons.

## Results

Mean over 10 seeds on the target test set. CPU time is per flow on one thread.

| Model | Macro-F1 | MCC | CPU time (ms) |
|---|---|---|---|
| ResNet18 | 0.9904 | 0.9810 | 6.51 |
| MobileNetV3-Small | 0.9900 | 0.9801 | 0.82 |
| EfficientNet-B0 | 0.9883 | 0.9768 | 3.92 |
| Decision Tree | 0.9878 | 0.9758 | 0.00007 |
| AdaBoost | 0.9824 | 0.9653 | 0.0071 |
| SVM | 0.9744 | 0.9499 | 0.00022 |

Sources: `results/08_final_summary.csv` and `results/09_efisiensi.csv`.

## Scope

This repository covers the experiments reported in the paper. Other experiments from the wider project, including additional baseline models, are not included. The results above therefore compare the CNNs only with the three baselines listed.

## Structure

| Path | Content |
|---|---|
| `TA_DDoS_pilot.ipynb` | Main notebook (in Indonesian), with saved outputs |
| `src/` | Helper modules from an early version; the notebook does not need them |
| `results/` | Published result tables, figures, and logs, numbered by notebook section |
| `outputs/` | Created when you run the notebook; new results go here |
| `requirements.txt` | Python packages |

Sections were renumbered 0-11 for this release. Titles inside some saved figures and some variable names still use the original numbers:

| Now | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|
| Original | 4 | 5 | 9 | 12 | 16 | 17 | 18 | 19 | 20 |

Some saved outputs were removed where cells were edited for this release. `results/shap_awal_32x32.csv` comes from an earlier 32x32 model and is only used for comparison; the final SHAP results are in `results/10_shap_tl64_importance.csv`.

## Setup

Python 3.11 and an NVIDIA GPU are recommended.

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124
```

Download the CSV files of [CIC-DDoS2019](https://www.unb.ca/cic/datasets/ddos-2019.html) and place them in `data_raw/01-12/` and `data_raw/03-11/`. The dataset and trained models are not included.

Then open `TA_DDoS_pilot.ipynb` from the repository folder and run all cells in order. A full run includes repeated training over 10 seeds and takes many hours, even with a GPU. Finished runs from section 5 onward are saved in `outputs/` and `models/`, so an interrupted run can continue. Delete both folders to start again from zero.

GPU training is not fully deterministic, so new results may differ slightly from those in `results/`.

This edited version was tested from start to finish on a small synthetic dataset with 2 seeds and reduced training settings, to check that every cell runs. It has not been re-run on the full CIC-DDoS2019 dataset.
