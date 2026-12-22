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

Sources: `results/17_final_summary.csv` and `results/18_efisiensi.csv`.

## Scope

This repository covers the experiments reported in the paper. Other experiments from the wider project, including additional baseline models, are not included. The results above therefore compare the CNNs only with the three baselines listed.

## Structure

| Path | Content |
|---|---|
| `TA_DDoS_pilot.ipynb` | Main notebook (in Indonesian), with saved outputs |
| `src/` | Helper modules from an early version; the notebook does not need them |
| `results/` | Result tables, figures, and logs, numbered by notebook section |
| `requirements.txt` | Python packages |

Notebook section numbers follow the original working notebook, so they are not consecutive. Some saved outputs were removed where cells were edited for this release. `results/06_shap_importance_all.csv` comes from an earlier 32x32 model and is only used for comparison; the final SHAP results are in `results/19_shap_tl64_importance.csv`.

## Setup

Python 3.11 and an NVIDIA GPU are recommended.

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124
```

Download the CSV files of [CIC-DDoS2019](https://www.unb.ca/cic/datasets/ddos-2019.html) and place them in `data_raw/01-12/` and `data_raw/03-11/`. The dataset and trained models are not included.

This edited version of the notebook has not been re-run from start to finish.
