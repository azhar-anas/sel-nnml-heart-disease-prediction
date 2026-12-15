# Tree-Structured Parzen Estimator-Based Optimization in Stacking Ensemble Learning with Neural Network Meta-Learner for Heart Disease Prediction

[![IEEE Xplore](https://img.shields.io/badge/IEEE%20Xplore-11425174-00629B?style=flat-square&logo=ieee&logoColor=white)](https://ieeexplore.ieee.org/document/11425174)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FICOT68409.2025.11425174-blue?style=flat-square)](https://doi.org/10.1109/ICOT68409.2025.11425174)
[![Conference](https://img.shields.io/badge/Venue-IEEE%20ICOT%202025-1F4E79?style=flat-square)](https://ieeexplore.ieee.org/document/11425174)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)

Official code, notebooks, preprocessed datasets, trained models, and evaluation artifacts for the IEEE ICOT 2025 paper:

> **Tree-Structured Parzen Estimator-Based Optimization in Stacking Ensemble Learning with Neural Network Meta-Learner for Heart Disease Prediction**  
> Azhar Anas, Naufal Altaf, Nadia Zalfa Arief, and Andi Nugroho  
> *Department of Information Systems, Mercu Buana University, Jakarta, Indonesia*  
> Published in *2025 13th International Conference on Orange Technology (ICOT)*, Bandung, Indonesia, December 1-3, 2025, pp. 1-10.  
> **Paper:** [IEEE Xplore](https://ieeexplore.ieee.org/document/11425174) | **DOI:** [10.1109/ICOT68409.2025.11425174](https://doi.org/10.1109/ICOT68409.2025.11425174)

---

## Overview

This repository contains the complete experimental pipeline for **SEL-NNML** (Stacking Ensemble Learning with a Neural Network Meta-Learner) applied to binary heart disease prediction. Instead of relying on a linear meta-learner or fixed stacking configuration, SEL-NNML pairs seven supervised base classifiers with a multi-layer perceptron (MLP) meta-learner and optimizes both levels using [Optuna](https://optuna.org/).

The experiments evaluate four hyperparameter optimization (HPO) samplers against nine untuned baseline configurations across two clinical benchmark datasets:

- **Base learners (7):** Logistic Regression, Decision Tree, Random Forest, K-Nearest Neighbors, Support Vector Machine, AdaBoost, and Gradient Boosting.
- **Baselines (9):** All seven base learners with default parameters, plus two untuned stacking baselines (`Stacking + Linear Regression`, implemented via `LogisticRegression` for binary classification, and `Stacking + Default MLP`).
- **HPO samplers (4):**
  - **TPE** (`TPESampler`): Tree-structured Parzen Estimator (primary method evaluated in the paper).
  - **GP** (`GPSampler`): Gaussian Process Bayesian optimization.
  - **CMA-ES** (`CmaEsSampler`): Covariance Matrix Adaptation Evolution Strategy.
  - **QMC** (`QMCSampler`): Quasi-Monte Carlo search.
- **Two-stage optimization (100 trials per stage, `random_state = 42`):**
  1. Stage 1 tunes each base learner independently via 5-fold cross-validation maximizing accuracy.
  2. Stage 2 jointly selects an active subset of at least two tuned base learners and optimizes the MLP meta-learner hyperparameters (1-5 hidden layers, 10-100 neurons per layer, constant or adaptive learning rate, initial learning rate in `[1e-4, 1e-2]`, and L2 regularization `alpha` in `[1e-4, 1e-2]`, with ReLU activation, Adam solver, and `max_iter = 300`).
- **Statistical validation:** 10-fold stratified cross-validation paired t-tests with Bonferroni correction (α = 0.05) and McNemar's test on the hold-out test sets comparing `SEL-NNML (TPE)` against all 12 other model configurations.

---

## Datasets

| ID | Dataset | Source | Raw Shape | Cleaning Applied | Processed Shape | Train / Test Split (80/20) |
| :--- | :--- | :--- | :---: | :--- | :---: | :---: |
| **DS1** | Kaggle Heart Failure Prediction Dataset (KHFPD) | [Kaggle](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction) | 918 x 12 | Removed 172 rows with physiologically impossible `Cholesterol = 0` (including 1 row with `RestingBP = 0`); boolean conversion and one-hot encoding | 746 x 19 (18 features + `HeartDisease`: 356 positive, 390 negative) | 596 / 150 |
| **DS2** | UCI Cleveland Heart Disease Dataset (UCHDD) | [UCI ML Repository](https://archive.ics.uci.edu/dataset/45/heart+disease) | 303 x 14 | Binarized target `num` (`0` vs. `> 0`); removed 6 rows with missing values (`ca`: 4, `thal`: 2); boolean conversion and one-hot encoding | 297 x 26 (25 features + `num`: 137 positive, 160 negative) | 237 / 60 |

Numerical features are scaled with `MinMaxScaler` fit exclusively on the training partition in the training notebooks to avoid data leakage.

---

## Experimental Results

All metrics below are computed on the 20% hold-out test sets (`n = 150` for DS1, `n = 60` for DS2) and match the saved CSV artifacts in `artifacts/ds1/models/` and `artifacts/ds2/models/`.

### DS1: Kaggle Heart Failure Prediction Dataset (KHFPD)

| Model Configuration | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Total HPO Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SEL-NNML (TPE)** | **0.9400** | **0.9487** | 0.9367 | **0.9427** | **0.9631** | 247.52 |
| SEL-NNML (CMA-ES) | 0.9267 | 0.9474 | 0.9114 | 0.9290 | 0.9613 | 168.40 |
| SEL-NNML (GP) | 0.9200 | 0.9351 | 0.9114 | 0.9231 | 0.9613 | 303.15 |
| SEL-NNML (QMC) | 0.9200 | 0.8851 | **0.9747** | 0.9277 | 0.9617 | 141.86 |
| Stacking + Linear Regression (Baseline) | 0.9000 | 0.9211 | 0.8861 | 0.9032 | 0.9535 | - |
| Stacking + Default MLP (Baseline) | 0.9000 | 0.9211 | 0.8861 | 0.9032 | 0.9528 | - |
| Support Vector Machine (Best Default Base) | 0.9067 | 0.9221 | 0.8987 | 0.9103 | 0.9490 | - |

![DS1 SEL-NNML HPO Comparison](artifacts/ds1/visualizations/part2_selnnml_hpo_performance.png)

### DS2: UCI Cleveland Heart Disease Dataset (UCHDD)

| Model Configuration | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Total HPO Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SEL-NNML (CMA-ES)** | **0.9333** | **0.9167** | 0.9167 | 0.9167 | 0.9630 | 126.95 |
| **SEL-NNML (QMC)** | **0.9333** | 0.8846 | **0.9583** | **0.9200** | 0.9433 | 111.51 |
| SEL-NNML (TPE) | 0.9167 | 0.9130 | 0.8750 | 0.8936 | 0.9549 | 137.24 |
| SEL-NNML (GP) | 0.9167 | 0.9130 | 0.8750 | 0.8936 | 0.9549 | 268.47 |
| Stacking + Linear Regression (Baseline) | 0.8833 | 0.8148 | 0.9167 | 0.8627 | **0.9641** | - |
| Stacking + Default MLP (Baseline) | 0.8833 | 0.8148 | 0.9167 | 0.8627 | 0.9606 | - |
| Support Vector Machine (Best Default Base) | 0.9000 | 0.8462 | 0.9167 | 0.8800 | 0.9560 | - |

![DS2 SEL-NNML HPO Comparison](artifacts/ds2/visualizations/part2_selnnml_hpo_performance.png)

### Statistical Significance Summary

- **10-fold CV paired t-tests (Bonferroni-corrected, α = 0.05, 12 comparisons):** `SEL-NNML (TPE)` significantly outperforms `Decision Tree (Default)` on both DS1 (`p_bonf = 0.0037`, Cohen's `d = 1.79`) and DS2 (`p_bonf = 0.0203`, Cohen's `d = 1.40`). Differences against the remaining 11 models are not statistically significant after Bonferroni correction.
- **McNemar's test on hold-out predictions (α = 0.05):** No pairwise prediction disagreement between `SEL-NNML (TPE)` and the 12 competing models reaches statistical significance on either test set.

Full per-model tables, hyperparameters, ROC curve data, permutation feature importance scores, and significance test CSVs are stored under `artifacts/ds1/models/` and `artifacts/ds2/models/`.

---

## Repository Structure

```text
sel-nnml-heart-disease-prediction/
├── artifacts/
│   ├── ds1/
│   │   ├── models/                # Saved .pkl models (baseline, tpe, gp, cmaes, qmc), metrics, and test CSVs
│   │   └── visualizations/        # Publication figures (300 DPI PNG) for DS1
│   └── ds2/
│       ├── models/                # Saved .pkl models (baseline, tpe, gp, cmaes, qmc), metrics, and test CSVs
│       └── visualizations/        # Publication figures (300 DPI PNG) for DS2
├── datasets/
│   ├── raw/                       # Raw CSV datasets and source URLs (Source.txt)
│   └── processed/                 # Cleaned and encoded CSV datasets ready for modeling
├── notebooks/
│   ├── src/
│   │   └── model_tuning_algorithm.py   # Shared Optuna base-learner and meta-learner tuning functions
│   ├── 1.1_ds1_data_preprocessing.ipynb
│   ├── 1.2_ds2_data_preprocessing.ipynb
│   ├── 2.1_ds1_sel-nnml_tunin-training.ipynb
│   ├── 2.2_ds2_sel-nnml_tunin-training.ipynb
│   ├── 3.1_ds1_visualization.ipynb
│   └── 3.2_ds2_visualization.ipynb
├── conda tutorial full library - sel_nnml - Python 3.12.txt
├── requirements.txt
└── README.md
```

---

## Notebook Execution Guide

Run the notebooks in numerical order from the `notebooks/` directory:

| Stage | DS1 (Kaggle KHFPD) | DS2 (UCI UCHDD) | Purpose |
| :---: | :--- | :--- | :--- |
| **1. Preprocessing** | [1.1_ds1_data_preprocessing.ipynb](notebooks/1.1_ds1_data_preprocessing.ipynb) | [1.2_ds2_data_preprocessing.ipynb](notebooks/1.2_ds2_data_preprocessing.ipynb) | Dataset acquisition, exploratory data analysis, cleaning, one-hot encoding, and CSV export |
| **2. Tuning & Evaluation** | [2.1_ds1_sel-nnml_tunin-training.ipynb](notebooks/2.1_ds1_sel-nnml_tunin-training.ipynb) | [2.2_ds2_sel-nnml_tunin-training.ipynb](notebooks/2.2_ds2_sel-nnml_tunin-training.ipynb) | Train/test splitting, Min-Max scaling, baseline training, two-stage Optuna HPO (TPE, GP, CMA-ES, QMC), feature importance, paired t-tests, and McNemar's test |
| **3. Visualization** | [3.1_ds1_visualization.ipynb](notebooks/3.1_ds1_visualization.ipynb) | [3.2_ds2_visualization.ipynb](notebooks/3.2_ds2_visualization.ipynb) | Cross-model metrics tables, ROC curves, HPO convergence plots, runtime analysis, confusion matrix, and permutation feature importance plots |

> **Fast inspection vs. full retraining:** In notebooks `2.1` and `2.2`, Section 0 sets `SKIP_TRAINING = True` by default so you can load the pre-trained `.pkl` models and verify evaluations immediately. Change `SKIP_TRAINING = False` to reproduce the full Optuna hyperparameter search from scratch.

---

## Environment Setup

The experiments were executed with **Python 3.12** and pinned package versions listed in [requirements.txt](requirements.txt) and [conda tutorial full library - sel_nnml - Python 3.12.txt](conda%20tutorial%20full%20library%20-%20sel_nnml%20-%20Python%203.12.txt).

### Option A: Conda (matches the original experiment environment)

```bash
conda config --add channels conda-forge
conda create -n sel_nnml python=3.12
conda activate sel_nnml

conda install notebook=7.4.5 numpy=1.26.4 pandas=2.3.2 openpyxl=3.1.5 \
  scikit-learn=1.7.2 matplotlib=3.9.4 seaborn=0.13.2 plotly=6.3.0 \
  lxml=6.0.2 optuna=4.5.0 cmaes=0.12.0 joblib=1.5.2 numba=0.61.0 \
  scipy=1.13.1 kagglehub=0.3.8 ipywidgets=8.1.8

pip install intel-openmp==2021.4.0 mkl==2021.4.0 tbb==2021.11.0 ucimlrepo==0.0.7
pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 --index-url https://download.pytorch.org/whl/cpu
```

### Option B: Pip with a Virtual Environment

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Launch Jupyter Notebook from the repository root:

```bash
jupyter notebook notebooks/
```

---

## Citation

If you use this code, notebooks, or artifacts in your research, please cite the published IEEE paper:

### BibTeX

```bibtex
@inproceedings{anas2025tpe_selnnml,
  author    = {Anas, Azhar and Altaf, Naufal and Arief, Nadia Zalfa and Nugroho, Andi},
  title     = {Tree-Structured Parzen Estimator-Based Optimization in Stacking Ensemble Learning with Neural Network Meta-Learner for Heart Disease Prediction},
  booktitle = {2025 13th International Conference on Orange Technology (ICOT)},
  year      = {2025},
  month     = dec,
  pages     = {1--10},
  address   = {Bandung, Indonesia},
  publisher = {IEEE},
  doi       = {10.1109/ICOT68409.2025.11425174},
  url       = {https://ieeexplore.ieee.org/document/11425174}
}
```

### IEEE Format

> A. Anas, N. Altaf, N. Z. Arief, and A. Nugroho, "Tree-Structured Parzen Estimator-Based Optimization in Stacking Ensemble Learning with Neural Network Meta-Learner for Heart Disease Prediction," in *Proc. 2025 13th International Conference on Orange Technology (ICOT)*, Bandung, Indonesia, Dec. 2025, pp. 1-10, doi: 10.1109/ICOT68409.2025.11425174.
