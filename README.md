# Tree-Structured Parzen Estimator-Based Optimization in Stacking Ensemble Learning with Neural Network Meta-Learner for Heart Disease Prediction

[![IEEE Xplore](https://img.shields.io/badge/IEEE%20Xplore-11425174-00629B?style=flat-square&logo=ieee&logoColor=white)](https://ieeexplore.ieee.org/document/11425174)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FICOT68409.2025.11425174-blue?style=flat-square)](https://doi.org/10.1109/ICOT68409.2025.11425174)
[![Conference](https://img.shields.io/badge/Venue-IEEE%20ICOT%202025-1F4E79?style=flat-square)](https://ieeexplore.ieee.org/document/11425174)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)

Official implementation, notebooks, preprocessed datasets, trained models, and evaluation artifacts for the IEEE ICOT 2025 paper (cited as Reference [44] under Data Availability):

> **Tree-Structured Parzen Estimator-Based Optimization in Stacking Ensemble Learning with Neural Network Meta-Learner for Heart Disease Prediction**  
> Azhar Anas, Naufal Altaf, Nadia Zalfa Arief, and Andi Nugroho  
> *Department of Information Systems, Faculty of Computer Science, Mercu Buana University, Jakarta, Indonesia*  
> Published in *2025 13th International Conference on Orange Technology (ICOT)*, Bandung, Indonesia, December 1-3, 2025, pp. 1-10 (ISBN: 979-8-3315-8183-1).  
> **Paper:** [IEEE Xplore](https://ieeexplore.ieee.org/document/11425174) | **DOI:** [10.1109/ICOT68409.2025.11425174](https://doi.org/10.1109/ICOT68409.2025.11425174)

**Keywords:** Heart Disease Prediction, Stacking Ensemble Learning, Neural Network Meta-Learner, Tree-Structured Parzen Estimator, Hyperparameter Optimization

---

## Abstract and Research Questions

Cardiovascular diseases (CVDs) account for approximately 17.9 million deaths annually worldwide, making early risk detection essential for clinical prevention. While Stacking Ensemble Learning (SEL) performs well on tabular medical datasets, replacing a linear meta-learner with a neural network meta-learner expands the conditional hyperparameter space substantially.

This study introduces **SEL-NNML** (Stacking Ensemble Learning with a Neural Network Meta-Learner) optimized via a two-stage **Tree-structured Parzen Estimator (TPE)** strategy implemented in [Optuna](https://optuna.org/). Validated on the Kaggle Heart Failure Prediction Dataset (KHFPD) and the UCI Cleveland Heart Disease Dataset (UCHDD), the TPE-optimized SEL-NNML model reaches **94.00% accuracy** (AUC 0.963) on KHFPD and **91.67% accuracy** (AUC 0.955) on UCHDD, outperforming traditional stacking baselines and prior published classifiers including XGBoost, CatBoost, and BayesNet.

The study investigates three research questions:

1. **RQ1:** Can TPE efficiently manage the conditional hyperparameter optimization required by SEL-NNML?
2. **RQ2:** Does the optimized SEL-NNML model outperform traditional stacking approaches in accuracy and predictive stability?
3. **RQ3:** How does TPE compare against Gaussian Process (GP), Covariance Matrix Adaptation Evolution Strategy (CMA-ES), and Quasi-Monte Carlo (QMC) optimization on the SEL-NNML architecture?

---

## Proposed Architecture

SEL-NNML combines seven heterogeneous base learners with complementary inductive biases: Logistic Regression (LR), K-Nearest Neighbors (KNN), Support Vector Machine (SVM), Decision Tree (DT), Random Forest (RF), AdaBoost (AB), and Gradient Boosting (GB). A Multi-Layer Perceptron (MLP) serves as the Level-1 meta-learner to model non-linear interactions among base-learner predictions.

Optimization runs in two sequential Optuna stages (100 trials per stage, `random_state = 42`):

```mermaid
flowchart TD
    A["Training Dataset (80% Split + Min-Max Scaling)"] --> B

    subgraph S1["Stage 1: Base-Learner Optimization (5-Fold CV, 100 Trials per Model)"]
        B["TPE / HPO Tuning for 7 Base Learners: LR, KNN, SVM, DT, RF, AB, GB"]
        B --> C["Tuned Candidate Base Learners"]
    end

    C --> D["Out-of-Fold Meta-Features"]
    D --> E

    subgraph S2["Stage 2: SEL Architecture and Meta-Learner Optimization (100 Trials)"]
        E["Joint Optimization: Automatic Base-Learner Subset Selection + MLP Hyperparameters"]
        E --> F["Final SEL-NNML Model (Selected Base Subset + Tuned MLP Meta-Learner)"]
    end
```

- **Stage 1 (Base-Learner Optimization):** Tunes each of the seven base classifiers independently using 5-fold cross-validation maximizing mean accuracy.
- **Stage 2 (Joint SEL Architecture and Meta-Learner Optimization):** Simultaneously selects an active subset of at least two tuned base learners (`use_<model>`) and optimizes the MLP architecture and training hyperparameters (ReLU activation, Adam solver, `max_iter = 300`).

<details>
<summary><strong>Hyperparameter Search Space (Paper Table II)</strong></summary>

| Model | Hyperparameter | Type / Range | Sampling Distribution |
| :--- | :--- | :--- | :--- |
| **LR** | `solver` | `{lbfgs, newton-cg, newton-cholesky, sag}` | Categorical |
| | `C` | `[0.0001, 10]` | Log-uniform |
| **DT** | `criterion` | `{gini, entropy, log_loss}` | Categorical |
| | `max_features` | `{sqrt, log2, None}` | Categorical |
| | `max_depth` | `[3, 10]` | Integer |
| | `min_samples_split` | `[2, 10]` | Integer |
| | `min_samples_leaf` | `[1, 10]` | Integer |
| **RF** | `criterion` | `{gini, entropy, log_loss}` | Categorical |
| | `max_features` | `{sqrt, log2, None}` | Categorical |
| | `n_estimators` | `[10, 100]` | Integer |
| | `max_depth` | `[3, 10]` | Integer |
| | `min_samples_split` | `[2, 10]` | Integer |
| | `min_samples_leaf` | `[1, 10]` | Integer |
| **KNN** | `algorithm` | `{ball_tree, kd_tree, brute}` | Categorical |
| | `n_neighbors` | `[3, 50]` | Integer |
| | `p` | `{1, 2}` | Categorical |
| **SVM** | `kernel` | `{rbf, sigmoid, poly}` | Categorical |
| | `C` | `[0.0001, 0.01]` | Log-uniform |
| | `degree` (if `poly`) | `[2, 5]` | Integer |
| **AB** | `n_estimators` | `[10, 100]` | Integer |
| | `learning_rate` | `[0.001, 1.0]` | Log-uniform |
| **GB** | `max_features` | `{sqrt, log2, None}` | Categorical |
| | `n_estimators` | `[10, 100]` | Integer |
| | `learning_rate` | `[0.001, 0.1]` | Log-uniform |
| | `max_depth` | `[3, 10]` | Integer |
| | `min_samples_split` | `[2, 10]` | Integer |
| | `min_samples_leaf` | `[1, 10]` | Integer |
| | `subsample` | `[0.5, 1.0]` | Uniform |
| **MLP (Meta-Learner)** | Base-learner subset (`use_<model>`) | `{True, False}` per model (min. 2) | Categorical |
| | `n_layers` | `[1, 5]` | Integer |
| | `n_neurons_i` | `[10, 100]` per layer | Integer |
| | `learning_rate` | `{constant, adaptive}` | Categorical |
| | `learning_rate_init` | `[0.0001, 0.01]` | Log-uniform |
| | `alpha` (L2 regularization) | `[0.0001, 0.01]` | Log-uniform |

</details>

---

## Datasets

| ID | Dataset | Source | Raw Shape | Cleaning Applied | Processed Shape | Train / Test Split (80/20) |
| :--- | :--- | :--- | :---: | :--- | :---: | :---: |
| **DS1** | Kaggle Heart Failure Prediction Dataset (KHFPD) | [Kaggle](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction) | 918 x 12 | Removed 172 rows with physiologically impossible `Cholesterol = 0` (including 1 row with `RestingBP = 0`); boolean conversion and one-hot encoding | 746 x 19 (18 features + `HeartDisease`: 356 positive, 390 negative) | 596 / 150 |
| **DS2** | UCI Cleveland Heart Disease Dataset (UCHDD) | [UCI ML Repository](https://archive.ics.uci.edu/dataset/45/heart+disease) | 303 x 14 | Binarized target `num` (`0` vs. `> 0`); removed 6 rows with missing values (`ca`: 4, `thal`: 2); boolean conversion and one-hot encoding | 297 x 26 (25 features + `num`: 137 positive, 160 negative) | 237 / 60 |

`MinMaxScaler` is fit exclusively on the training partition in notebooks `2.1` and `2.2` before transforming the test set to prevent data leakage.

---

## Experimental Results

### Proposed SEL-NNML (TPE) Summary (Paper Table VIII and Figs. 5-6)

| Dataset | Test Set Size | Accuracy | Precision | Recall (Sensitivity) | Specificity | F1-Score | ROC-AUC | Confusion Matrix (TN / FP / FN / TP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **KHFPD (DS1)** | 150 | **0.9400** | **0.9487** | **0.9367** | **0.9437** | **0.9427** | **0.9631** | 67 / 4 / 5 / 74 |
| **UCHDD (DS2)** | 60 | **0.9167** | **0.9130** | **0.8750** | **0.9444** | **0.8936** | **0.9549** | 34 / 2 / 3 / 21 |

### Model and HPO Sampler Benchmarks (Committed Repository Artifacts)

The tables below report the exact hold-out test metrics and training times saved in `artifacts/ds1/models/` and `artifacts/ds2/models/`. All `SEL-NNML (TPE)` and 9 baseline metrics match Tables III, IV, and VIII of the published paper identically; minor differences in competing samplers (such as `SEL-NNML (GP)` on UCHDD, reported as 0.9333 accuracy in Paper Table IV) and wall-clock runtimes reflect re-execution on the committed run environment.

#### DS1: Kaggle Heart Failure Prediction Dataset (KHFPD, `n_test = 150`)

| Model Configuration | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Total HPO Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SEL-NNML (TPE)** | **0.9400** | **0.9487** | 0.9367 | **0.9427** | **0.9631** | 247.52 |
| SEL-NNML (CMA-ES) | 0.9267 | 0.9474 | 0.9114 | 0.9290 | 0.9613 | 168.40 |
| SEL-NNML (GP) | 0.9200 | 0.9351 | 0.9114 | 0.9231 | 0.9613 | 303.15 |
| SEL-NNML (QMC) | 0.9200 | 0.8851 | **0.9747** | 0.9277 | 0.9617 | 141.86 |
| Stacking + Linear Regression (SEL-LR Baseline) | 0.9000 | 0.9211 | 0.8861 | 0.9032 | 0.9535 | - |
| Stacking + Default MLP (Baseline) | 0.9000 | 0.9211 | 0.8861 | 0.9032 | 0.9528 | - |
| Support Vector Machine (Best Default Base) | 0.9067 | 0.9221 | 0.8987 | 0.9103 | 0.9490 | - |

![DS1 SEL-NNML HPO Comparison](artifacts/ds1/visualizations/part2_selnnml_hpo_performance.png)

#### DS2: UCI Cleveland Heart Disease Dataset (UCHDD, `n_test = 60`)

| Model Configuration | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Total HPO Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SEL-NNML (CMA-ES)** | **0.9333** | **0.9167** | 0.9167 | 0.9167 | 0.9630 | 126.95 |
| **SEL-NNML (QMC)** | **0.9333** | 0.8846 | **0.9583** | **0.9200** | 0.9433 | 111.51 |
| SEL-NNML (TPE) | 0.9167 | 0.9130 | 0.8750 | 0.8936 | 0.9549 | 137.24 |
| SEL-NNML (GP) | 0.9167 | 0.9130 | 0.8750 | 0.8936 | 0.9549 | 268.47 |
| Stacking + Linear Regression (SEL-LR Baseline) | 0.8833 | 0.8148 | 0.9167 | 0.8627 | **0.9641** | - |
| Stacking + Default MLP (Baseline) | 0.8833 | 0.8148 | 0.9167 | 0.8627 | 0.9606 | - |
| Support Vector Machine (Best Default Base) | 0.9000 | 0.8462 | 0.9167 | 0.8800 | 0.9560 | - |

![DS2 SEL-NNML HPO Comparison](artifacts/ds2/visualizations/part2_selnnml_hpo_performance.png)

### Ablation Study (Paper Table IX)

| Architectural Configuration | KHFPD Accuracy | UCHDD Accuracy |
| :--- | :---: | :---: |
| Base learners only (average of 7 default classifiers) | 0.878 | 0.864 |
| Stacking + LR meta-learner (`SEL-LR`) | 0.900 | 0.883 |
| Stacking + NN meta-learner (unoptimized) | 0.900 | 0.883 |
| Stacking + NN + GP optimization | 0.920 | 0.933 |
| Stacking + NN + CMA-ES optimization | 0.927 | 0.933 |
| Stacking + NN + QMC optimization | 0.920 | 0.933 |
| **Stacking + NN + TPE optimization (Proposed)** | **0.940** | **0.917** |

### Comparison with Prior Published Studies (Paper Tables X and XI)

| Dataset | Study / Method | Accuracy |
| :--- | :--- | :---: |
| **KHFPD** | XGBoost with Optuna (`hyOPTXg`, Srinivas & Katarya, 2022) | 0.893 |
| **KHFPD** | CatBoost with SHAP Feature Selection (Baghdadi et al., 2023) | 0.909 |
| **KHFPD** | Stacked Ensemble (Islam et al., 2023) | 0.911 |
| **KHFPD** | **Proposed Method: SEL-NNML (TPE)** | **0.940** |
| **UCHDD** | BayesNet (Spencer et al., 2020) | 0.850 |
| **UCHDD** | Voting Ensemble (Javid et al., 2020) | 0.857 |
| **UCHDD** | Hybrid Random Forest + Decision Tree (Kavitha et al., 2021) | 0.887 |
| **UCHDD** | **Proposed Method: SEL-NNML (TPE)** | **0.917** |

### Statistical Significance and Clinical Interpretability

- **10-fold CV paired t-tests (Paper Tables V-VI, Bonferroni-corrected threshold α = 0.05 / 12 ≈ 0.0042):** `SEL-NNML (TPE)` achieves statistically significant gains over `Decision Tree (Default)` on both KHFPD (`p = 0.000306`, `t = 5.669`, Cohen's `d = 1.79`) and UCHDD (`p = 0.001691`, `t = 4.412`, Cohen's `d = 1.40`). Positive mean differences against most other models do not cross the strict Bonferroni threshold, which the paper attributes to limited sample sizes on both benchmark datasets.
- **McNemar's test on hold-out predictions (α = 0.05):** Included in notebooks `2.1` and `2.2`; no pairwise prediction disagreement reaches significance on either hold-out split.
- **Permutation feature importance (Paper Section V.D and Figs. 9-10):** Top predictors align with established clinical cardiovascular indicators, including ST-segment slope (`ST_Slope_Up`, `ST_Slope_Flat`), asymptomatic chest pain (`ChestPainType_ASY`), `Cholesterol`, `Sex`, and `ExerciseAngina` on KHFPD, alongside chest pain category (`cp_4`), fluoroscopy vessel count (`ca_0.0`), exercise angina (`exang`), ST slope (`slope`), and thallium test indicators (`thal`) on UCHDD.

| KHFPD (DS1) Feature Importance | UCHDD (DS2) Feature Importance |
| :---: | :---: |
| ![KHFPD Feature Importance](artifacts/ds1/visualizations/part3_feature_importance_bar.png) | ![UCHDD Feature Importance](artifacts/ds2/visualizations/part3_feature_importance_bar.png) |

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

> **Fast inspection vs. full retraining:** In notebooks `2.1` and `2.2`, Section 0 sets `SKIP_TRAINING = True` by default so you can load the pre-trained `.pkl` models and reproduce evaluations immediately. Change `SKIP_TRAINING = False` to rerun the full Optuna search from scratch.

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
  isbn      = {979-8-3315-8183-1},
  doi       = {10.1109/ICOT68409.2025.11425174},
  url       = {https://ieeexplore.ieee.org/document/11425174}
}
```

### IEEE Format

> A. Anas, N. Altaf, N. Z. Arief, and A. Nugroho, "Tree-Structured Parzen Estimator-Based Optimization in Stacking Ensemble Learning with Neural Network Meta-Learner for Heart Disease Prediction," in *Proc. 2025 13th International Conference on Orange Technology (ICOT)*, Bandung, Indonesia, Dec. 2025, pp. 1-10, doi: 10.1109/ICOT68409.2025.11425174.

---

## Acknowledgment

This research was supported by the Faculty of Computer Science, Mercu Buana University, Jakarta, Indonesia.
