**English** | [日本語](./README.ja.md)

# AI / ML Engineering Portfolio

Selected work documenting my progression from classical statistical learning and applied analytics toward current machine-learning engineering practice.

Listed in reverse chronological order, these earlier academic and exploratory projects cover my foundations in statistics, machine learning, feature engineering, and risk-aware evaluation. 

## Background

The public projects in this repository document my foundation in:

- classical machine learning and statistical modeling
- healthcare-related classification problems
- anomaly detection and time-series feature engineering
- model evaluation under asymmetric error costs

In my current work, I have expanded into PyTorch, deep-learning pipelines, testing, debugging, and performance optimization. Detailed examples are omitted here because the code and data are proprietary.

This repository is intended as a work sample for AI/ML engineering roles, including healthcare applications where reproducibility, interpretability, privacy, and safe use are important.

## How I approach ML work

Across these projects, the main habits I bring to a problem are:

- **Problem framing:** Turning messy, unlabeled, or high-stakes questions into tractable analytical tasks with clear boundaries.
- **Data judgment:** Inspecting data quality, gaps, and assumptions before modeling.
- **Risk-aware evaluation:** Choosing metrics around real error consequences, stating limitations plainly, and recommending against use when evidence falls short.
- **Engineering growth:** Moving exploratory notebook analysis into reusable Python pipeline classes.

## Repository overview

| Project | Year | Focus | Contents |
| :--- | ---: | :--- | :--- |
| [01 - Income anomaly detection](./01_income_anomaly_detection/) | 2024 | Time-series features, text cleanup, unsupervised anomaly rules | Report, notebook, synthetic data, Python pipeline scripts |
| [02 - Breast tumor classification](./02_breast_tumor_classification/) | 2023 | Supervised model comparison, false-negative rate | Report, public data, notebook |
| [03 - Heart disease classification](./03_heart_disease_classification/) | 2022 | Baseline modeling, clinical error trade-offs | Report |

All client identifiers and real transaction records have been removed. Public benchmarks or synthetic data are used throughout.

## 01 - Income anomaly detection

[Open project](./01_income_anomaly_detection/)

This project was originally developed as part of a Georgia Tech Master of Science in Analytics capstone project, built to flag past drops and stops in recurring income streams from historical bank logs (retrospective analysis only, not forecasting). 

It normalizes free-text transaction memos, groups recurring streams over multi-month histories, scores drops with median absolute deviation (with a small floor on fixed streams), and flags unreplaced stops using linear regression on cumulative sums. 

Because the original data is confidential, the notebook and CSV here use a smaller synthetic dataset with the same schema, so outputs are illustrative.

- **Keywords:** `longitudinal time series`, `irregular intervals`, `regex text preprocessing`, `EDA`, `feature engineering`, `unsupervised anomaly detection`, `MAD`, `CUSUM`, `modular Python OOP`

- **Contents:** Project report, EDA and modeling notebook, synthetic CSV dataset, and refactored Python pipeline scripts ([`Transactions_Preprocessing.py`](./01_income_anomaly_detection/ML_pipeline_scripts/Transactions_Preprocessing.py), [`Income_anomaly_detection.py`](./01_income_anomaly_detection/ML_pipeline_scripts/Income_anomaly_detection.py))

### What I'd do differently today

I would scope the problem from an engineering point of view early - clarifying where the output will run in production, what latency or failure modes matter, and how downstream consumers use the flags. I'd still keep exploration in a notebook, but move pre-processing and detection into a structured package with pinned dependencies, clear documentation, and unit tests on edge cases (like fixed salaries, missing memos, and multi-stream users). The client asked specifically for outlier detection on historical logs rather than forecasting, so computing stats over each full timeline matched the brief; however, if adapted for forward-looking prediction, I would only use data available up to each date to avoid leakage, and match stop windows to how often each stream pays.


## 02 - Breast tumor classification

[Open project](./02_breast_tumor_classification/)

This project compares classical binary classifiers (logistic regression, linear and kernel SVM, kNN, naive Bayes, decision trees, random forests, and neural networks) on the Wisconsin Diagnostic Breast Cancer dataset using PCA, L1-regularized feature selection, and repeated random train/test splits. Simpler models held up well against heavier ones, and evaluating false-negative rate alongside overall misclassification changed which models looked best.

- **Keywords:** `binary classification`, `PCA`, `L1 regularization`, `Monte Carlo cross-validation`, `false-negative rate`, `asymmetric error cost`, `healthcare tabular data`

- **Contents:** Project report, public Wisconsin Diagnostic Breast Cancer dataset, and classification notebook.

- **Limitations:** This is a small public benchmark dataset and an academic analysis. It is not a clinical diagnostic system and does not establish clinical validity, generalization to hospitals or populations, calibration, or deployment safety.

### What I'd do differently today

When I first started this project, I ran into data leakage from fitting scaling and PCA before splitting, and had to rework the loops to fit them on the training data instead. Today I would just put those steps in a pipeline from the start, set random seeds consistently for reproducibility, and align both tuning and model comparisons more directly with the cost of missed cases.

## 03 - Heart disease classification

[Open project](./03_heart_disease_classification/)

This academic project represents an early baseline comparing classical models for predicting the presence or absence of heart disease using physiological and demographic features across repeated random train/test splits.

None of the models reached a low enough false-negative rate to justify clinical use, so the report recommended against adopting them.

This project is included primarily as evidence of my early foundation in statistical learning and risk-aware model evaluation.

- **Keywords:** `baseline modeling`, `clinical tabular data`, `Monte Carlo cross-validation`, `misclassification rate`, `false-negative rate`, `conservative risk evaluation`

- **Contents:** Project report only.

### What I'd do differently today

This was originally done in R; today I would build it in Python, save the code and setup alongside the report instead of leaving only a PDF, handle categorical codes as categories rather than numbers, and test on outside data before drawing any broader conclusions.

## Running the notebooks

The notebooks were created at different points in my development and may require small adjustments for current library versions. They should be opened and run from their respective project directories so that relative data paths resolve correctly. Older notebooks use random splits without fixing every seed, so exact numbers may vary slightly.

The income-anomaly notebook requires the NLTK English stopword corpus. If it is not already installed, run:

```python
import nltk
nltk.download("stopwords")
```
