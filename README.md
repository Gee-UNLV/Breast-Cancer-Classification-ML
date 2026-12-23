# Breast-Cancer-Classification-ML
A collaborative machine learning project exploring breast cancer classification using K-Nearest Neighbors, Logistic Regression, feature selection, and model evaluation.

# Breast Cancer Diagnosis Through Multiple ML Lenses

## Project Overview

This collaborative machine learning project explores the classification of breast tumors as malignant or benign using supervised machine learning algorithms.

The project was motivated by the importance of early and accurate breast cancer detection in supporting timely treatment. Our team investigated how different machine learning techniques could identify patterns in tumor characteristics and evaluate classification performance.

This project was developed for an undergraduate Computer Science machine learning course and is intended for educational and research purposes, not clinical diagnosis.

## Project Objectives

- Explore machine learning techniques for binary classification.
- Analyze relationships between tumor characteristics and diagnosis.
- Compare model performance using different features and classification techniques.
- Investigate the effects of data preprocessing and feature selection.
- Evaluate model performance using appropriate classification metrics.

## My Role and Contributions

**Team Leader | K-Nearest Neighbors (KNN) Model Development**

- Coordinated project activities and ensured deadlines were met.
- Reviewed team deliverables for completeness and consistency.
- Managed final project submissions.
- Created the final project presentation.
- Developed and evaluated two KNN model iterations.
- Experimented with feature selection and model optimization.

The original academic project was developed collaboratively and included AI-assisted programming. Future independent improvements will be documented separately to demonstrate continued technical development.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming and machine learning implementation |
| Pandas | Data loading, manipulation, and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Data preprocessing, classification, and model evaluation |
| Matplotlib | Data visualization and performance analysis |
| Seaborn | Statistical visualization and correlation analysis |
| Git & GitHub | Version control and project documentation |

## Methodology

### 1. Data Loading

The breast cancer dataset was loaded into a Pandas DataFrame for analysis and preprocessing.

### 2. Feature Selection

Relevant numerical tumor characteristics were selected as input features (X), while the known diagnosis was assigned as the target variable (y).

### 3. Data Preprocessing

MinMaxScaler was used to normalize numerical features and reduce the influence of differences in feature magnitude on distance-based classification.

### 4. Model Development

Multiple K-Nearest Neighbors (KNN) configurations were explored, including:

- A baseline model using three features.
- An expanded model using ten features.
- An experimental model incorporating Principal Component Analysis (PCA).

### 5. Hyperparameter Tuning

Different values of K were evaluated to investigate how the number of nearest neighbors affected classification accuracy.

### 6. Model Evaluation

Cross-validation, accuracy scores, and confusion matrices were used to examine model performance.

The original evaluation methodology has limitations, including potential data leakage during preprocessing and evaluation on training data. The reported results should therefore be interpreted within the context of an academic machine learning project.

## Dataset

This project uses the Breast Cancer Wisconsin (Diagnostic) dataset.

- **Observations:** 569
- **Numerical features:** 30
- **Target variable:** Diagnosis
- **Classification categories:** Malignant (M) and Benign (B)

### Dataset Source

Breast Cancer Wisconsin (Diagnostic) Dataset

Original source: UCI Machine Learning Repository

https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic

The dataset contains numerical characteristics of cell nuclei, including radius, texture, perimeter, area, smoothness, and compactness.

## Repository Structure

```
Breast-Cancer-Classification-ML/
│
├── data/
│   └── breast_cancer_data.csv
│
├── docs/
│   ├── final_presentation.pdf
│   └── final_report.pdf
│
├── src/
│   ├── data_visualization.py
│   ├── knn_baseline.py
│   ├── knn_final.py
│   └── knn_pca_experiment.py
│
├── team_models/
│   ├── henry_logistic_regression.py
│   ├── jeremy_model.py
│   └── michael_model.py
│
├── .gitignore
└── README.md
```

- **data/** — Local dataset directory.
- **docs/** — Original academic presentation and project report.
- **src/** — My KNN implementations, experiments, and data visualizations.
- **team_models/** — Additional implementations developed by team members.

## Team Credits

**Team: The Riddlerz**

| Team Member | Role |
|---|---|
| Gee Buchanan | Team Leader and KNN Model Development |
| Jeremy Besitula | Project Contributor |
| Michael Levine | Project Contributor |
| Henry Nguyen | Logistic Regression Model Development |

## Project Status

**Completed — Academic Project**

This repository preserves the original collaborative machine learning project for educational and portfolio purposes. It is not intended for clinical use or active development.

## Model Results

The final KNN implementation evaluated eight different values of K using 10-fold cross-validation.

| K Value | Average Accuracy |
|---|---|
| 1 | 91.2% |
| 3 | 93.3% |
| 5 | 93.0% |
| 7 | 93.7% |
| 9 | 93.5% |
| 11 | 94.0% |
| **13** | **94.2%** |
| 15 | 93.5% |

The best-performing configuration among those tested was K = 13, achieving an average cross-validation accuracy of 94.2%.

### Confusion Matrix

| Actual / Predicted | Benign | Malignant |
|---|---:|---:|
| Benign | 347 | 10 |
| Malignant | 17 | 195 |

The final model correctly classified 542 of 569 observations when evaluated on its training data.

### Evaluation Limitations

The original implementation performs feature scaling before cross-validation and generates its confusion matrix using training data. These methodological limitations may result in optimistic performance estimates.

The results are presented as part of the original academic project and do not represent independently validated clinical performance.

## Installation and Usage

### Clone the Repository

```bash
git clone https://github.com/Gee-UNLV/Breast-Cancer-Classification-ML.git
cd Breast-Cancer-Classification-ML
```

### Create a Virtual Environment (Windows)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Run the Final KNN Model

From the repository root:

```bash
python src/knn_final.py
```

The script displays cross-validation accuracy scores, the best-performing K value, and a confusion matrix.