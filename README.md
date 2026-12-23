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