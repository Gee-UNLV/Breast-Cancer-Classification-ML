# ================================================
# CS 422 - Breast Cancer Detection Project
# Team Member: Henry Nguyen
# Model: Logistic Regression
# Description: 
#   - Selected Features: radius_mean, texture_mean, compactness_mean, radius_worst, texture_worst, compactness_worst
#   - Preprocessing: Standard Scaler, PCA tested but not used
#   - Evaluation: 10-fold cross-validation used to determine accuracy
#   - Notes: Final Accuracy 95.42%
# ================================================

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

# Load the dataset
data = pd.read_csv("data/breast_cancer_data.csv")

# Select relevant features and the target
x = data[['radius_mean', 'texture_mean', 'compactness_mean',
           #'radius_se', 'texture_se', 'compactness_se',
          'radius_worst', 'texture_worst', 'compactness_worst'
          ]]
y = data['diagnosis'].map({'B': 0, 'M': 1})  # 'B' -> 0 (benign), 'M' -> 1 (malignant)

# Scale the features
scaler = StandardScaler()
xScaled = scaler.fit_transform(x)

# Set up 5-fold cross-validation
cv = KFold(n_splits=10, shuffle=True, random_state=42)
accuracyResults = []
coefficients = []
confusionMatrices = []

# Class labels for reference
labels = ['Benign (0)', 'Malignant (1)']

# Run the cross-validation
for foldIndex, (trainIdx, testIdx) in enumerate(cv.split(xScaled), 1):
    xTrain, xTest = xScaled[trainIdx], xScaled[testIdx]
    yTrain, yTest = y.iloc[trainIdx], y.iloc[testIdx]
    
    logregModel = LogisticRegression(max_iter=10000)
    logregModel.fit(xTrain, yTrain)
    
    predictions = logregModel.predict(xTest)
    
    # Accuracy
    accuracy = accuracy_score(yTest, predictions)
    accuracyResults.append(accuracy)
    
    # Coefficients
    coefficients.append(logregModel.coef_)
    
    # Confusion Matrix
    cm = confusion_matrix(yTest, predictions)
    confusionMatrices.append(cm)
    
    print(f'Fold {foldIndex} Confusion Matrix:')
    print(pd.DataFrame(cm, index=labels, columns=labels), '\n')

# Total Confusion Matrix
totalCM = sum(confusionMatrices)
print("Total Confusion Matrix (across all folds):")
print(pd.DataFrame(totalCM, index=labels, columns=labels))

# Average Confusion Matrix
averageCM = np.mean(confusionMatrices, axis=0).round().astype(int)
print("\nAverage Confusion Matrix (rounded):")
print(pd.DataFrame(averageCM, index=labels, columns=labels))

# Accuracy Stats
avgAccuracy = np.mean(accuracyResults)
totalSamples = totalCM.sum()
totalCorrect = totalCM.trace()
totalIncorrect = totalSamples - totalCorrect

print(f"\nTotal Predictions Evaluated: {totalSamples}")
print(f"Total Correct Predictions: {totalCorrect}")
print(f"Total Incorrect Predictions: {totalIncorrect}")
print(f"Average Accuracy: {avgAccuracy:.4f}")

# Coefficients Table
coeffDf = pd.DataFrame(
    np.array(coefficients).reshape(-1, x.shape[1]),
    columns=x.columns
)
coeffDf['accuracy'] = accuracyResults
print("\nCross-Validation Coefficients and Accuracy:")
print(coeffDf)

# Heatmap of Total Confusion Matrix
plt.figure(figsize=(6, 5))
sns.heatmap(totalCM, annot=True, fmt='d', cmap='Blues',
            xticklabels=labels, yticklabels=labels, cbar=False)
plt.title('Total Confusion Matrix (5-Fold CV)')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.tight_layout()
plt.show()

