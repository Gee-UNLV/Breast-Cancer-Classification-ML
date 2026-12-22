# ================================================
# CS 422 - Breast Cancer Detection Project
# Team Member: Jeremy Besitula
# Model: Logistic Regression
# Description: 
#   - Selected Features: [concave points, symmetry]
#   - Preprocessing: MinMaxScaler
#   - Evaluation: 20-fold cross-validation to verify accuracy
#   - Notes: Uses the ucimlrepo package from Python
# ================================================

from ucimlrepo import fetch_ucirepo
# Annoying deprecation and compatibility warning that shows up on my machine only, but leaving it here to ensure no output weirdness.
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import sklearn
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import cross_val_score, cross_val_predict
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.linear_model import LogisticRegression
import pandas as pd
import matplotlib.pyplot as plt
  
# Pull dataset from the UCI ML Repo
breast_cancer_wisconsin_diagnostic = fetch_ucirepo(id=17) 
  
# feature and target as pandas dataframes
X = breast_cancer_wisconsin_diagnostic.data.features 
y = breast_cancer_wisconsin_diagnostic.data.targets

#	-----PREPROCESSING-----
subX = X[['concave_points1','symmetry1']]

yDiag = pd.DataFrame(y['Diagnosis'].replace({'M': 1, 'B': 0}))

jbScaler = MinMaxScaler()
subXdata = jbScaler.fit_transform(subX)
yNormData = jbScaler.fit_transform(yDiag)
subXnorm = pd.DataFrame(subXdata, columns=subX.columns)
yNorm = pd.DataFrame(yNormData, columns=yDiag.columns)
print("Selected Features: " + str(subXnorm.columns[0]) + " and " + str(subXnorm.columns[1]))

#	-----ALGORITHM: LOGISTIC REGRESSION-----
logModel = LogisticRegression()
logPreds = cross_val_predict(logModel, subXnorm.to_numpy(), (yNorm.to_numpy()).reshape(-1), cv=20)
logCM = confusion_matrix(yNorm, logPreds)
logCM_Disp = ConfusionMatrixDisplay(confusion_matrix=logCM, display_labels=['Malignant','Benign'])

numCorrect = np.sum(logPreds == (yNorm.to_numpy()).reshape(-1))

accScores = cross_val_score(logModel, subXnorm.to_numpy(), (yNorm.to_numpy()).reshape(-1), cv=20)
errScores = cross_val_score(logModel, subXnorm.to_numpy(), (yNorm.to_numpy()).reshape(-1), cv=20, scoring='neg_mean_squared_error')
errScores = np.sqrt(np.abs(errScores))

#	-----POSTPROCESSING: ANALYZING & DISPLAYING RESULTS-----
fig, ax1 = plt.subplots(figsize=(20,10))
folds = []
for i in range(1,21):
    folds.append(str(i))

# Bar Chart displaying the accuracy and error scores of the 20-Fold CV, should be blue and red, respectively.
ax1.bar(folds, accScores)
ax1.tick_params(axis='x', labelsize=15)
ax1.tick_params(axis='y', labelsize=15)
ax1.bar(folds, errScores, color='red')
ax1.set_xlabel("Folds", fontsize=20)
ax1.set_ylabel("Score", fontsize=20)
ax1.set_title("20-Fold CV Bar Chart",fontsize=30)
ax1.legend(labels=['Accuracy', 'RMSE'], fontsize=12)
plt.show()

# Confusion Matrix that compares the true labels vs predicted labels, Malignant vs Benign
logCM_Disp.plot()
logCM_plot = logCM_Disp.ax_
logCM_plot.set_title("20-Fold CV Confusion Matrix")
plt.show()
pcntCorrect = round(numCorrect / float(len(logPreds)), 3)
print("Fraction Correct Predictions: " + str(numCorrect) + "/" + str(len(logPreds)) + " ==> " + str(pcntCorrect) + "%")
