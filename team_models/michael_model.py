# ================================================
# CS 422 - Breast Cancer Detection Project
# Team Member: Michael Levine
# Model: Logistic Regression
# Description: K-Nearest Neighbors (KNN)
#   - Selected Features: All 30 features
#   - Preprocessing: Standard Scaler, PCA
#   - Evaluation: Confusion Matrix and ROC Curve across multiple tests
#   - Notes: Average accuracy 94.1%
# ================================================

# import statements for libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import RocCurveDisplay, ConfusionMatrixDisplay

# reads data into pandas dataframe
data = pd.read_csv("data/breast_cancer_data.csv")

# stores features and targets in separate dataframes
X = data.loc[:, 'radius_mean':'fractal_dimension_worst']
y = data['diagnosis']

# splits dataset into testing and training subsets
X_train, X_test, y_train, y_test = train_test_split(X, y)

# scales and standardizes features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train.values)
X_test_scaled = scaler.transform(X_test.values)

# reduces features to 2 dimensions using PCA
pca = PCA(n_components=2)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

# trains KNN model on transformed dataset
knn = KNeighborsClassifier(n_neighbors=23)
knn.fit(X_train_pca, y_train)

# prints accuracy of KNN model
accuracy = knn.score(X_test_pca, y_test)
print("\nAccuracy: ", accuracy)

# scales and performs PCA on full dataset for visualization
X_full_scaled = scaler.transform(X.values)
X_full_pca = pca.transform(X_full_scaled)

# creates and displays PCA visualization of dataset
plt.figure()
plt.scatter(X_full_pca[y == 'B', 0], X_full_pca[y == 'B', 1], c='gray', label='Benign')
plt.scatter(X_full_pca[y == 'M', 0], X_full_pca[y == 'M', 1], c='red', label='Malignant')
plt.title("PCA Visualization of Breast Cancer Dataset")
plt.legend()
plt.show()

# creates and displays confusion matrix for KNN model
y_pred = knn.predict(X_test_pca)
ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
plt.title("Confusion Matrix for KNN")
plt.show()

# creates and displays ROC Curve for KNN model
RocCurveDisplay.from_estimator(knn, X_test_pca, y_test)
plt.title("ROC Curve for KNN")
plt.plot([0,1], [0,1], linestyle='--')
plt.show()