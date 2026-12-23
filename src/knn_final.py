# ================================================
# CS 422 - Breast Cancer Detection Project
# Team Member: Gerica Buchanan
# Model: K-Nearest Neighbors (KNN)
# Description:
#   - Selected Features: radius_mean, texture_mean, perimeter_mean, area_mean,
#     smoothness_mean, compactness_mean, concavity_mean, concave points_mean,
#     symmetry_mean, fractal_dimension_mean
#   - Preprocessing: MinMaxScaler applied to features; PCA tested but not used
#   - Evaluation: 10-fold cross-validation used to select best k; final k=13
#   - Notes: Final accuracy ~94.2%, strong confusion matrix results
# ================================================

import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

# function to test different k values
def check_k_values(X, y, k_list):
    best_k = None
    best_accuracy = 0.0
    accuracy_scores = []

    for k in k_list:
        model = KNeighborsClassifier(n_neighbors=k)
        scores = cross_val_score(model, X, y, cv=10, scoring='accuracy')
        avg_score = scores.mean()
        accuracy_scores.append(avg_score)
        print(f"k = {k}, average accuracy = {avg_score:.3f}")
        if avg_score > best_accuracy:
            best_accuracy = avg_score
            best_k = k

    print(f"\nBest k: {best_k}, with average accuracy = {best_accuracy:.3f}")
    return best_k, best_accuracy, accuracy_scores

# load data
df = pd.read_csv("data/breast_cancer_data.csv")

# encode 'diagnosis' (M=1, B=0)
df['diagnosis'] = df['diagnosis'].map({'M': 1, 'B': 0})

# target selected features
features = [
    'radius_mean',
    'texture_mean',
    'perimeter_mean',
    'area_mean',
    'smoothness_mean',
    'compactness_mean',
    'concavity_mean',
    'concave points_mean',
    'symmetry_mean',
    'fractal_dimension_mean']

X = df[features]
y = df['diagnosis']

# normalize features
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# check which k works best and collect accuracy scores
k_values = [1, 3, 5, 7, 9, 11, 13, 15]
best_k, best_accuracy, accuracy_list = check_k_values(X_scaled, y, k_values)

# plot accuracy vs k
plt.figure(figsize=(8, 5))
plt.plot(k_values, accuracy_list, marker='o', color='#4f81bd', linewidth=2, markersize=8, markerfacecolor='#c4cecc')
plt.title('KNN Accuracy vs. k Value')
plt.xlabel('k (Number of Neighbors)')
plt.ylabel('Average Accuracy (10-fold CV)')
plt.xticks(k_values)
plt.grid(True)
plt.tight_layout()
plt.show()

# final KNN model with best k
final_knn = KNeighborsClassifier(n_neighbors=best_k)
final_knn.fit(X_scaled, y)

# print the confusion matrix
predictions = final_knn.predict(X_scaled)
cm = confusion_matrix(y, predictions)

print("\nConfusion Matrix:")
print(cm)
