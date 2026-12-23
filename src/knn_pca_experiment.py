import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import confusion_matrix
from sklearn.decomposition import PCA

# function to test different k values
def check_k_values(X, y, k_list):
    best_k = None
    best_accuracy = 0.0
    for k in k_list:
        model = KNeighborsClassifier(n_neighbors=k)
        scores = cross_val_score(model, X, y, cv=10, scoring='accuracy')
        avg_score = scores.mean()
        print(f"k = {k}, average accuracy = {avg_score:.3f}")
        if avg_score > best_accuracy:
            best_accuracy = avg_score
            best_k = k
    print(f"\nBest k: {best_k}, with average accuracy = {best_accuracy:.3f}")
    return best_k, best_accuracy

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

# check which k works best before PCA
print("Checking best k WITHOUT PCA:")
k_values = [1, 3, 5, 7, 9, 11, 13, 15]
best_k, best_accuracy = check_k_values(X_scaled, y, k_values)

# final KNN model with best k (no PCA)
final_knn = KNeighborsClassifier(n_neighbors=best_k)
final_knn.fit(X_scaled, y)
predictions = final_knn.predict(X_scaled)
cm = confusion_matrix(y, predictions)

print("\nConfusion Matrix (no PCA):")
print(cm)

# ---------- PCA PART ----------
# apply PCA to reduce dimensionality
pca = PCA(n_components=5)
X_pca = pca.fit_transform(X_scaled)

print("\nExplained variance ratio (PCA):", pca.explained_variance_ratio_)
print("Total variance captured:", sum(pca.explained_variance_ratio_))

# check best k after PCA
print("\nChecking best k WITH PCA:")
best_k_pca, best_accuracy_pca = check_k_values(X_pca, y, k_values)

# final KNN model with best k after PCA
final_knn_pca = KNeighborsClassifier(n_neighbors=best_k_pca)
final_knn_pca.fit(X_pca, y)
predictions_pca = final_knn_pca.predict(X_pca)
cm_pca = confusion_matrix(y, predictions_pca)

print("\nConfusion Matrix (with PCA):")
print(cm_pca)
