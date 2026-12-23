import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# load dataset
df = pd.read_csv('data/breast_cancer_data.csv')

# Diagnosis Distribution
# map diagnosis values
df['diagnosis'] = df['diagnosis'].map({'M': 'Malignant', 'B': 'Benign'})

# pie chart
counts = df['diagnosis'].value_counts()
colors = ['#ff5c8a', '#8ad2ff']  # optional: pink for malignant, blue for benign
explode = (0.05, 0)  # slightly offset the first slice

plt.figure(figsize=(6, 6))
plt.pie(counts, labels=counts.index, autopct='%1.1f%%', startangle=140, colors=colors, explode=explode, shadow=True)
plt.title('Diagnosis Distribution')
plt.tight_layout()
plt.show()


df = pd.read_csv('data/breast_cancer_data.csv')

# make sure diagnosis is numeric (if not already)
df['diagnosis'] = df['diagnosis'].map({'M': 1, 'B': 0})

# compute correlation matrix
corr_matrix = df.corr(numeric_only=True)

# grab top correlated features with 'diagnosis'
top_corr = corr_matrix['diagnosis'].abs().sort_values(ascending=False)[1:11]  # skip correlation with itself

# plot bar chart for clarity
plt.figure(figsize=(8, 5))
sns.barplot(x=top_corr.values, y=top_corr.index, palette='coolwarm')
plt.title('Top 10 Features Most Correlated with Diagnosis')
plt.xlabel('Absolute Correlation with Diagnosis')
plt.tight_layout()
plt.show()
