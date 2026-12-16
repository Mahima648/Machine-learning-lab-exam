
import kagglehub
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score,
    confusion_matrix, classification_report
)

# Create output folder
os.makedirs("outputs", exist_ok=True)

# ==========================================
# 1. DOWNLOAD DATASET
# ==========================================

path = kagglehub.dataset_download("uciml/iris")

print("Dataset Path:", path)
print("Available Files:", os.listdir(path))

df = pd.read_csv(os.path.join(path, "Iris.csv"))

print("\nFirst Five Rows:")
print(df.head())

# ==========================================
# 2. DATASET OVERVIEW
# ==========================================

print("\nShape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nData Types:")
print(df.dtypes)

print("\nStatistics:")
print(df.describe())

# ==========================================
# 3. DUPLICATES AND MISSING VALUES
# ==========================================

print("\nDuplicates:", df.duplicated().sum())
print("\nMissing Values:")
print(df.isnull().sum())

df = df.drop_duplicates()
df = df.drop(columns=["Id"], errors="ignore")

# ==========================================
# 4. MISSING VALUE CHART
# ==========================================

df.isnull().sum().plot(kind="bar")
plt.title("Missing Values")
plt.savefig("outputs/missing_values.png")
plt.show()

# ==========================================
# 5. TARGET ANALYSIS
# ==========================================

print("\nSpecies Frequency:")
print(df["Species"].value_counts())

sns.countplot(data=df, x="Species")
plt.title("Iris Species Distribution")
plt.savefig("outputs/species_distribution.png")
plt.show()

# ==========================================
# 6. UNIVARIATE ANALYSIS
# ==========================================

features = [
    "SepalLengthCm",
    "SepalWidthCm",
    "PetalLengthCm",
    "PetalWidthCm"
]

df[features].hist(figsize=(10, 8))
plt.tight_layout()
plt.savefig("outputs/histograms.png")
plt.show()

# ==========================================
# 7. BIVARIATE ANALYSIS
# ==========================================

sns.scatterplot(
    data=df,
    x="PetalLengthCm",
    y="PetalWidthCm",
    hue="Species"
)

plt.title("Petal Length vs Petal Width")
plt.savefig("outputs/scatterplot.png")
plt.show()

# ==========================================
# 8. CORRELATION HEATMAP
# ==========================================

sns.heatmap(
    df[features].corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")
plt.savefig("outputs/heatmap.png")
plt.show()

# ==========================================
# 9. FEATURE AND TARGET
# ==========================================

X = df[features]
y = df["Species"]

# ==========================================
# 10. TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# ==========================================
# 11. DECISION TREE MODEL
# ==========================================

model = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=3,
    random_state=42
)

model.fit(X_train, y_train)

# ==========================================
# 12. PREDICTION
# ==========================================

y_pred = model.predict(X_test)

# ==========================================
# 13. EVALUATION
# ==========================================

print("\nAccuracy:",
      accuracy_score(y_test, y_pred))

print("Macro Precision:",
      precision_score(y_test, y_pred,
                      average="macro", zero_division=0))

print("Macro Recall:",
      recall_score(y_test, y_pred,
                   average="macro", zero_division=0))

print("Macro F1:",
      f1_score(y_test, y_pred,
               average="macro", zero_division=0))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ==========================================
# 14. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(y_test, y_pred,
                      labels=model.classes_)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=model.classes_,
    yticklabels=model.classes_
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.savefig("outputs/confusion_matrix.png")
plt.show()

# ==========================================
# 15. DECISION TREE VISUALIZATION
# ==========================================

plt.figure(figsize=(16, 9))

plot_tree(
    model,
    feature_names=features,
    class_names=model.classes_,
    filled=True,
    rounded=True
)

plt.title("Entropy Decision Tree - Depth 3")

plt.savefig("outputs/decision_tree.png")
plt.show()

# ==========================================
# 16. FEATURE IMPORTANCE
# ==========================================

importance = pd.Series(
    model.feature_importances_,
    index=features
)

print("\nFeature Importance:")
print(importance)

importance.sort_values().plot(kind="barh")
plt.title("Feature Importance")
plt.savefig("outputs/feature_importance.png")
plt.show()

# ==========================================
# 17. FINAL RESULT
# ==========================================

print("\nBest Parameters:")
print(model.get_params())

print("\nFINAL MACRO F1:",
      f1_score(y_test, y_pred, average="macro"))

print("\nQ1 COMPLETED SUCCESSFULLY!")
