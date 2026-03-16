# ============================================================
# TASK 1 - TITANIC SURVIVAL PREDICTION
# CodSoft Data Science Internship
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
import warnings
warnings.filterwarnings('ignore')

# ── 1. LOAD DATA ────────────────────────────────────────────
df = pd.read_csv("Titanic-Dataset.csv")
print("Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nMissing values:")
print(df.isnull().sum())

# ── 2. EDA ───────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle("Titanic EDA", fontsize=14, fontweight='bold')

df['Survived'].value_counts().plot(kind='bar', ax=axes[0],
    color=['#e74c3c','#2ecc71'], rot=0)
axes[0].set_title("Survival Count")
axes[0].set_xticklabels(['Died', 'Survived'])

sns.barplot(data=df, x='Pclass', y='Survived', ax=axes[1], palette='viridis')
axes[1].set_title("Survival Rate by Class")

sns.barplot(data=df, x='Sex', y='Survived', ax=axes[2], palette='coolwarm')
axes[2].set_title("Survival Rate by Gender")

plt.tight_layout()
plt.savefig("titanic_eda.png", dpi=120)
plt.show()
print("\n[EDA chart saved as titanic_eda.png]")

# ── 3. PREPROCESSING ─────────────────────────────────────────
df = df.drop(columns=['PassengerId', 'Name', 'Ticket', 'Cabin'])

# Fill missing values
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# Encode categorical columns
le = LabelEncoder()
df['Sex']      = le.fit_transform(df['Sex'])        # male=1, female=0
df['Embarked'] = le.fit_transform(df['Embarked'])

print("\nProcessed data sample:")
print(df.head())

# ── 4. TRAIN / TEST SPLIT ────────────────────────────────────
X = df.drop(columns='Survived')
y = df['Survived']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

print(f"\nTrain size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")

# ── 5. MODELS ────────────────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=200),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42)
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc   = accuracy_score(y_test, preds)
    results[name] = (model, preds, acc)
    print(f"\n{'='*40}")
    print(f"Model: {name}")
    print(f"Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, preds, target_names=['Died','Survived']))

# ── 6. CONFUSION MATRICES ────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle("Confusion Matrices", fontsize=14, fontweight='bold')
for ax, (name, (model, preds, acc)) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, preds)
    disp = ConfusionMatrixDisplay(cm, display_labels=['Died','Survived'])
    disp.plot(ax=ax, colorbar=False)
    ax.set_title(f"{name}\nAccuracy: {acc:.2%}")
plt.tight_layout()
plt.savefig("titanic_confusion.png", dpi=120)
plt.show()
print("\n[Confusion matrix saved as titanic_confusion.png]")

# ── 7. FEATURE IMPORTANCE (Random Forest) ───────────────────
rf_model = results["Random Forest"][0]
feat_imp = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values()

plt.figure(figsize=(8, 5))
feat_imp.plot(kind='barh', color='steelblue')
plt.title("Feature Importance – Random Forest")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("titanic_features.png", dpi=120)
plt.show()
print("[Feature importance chart saved as titanic_features.png]")

# ── 8. BEST MODEL SUMMARY ────────────────────────────────────
best_name = max(results, key=lambda k: results[k][2])
print(f"\n✅ Best Model: {best_name}  (Accuracy: {results[best_name][2]:.2%})")
