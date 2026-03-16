# ============================================================
# TASK 3 - IRIS FLOWER CLASSIFICATION
# CodSoft Data Science Internship
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
import warnings
warnings.filterwarnings('ignore')

# ── 1. LOAD DATA ────────────────────────────────────────────
df = pd.read_csv("IRIS.csv")
print("Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nSpecies distribution:")
print(df['species'].value_counts())
print("\nMissing values:", df.isnull().sum().sum())

# ── 2. EDA ───────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
fig.suptitle("Iris Dataset – EDA", fontsize=15, fontweight='bold')

colors = {'Iris-setosa': '#e74c3c', 'Iris-versicolor': '#3498db', 'Iris-virginica': '#2ecc71'}

# Scatter: sepal
for sp, grp in df.groupby('species'):
    axes[0,0].scatter(grp['sepal_length'], grp['sepal_width'],
                      label=sp, color=colors[sp], alpha=0.7, s=50)
axes[0,0].set_title("Sepal Length vs Width")
axes[0,0].set_xlabel("Sepal Length")
axes[0,0].set_ylabel("Sepal Width")
axes[0,0].legend()

# Scatter: petal
for sp, grp in df.groupby('species'):
    axes[0,1].scatter(grp['petal_length'], grp['petal_width'],
                      label=sp, color=colors[sp], alpha=0.7, s=50)
axes[0,1].set_title("Petal Length vs Width")
axes[0,1].set_xlabel("Petal Length")
axes[0,1].set_ylabel("Petal Width")
axes[0,1].legend()

# Box plot
df_melt = df.melt(id_vars='species', var_name='Feature', value_name='Value')
sns.boxplot(data=df_melt, x='Feature', y='Value', hue='species',
            ax=axes[1,0], palette=list(colors.values()))
axes[1,0].set_title("Feature Distribution by Species")
axes[1,0].set_xticklabels(axes[1,0].get_xticklabels(), rotation=15)

# Correlation heatmap
corr = df.drop(columns='species').corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', ax=axes[1,1])
axes[1,1].set_title("Feature Correlation Heatmap")

plt.tight_layout()
plt.savefig("iris_eda.png", dpi=120)
plt.show()
print("\n[EDA chart saved as iris_eda.png]")

# ── 3. PREPROCESSING ─────────────────────────────────────────
le = LabelEncoder()
X = df.drop(columns='species')
y = le.fit_transform(df['species'])     # setosa=0, versicolor=1, virginica=2

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nTrain: {X_train.shape[0]}  |  Test: {X_test.shape[0]}")

# ── 4. MODELS ────────────────────────────────────────────────
models = {
    "KNN (k=5)":       KNeighborsClassifier(n_neighbors=5),
    "Decision Tree":   DecisionTreeClassifier(random_state=42),
    "Random Forest":   RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM (RBF)":       SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc   = accuracy_score(y_test, preds)
    cv_scores = cross_val_score(model, X_scaled, y, cv=5)
    results[name] = {'model': model, 'preds': preds,
                     'acc': acc, 'cv_mean': cv_scores.mean(),
                     'cv_std': cv_scores.std()}
    print(f"\n{'='*45}")
    print(f"Model: {name}")
    print(f"  Test Accuracy : {acc:.4f}")
    print(f"  CV Accuracy   : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, preds,
          target_names=le.classes_))

# ── 5. ACCURACY COMPARISON CHART ─────────────────────────────
model_names = list(results.keys())
test_accs   = [results[n]['acc']     for n in model_names]
cv_accs     = [results[n]['cv_mean'] for n in model_names]

x = np.arange(len(model_names))
width = 0.35

plt.figure(figsize=(9, 5))
plt.bar(x - width/2, test_accs, width, label='Test Accuracy', color='steelblue')
plt.bar(x + width/2, cv_accs,   width, label='CV Accuracy',   color='darkorange')
plt.xticks(x, model_names, rotation=10)
plt.ylim(0.85, 1.02)
plt.ylabel("Accuracy")
plt.title("Model Accuracy Comparison")
plt.legend()
plt.tight_layout()
plt.savefig("iris_accuracy.png", dpi=120)
plt.show()
print("\n[Accuracy chart saved as iris_accuracy.png]")

# ── 6. CONFUSION MATRICES ────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle("Confusion Matrices – All Models", fontsize=14, fontweight='bold')
for ax, (name, vals) in zip(axes.ravel(), results.items()):
    cm   = confusion_matrix(y_test, vals['preds'])
    disp = ConfusionMatrixDisplay(cm, display_labels=le.classes_)
    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(f"{name}  (Acc: {vals['acc']:.2%})")
plt.tight_layout()
plt.savefig("iris_confusion.png", dpi=120)
plt.show()
print("[Confusion matrices saved as iris_confusion.png]")

# ── 7. BEST MODEL SUMMARY ────────────────────────────────────
best_name = max(results, key=lambda k: results[k]['acc'])
print(f"\n✅ Best Model: {best_name}  (Test Accuracy: {results[best_name]['acc']:.2%})")

# ── 8. PREDICT A SAMPLE ──────────────────────────────────────
best_model = results[best_name]['model']
sample = np.array([[5.1, 3.5, 1.4, 0.2]])   # Expected: setosa
sample_scaled = scaler.transform(sample)
prediction = best_model.predict(sample_scaled)
print(f"\n🌸 Sample Prediction [5.1, 3.5, 1.4, 0.2] → {le.classes_[prediction[0]]}")
