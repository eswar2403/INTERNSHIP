# ============================================================
# TASK 2 - MOVIE RATING PREDICTION WITH PYTHON
# CodSoft Data Science Internship
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# ── 1. LOAD DATA ────────────────────────────────────────────
df = pd.read_csv("IMDb_Movies_India.csv", encoding='latin-1')
print("Shape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nFirst 5 rows:")
print(df.head())
print("\nMissing values:")
print(df.isnull().sum())

# ── 2. PREPROCESSING ─────────────────────────────────────────
# Drop rows with missing Rating (target)
df = df.dropna(subset=['Rating'])

# Clean 'Year' – extract 4-digit year
df['Year'] = df['Year'].astype(str).str.extract(r'(\d{4})').astype(float)

# Clean 'Duration' – extract numeric minutes
df['Duration'] = df['Duration'].astype(str).str.extract(r'(\d+)').astype(float)

# Clean 'Votes' – remove commas and convert
df['Votes'] = df['Votes'].astype(str).str.replace(',', '', regex=False)
df['Votes'] = pd.to_numeric(df['Votes'], errors='coerce')

# Fill numeric missing values with median
for col in ['Year', 'Duration', 'Votes']:
    df[col].fillna(df[col].median(), inplace=True)

# Encode top-N categorical features (Director, Genre, Actors)
def encode_top_n(series, n=50):
    top = series.value_counts().nlargest(n).index
    return series.where(series.isin(top), other='Other')

le = LabelEncoder()
for col in ['Genre', 'Director', 'Actor 1', 'Actor 2', 'Actor 3']:
    df[col] = df[col].fillna('Unknown')
    df[col] = encode_top_n(df[col])
    df[col] = le.fit_transform(df[col])

print("\nProcessed data sample:")
print(df.head())

# ── 3. EDA ───────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
fig.suptitle("IMDb Movies India – EDA", fontsize=14, fontweight='bold')

df['Rating'].plot(kind='hist', bins=30, ax=axes[0], color='steelblue', edgecolor='white')
axes[0].set_title("Rating Distribution")
axes[0].set_xlabel("Rating")

df.groupby('Year')['Rating'].mean().dropna().plot(ax=axes[1], color='darkorange')
axes[1].set_title("Avg Rating by Year")
axes[1].set_xlabel("Year")
axes[1].set_ylabel("Avg Rating")

axes[2].scatter(df['Votes'], df['Rating'], alpha=0.3, s=10, color='purple')
axes[2].set_title("Votes vs Rating")
axes[2].set_xlabel("Votes")
axes[2].set_ylabel("Rating")

plt.tight_layout()
plt.savefig("movies_eda.png", dpi=120)
plt.show()
print("\n[EDA chart saved as movies_eda.png]")

# ── 4. FEATURES & TARGET ─────────────────────────────────────
features = ['Year', 'Duration', 'Votes', 'Genre', 'Director',
            'Actor 1', 'Actor 2', 'Actor 3']
X = df[features]
y = df['Rating']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

print(f"\nTrain size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")

# ── 5. MODELS ────────────────────────────────────────────────
models = {
    "Linear Regression":       LinearRegression(),
    "Random Forest Regressor": RandomForestRegressor(n_estimators=100, random_state=42),
    "Gradient Boosting":       GradientBoostingRegressor(n_estimators=100, random_state=42)
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    rmse  = np.sqrt(mean_squared_error(y_test, preds))
    mae   = mean_absolute_error(y_test, preds)
    r2    = r2_score(y_test, preds)
    results[name] = {'model': model, 'preds': preds, 'rmse': rmse, 'mae': mae, 'r2': r2}
    print(f"\n{'='*45}")
    print(f"Model: {name}")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  MAE  : {mae:.4f}")
    print(f"  R²   : {r2:.4f}")

# ── 6. COMPARISON CHART ──────────────────────────────────────
metrics_df = pd.DataFrame({
    name: {'RMSE': v['rmse'], 'MAE': v['mae'], 'R²': v['r2']}
    for name, v in results.items()
}).T

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
fig.suptitle("Model Comparison", fontsize=14, fontweight='bold')
colors = ['#3498db', '#e74c3c', '#2ecc71']

for ax, col, label in zip(axes, ['RMSE','MAE','R²'],
                          ['RMSE (lower=better)','MAE (lower=better)','R² (higher=better)']):
    metrics_df[col].plot(kind='bar', ax=ax, color=colors, rot=15, edgecolor='white')
    ax.set_title(label)
    ax.set_ylabel(col)

plt.tight_layout()
plt.savefig("movies_comparison.png", dpi=120)
plt.show()
print("\n[Model comparison chart saved as movies_comparison.png]")

# ── 7. ACTUAL vs PREDICTED (Best Model) ──────────────────────
best_name = max(results, key=lambda k: results[k]['r2'])
best_preds = results[best_name]['preds']

plt.figure(figsize=(7, 5))
plt.scatter(y_test, best_preds, alpha=0.4, s=15, color='teal')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel("Actual Rating")
plt.ylabel("Predicted Rating")
plt.title(f"Actual vs Predicted – {best_name}")
plt.tight_layout()
plt.savefig("movies_pred.png", dpi=120)
plt.show()
print("[Actual vs Predicted chart saved as movies_pred.png]")

print(f"\n✅ Best Model: {best_name}  (R²: {results[best_name]['r2']:.4f})")
