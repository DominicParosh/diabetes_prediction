"""
================================================================================
PROJECT 2: Diabetes Prediction — Multi-Model Comparison
================================================================================
Compares Logistic Regression, Random Forest, Gradient Boosting, SVM, and KNN
on a diabetes prediction task. Includes cross-validation, hyperparameter notes,
ROC curves, confusion matrices, feature importance, and a final leaderboard.
================================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve,
                             confusion_matrix, classification_report)
import warnings
warnings.filterwarnings("ignore")

# ── Configuration ──────────────────────────────────────────────────────────────
np.random.seed(42)
OUTPUT_DIR = "/home/claude/outputs"
import os; os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#0f0f0f",
    "axes.facecolor": "#1a1a2e",
    "axes.edgecolor": "#333",
    "text.color": "#e0e0e0",
    "axes.labelcolor": "#e0e0e0",
    "xtick.color": "#aaa",
    "ytick.color": "#aaa",
    "grid.color": "#2a2a3e",
    "font.family": "sans-serif",
    "font.size": 10,
})
PALETTE = ["#e50914", "#46d369", "#5a9fd4", "#f5c518", "#b064d4"]

print("=" * 70)
print("PROJECT 2: DIABETES PREDICTION — MULTI-MODEL COMPARISON")
print("=" * 70)

# ── 1. Generate Synthetic Diabetes Dataset ─────────────────────────────────────
n = 2000
age = np.random.normal(50, 15, n).clip(18, 90)
bmi = np.random.normal(28, 6, n).clip(15, 55)
glucose = np.random.normal(110, 30, n).clip(60, 250)
blood_pressure = np.random.normal(80, 12, n).clip(50, 130)
insulin = np.random.normal(150, 80, n).clip(10, 600)
skin_thickness = np.random.normal(25, 10, n).clip(5, 60)
dpf = np.random.exponential(0.5, n).clip(0.05, 2.5)  # diabetes pedigree function
pregnancies = np.random.poisson(3, n).clip(0, 15)
hba1c = np.random.normal(5.7, 0.9, n).clip(3.5, 10)

# Generate outcome with realistic feature relationships
logit = (-6
         + 0.03 * age
         + 0.08 * bmi
         + 0.025 * glucose
         + 0.5 * dpf
         + 0.3 * hba1c
         - 0.01 * blood_pressure
         + np.random.normal(0, 0.5, n))
prob = 1 / (1 + np.exp(-logit))
diabetes = (prob > 0.5).astype(int)

df = pd.DataFrame({
    "Age": age, "BMI": bmi, "Glucose": glucose, "BloodPressure": blood_pressure,
    "Insulin": insulin, "SkinThickness": skin_thickness, "DiabetesPedigree": dpf,
    "Pregnancies": pregnancies, "HbA1c": hba1c, "Diabetes": diabetes,
})
df = df.round(2)

print(f"\nDataset shape: {df.shape}")
print(f"Target distribution:\n{df['Diabetes'].value_counts().to_string()}")
print(f"Diabetes rate: {df['Diabetes'].mean():.1%}")

# ── 2. EDA Visualizations ─────────────────────────────────────────────────────
print("\n── Exploratory Data Analysis ──")
fig, axes = plt.subplots(3, 3, figsize=(16, 14))
feature_cols = [c for c in df.columns if c != "Diabetes"]

for i, col in enumerate(feature_cols):
    ax = axes[i // 3, i % 3]
    for label, color in [(0, "#5a9fd4"), (1, "#e50914")]:
        subset = df[df["Diabetes"] == label][col]
        ax.hist(subset, bins=30, alpha=0.6, color=color,
                label=f"{'Diabetic' if label else 'Healthy'}", density=True)
    ax.set_title(col, fontsize=11, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.2)

plt.suptitle("DIABETES PREDICTION — Feature Distributions by Class",
             fontsize=16, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/p2_feature_distributions.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ Saved: p2_feature_distributions.png")

# Correlation matrix
fig, ax = plt.subplots(figsize=(10, 8))
corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, ax=ax, linewidths=0.5, linecolor="#333",
            vmin=-1, vmax=1, square=True)
ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/p2_correlation_matrix.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ Saved: p2_correlation_matrix.png")

# ── 3. Preprocessing ──────────────────────────────────────────────────────────
X = df.drop("Diabetes", axis=1)
y = df["Diabetes"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                      random_state=42, stratify=y)
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)
print(f"\nTrain: {X_train_sc.shape[0]}  |  Test: {X_test_sc.shape[0]}")

# ── 4. Model Training & Evaluation ────────────────────────────────────────────
print("\n── Model Training ──")
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, max_depth=5, random_state=42),
    "SVM (RBF)": SVC(kernel="rbf", probability=True, random_state=42),
    "KNN (k=7)": KNeighborsClassifier(n_neighbors=7),
}

results = {}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    # Cross-validation
    cv_scores = cross_val_score(model, X_train_sc, y_train, cv=cv, scoring="roc_auc")
    
    # Fit and predict
    model.fit(X_train_sc, y_train)
    y_pred = model.predict(X_test_sc)
    y_prob = model.predict_proba(X_test_sc)[:, 1]
    
    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
        "CV AUC (mean)": cv_scores.mean(),
        "CV AUC (std)": cv_scores.std(),
        "y_prob": y_prob,
        "y_pred": y_pred,
    }
    results[name] = metrics
    print(f"  {name:25s} | AUC: {metrics['ROC-AUC']:.4f} | "
          f"F1: {metrics['F1']:.4f} | CV AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ── 5. ROC Curves ─────────────────────────────────────────────────────────────
print("\n── Plotting Results ──")
fig, ax = plt.subplots(figsize=(10, 8))
for i, (name, res) in enumerate(results.items()):
    fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
    ax.plot(fpr, tpr, color=PALETTE[i], linewidth=2.5,
            label=f"{name} (AUC = {res['ROC-AUC']:.3f})")

ax.plot([0, 1], [0, 1], "w--", alpha=0.3, linewidth=1)
ax.fill_between([0, 1], [0, 1], alpha=0.05, color="white")
ax.set_xlabel("False Positive Rate", fontsize=12)
ax.set_ylabel("True Positive Rate", fontsize=12)
ax.set_title("ROC Curves — Model Comparison", fontsize=16, fontweight="bold")
ax.legend(fontsize=10, loc="lower right")
ax.grid(True, alpha=0.2)
ax.set_xlim(-0.02, 1.02)
ax.set_ylim(-0.02, 1.02)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/p2_roc_curves.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ Saved: p2_roc_curves.png")

# ── 6. Confusion Matrices ─────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 5, figsize=(22, 4))
for i, (name, res) in enumerate(results.items()):
    cm = confusion_matrix(y_test, res["y_pred"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Reds", ax=axes[i],
                linewidths=1, linecolor="#333", cbar=False,
                xticklabels=["Healthy", "Diabetic"],
                yticklabels=["Healthy", "Diabetic"])
    axes[i].set_title(name.split("(")[0].strip(), fontsize=10, fontweight="bold")
    axes[i].set_xlabel("Predicted")
    if i == 0:
        axes[i].set_ylabel("Actual")

plt.suptitle("Confusion Matrices — All Models", fontsize=14, fontweight="bold", y=1.05)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/p2_confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ Saved: p2_confusion_matrices.png")

# ── 7. Feature Importance (RF + GB) ───────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for idx, (name, key) in enumerate([("Random Forest", "Random Forest"),
                                     ("Gradient Boosting", "Gradient Boosting")]):
    model = models[key]
    importances = model.feature_importances_
    sorted_idx = np.argsort(importances)
    axes[idx].barh(range(len(sorted_idx)), importances[sorted_idx],
                   color=PALETTE[idx + 1], alpha=0.85, edgecolor="#fff", linewidth=0.3)
    axes[idx].set_yticks(range(len(sorted_idx)))
    axes[idx].set_yticklabels(X.columns[sorted_idx])
    axes[idx].set_xlabel("Importance")
    axes[idx].set_title(f"{name} — Feature Importance", fontsize=12, fontweight="bold")
    axes[idx].grid(True, alpha=0.2, axis="x")

plt.suptitle("Feature Importance Analysis", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/p2_feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ Saved: p2_feature_importance.png")

# ── 8. Final Leaderboard ──────────────────────────────────────────────────────
print("\n── FINAL LEADERBOARD ──")
leaderboard = pd.DataFrame({
    name: {k: v for k, v in res.items() if k not in ["y_prob", "y_pred"]}
    for name, res in results.items()
}).T.sort_values("ROC-AUC", ascending=False)

print(leaderboard.to_string(float_format="%.4f"))

winner = leaderboard.index[0]
print(f"\n  🏆 WINNER: {winner} (AUC = {leaderboard.loc[winner, 'ROC-AUC']:.4f})")

fig, ax = plt.subplots(figsize=(12, 5))
metrics_to_plot = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
x = np.arange(len(metrics_to_plot))
width = 0.15
for i, (name, res) in enumerate(results.items()):
    vals = [res[m] for m in metrics_to_plot]
    ax.bar(x + i * width, vals, width, label=name, color=PALETTE[i],
           alpha=0.85, edgecolor="#fff", linewidth=0.3)

ax.set_xticks(x + width * 2)
ax.set_xticklabels(metrics_to_plot)
ax.set_ylim(0.5, 1.0)
ax.set_ylabel("Score")
ax.set_title("Model Performance Comparison — All Metrics", fontsize=14, fontweight="bold")
ax.legend(fontsize=8, loc="lower right")
ax.grid(True, alpha=0.2, axis="y")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/p2_model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ Saved: p2_model_comparison.png")

print("\n" + "=" * 70)
print("PROJECT 2 COMPLETE")
print("=" * 70)
