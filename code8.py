import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    KFold, StratifiedKFold, LeaveOneOut, TimeSeriesSplit,
    cross_val_score, cross_validate, validation_curve, learning_curve
)
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
from sklearn.datasets import make_classification, make_regression

import warnings, time
warnings.filterwarnings('ignore')

print("="*70)
print("COMPREHENSIVE CROSS-VALIDATION DEMONSTRATION")
print("="*70)

# SECTION 1: CREATE DATASETS
print("\n" + "="*50)
print("1. CREATING DEMONSTRATION DATASETS")
print("="*50)

# Classification dataset
X_class, y_class = make_classification(
    n_samples=1000, n_features=10, n_informative=5,
    n_redundant=2, n_classes=3, random_state=42
)
print(f"Classification dataset: {X_class.shape[0]} samples, {X_class.shape[1]} features")
print(f"Class distribution: {np.bincount(y_class)}")

# Regression dataset
X_reg, y_reg = make_regression(
    n_samples=1000, n_features=10, noise=0.1, random_state=42
)
print(f"Regression dataset: {X_reg.shape[0]} samples, {X_reg.shape[1]} features")
print(f"Target range: [{y_reg.min():.2f}, {y_reg.max():.2f}]")

# Time series dataset
np.random.seed(42)
n_time_samples = 200
time_index = np.arange(n_time_samples)
trend = 0.02 * time_index
seasonal = 2 * np.sin(2 * np.pi * time_index / 20)
noise = np.random.normal(0, 0.5, n_time_samples)
y_time_series = trend + seasonal + noise

def create_time_series_features(y, n_lags=5):
    X = np.zeros((len(y) - n_lags, n_lags))
    y_shifted = np.zeros(len(y) - n_lags)
    for i in range(n_lags, len(y)):
        X[i - n_lags] = y[i - n_lags:i]
        y_shifted[i - n_lags] = y[i]
    return X, y_shifted

X_time, y_time = create_time_series_features(y_time_series, n_lags=5)
print(f"Time series dataset: {X_time.shape[0]} samples, {X_time.shape[1]} lag features")

# ======================================================
# SECTION 2: K-FOLD
# ======================================================
print("\n" + "="*50)
print("2. K-FOLD CROSS-VALIDATION")
print("="*50)

k_values = [3, 5, 10]
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=50, random_state=42),
    'Decision Tree': DecisionTreeClassifier(random_state=42)
}

k_fold_results = []
for k in k_values:
    print(f"\nK = {k} folds:")
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    for model_name, model in models.items():
        scores = cross_val_score(model, X_class, y_class, cv=kf, scoring='accuracy')
        result = {
            'K': k,
            'Model': model_name,
            'Mean_Accuracy': scores.mean(),
            'Std_Accuracy': scores.std(),
            'Min_Accuracy': scores.min(),
            'Max_Accuracy': scores.max()
        }
        k_fold_results.append(result)
        print(f"{model_name:20}: {scores.mean():.4f} (±{scores.std():.4f}) "
              f"[{scores.min():.4f}, {scores.max():.4f}]")

k_fold_df = pd.DataFrame(k_fold_results)

# SECTION 3: STRATIFIED K-FOLD
print("\n" + "="*50)
print("3. STRATIFIED K-FOLD CROSS-VALIDATION")
print("="*50)

X_imbal, y_imbal = make_classification(
    n_samples=1000, n_features=10,n_informative=3, n_classes=3,
    weights=[0.7, 0.2, 0.1], random_state=42
)
print(f"Imbalanced dataset class distribution: {np.bincount(y_imbal)}")

kf_regular = KFold(n_splits=5, shuffle=True, random_state=42)
kf_stratified = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

model = LogisticRegression(max_iter=1000, random_state=42)
scores_regular = cross_val_score(model, X_imbal, y_imbal, cv=kf_regular, scoring='accuracy')
scores_stratified = cross_val_score(model, X_imbal, y_imbal, cv=kf_stratified, scoring='accuracy')

print(f"Regular K-Fold: {scores_regular.mean():.4f} (±{scores_regular.std():.4f})")
print(f"Stratified K-Fold: {scores_stratified.mean():.4f} (±{scores_stratified.std():.4f})")

# SECTION 4: LOOCV
print("\n" + "="*50)
print("4. LEAVE-ONE-OUT CROSS-VALIDATION")
print("="*50)

X_small, y_small = X_class[:100], y_class[:100]
loo = LeaveOneOut()
loocv_model = LogisticRegression(max_iter=1000, random_state=42)
loocv_scores = cross_val_score(loocv_model, X_small, y_small, cv=loo, scoring='accuracy')
print(f"LOOCV Mean Accuracy: {loocv_scores.mean():.4f} (±{loocv_scores.std():.4f})")

# SECTION 5: TIME SERIES CV
print("\n" + "="*50)
print("5. TIME SERIES CROSS-VALIDATION")
print("="*50)

tscv = TimeSeriesSplit(n_splits=5)
ts_model = LinearRegression()
ts_scores = cross_val_score(ts_model, X_time, y_time, cv=tscv, scoring='r2')
print(f"Time Series CV R²: {ts_scores.mean():.4f} (±{ts_scores.std():.4f})")

# SECTION 6: ADVANCED CV (Validation Curve, Learning Curve)
print("\n" + "="*50)
print("6. ADVANCED CROSS-VALIDATION TECHNIQUES")
print("="*50)

# Validation Curve for RandomForest max_depth
param_range = [1, 2, 5, 10, 15, 20, None]
train_scores, test_scores = validation_curve(
    RandomForestClassifier(n_estimators=50, random_state=42),
    X_class, y_class,
    param_name="max_depth",
    param_range=param_range,
    cv=5, scoring="accuracy"
)

for i, depth in enumerate(param_range):
    print(f"Depth={depth}: Train={train_scores[i].mean():.3f}, Test={test_scores[i].mean():.3f}")

# Learning Curve
train_sizes, train_scores_lc, test_scores_lc = learning_curve(
    RandomForestClassifier(n_estimators=50, random_state=42),
    X_class, y_class,
    cv=5, scoring="accuracy"
)
print("\nLearning Curve sample results:")
for i in range(len(train_sizes)):
    print(f"Train size={train_sizes[i]} -> Train={train_scores_lc[i].mean():.3f}, "
          f"Test={test_scores_lc[i].mean():.3f}")

# SECTION 7: BEST PRACTICES
print("\n" + "="*50)
print("7. CROSS-VALIDATION BEST PRACTICES")
print("="*50)

k_range = range(2, 11)
cv_means = []
for k in k_range:
    scores = cross_val_score(LogisticRegression(max_iter=1000, random_state=42),
                             X_class, y_class, cv=k, scoring='accuracy')
    cv_means.append(scores.mean())

optimal_k = k_range[np.argmax(cv_means)]
print(f"Optimal K: {optimal_k} with accuracy={max(cv_means):.4f}")

# END
print("\n" + "="*60)
print("CROSS-VALIDATION SUMMARY COMPLETE")
print("="*60)
# SECTION 8: VISUALIZATION
print("\n" + "="*50)
print("8. CROSS-VALIDATION VISUALIZATION")
print("="*50)

fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# 1. K-Fold results comparison (Heatmap)
k_fold_pivot = k_fold_df.pivot(index='Model', columns='K', values='Mean_Accuracy')
im1 = axes[0, 0].imshow(k_fold_pivot.values, cmap='RdYlBu_r', aspect='auto')
axes[0, 0].set_xticks(range(len(k_fold_pivot.columns)))
axes[0, 0].set_xticklabels(k_fold_pivot.columns)
axes[0, 0].set_yticks(range(len(k_fold_pivot.index)))
axes[0, 0].set_yticklabels(k_fold_pivot.index)
axes[0, 0].set_title('K-Fold Accuracy by Model and K')
for i in range(len(k_fold_pivot.index)):
    for j in range(len(k_fold_pivot.columns)):
        axes[0, 0].text(j, i, f'{k_fold_pivot.iloc[i, j]:.3f}',
                        ha='center', va='center', color='black', fontsize=9)

# 2. Regular vs Stratified K-Fold (Bar chart)
methods = ['Regular K-Fold', 'Stratified K-Fold']
mean_scores = [scores_regular.mean(), scores_stratified.mean()]
std_scores = [scores_regular.std(), scores_stratified.std()]
bars = axes[0, 1].bar(methods, mean_scores, yerr=std_scores, capsize=10,
                      color=['lightcoral', 'lightblue'], alpha=0.8)
axes[0, 1].set_ylabel('Accuracy')
axes[0, 1].set_title('Regular vs Stratified K-Fold CV')
for bar, mean_score in zip(bars, mean_scores):
    height = bar.get_height()
    axes[0, 1].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{mean_score:.3f}', ha='center', va='bottom', fontsize=9)

# 3. Validation Curve (line plot)
depth_values = [str(d) if d else "None" for d in param_range]
train_mean = train_scores.mean(axis=1)
train_std = train_scores.std(axis=1)
test_mean = test_scores.mean(axis=1)
test_std = test_scores.std(axis=1)
axes[0, 2].plot(depth_values, train_mean, 'o-', color='blue', label='Train')
axes[0, 2].fill_between(depth_values, train_mean - train_std, train_mean + train_std, alpha=0.2, color='blue')
axes[0, 2].plot(depth_values, test_mean, 's-', color='red', label='Validation')
axes[0, 2].fill_between(depth_values, test_mean - test_std, test_mean + test_std, alpha=0.2, color='red')
axes[0, 2].set_xlabel('max_depth')
axes[0, 2].set_ylabel('Accuracy')
axes[0, 2].set_title('Validation Curve (Random Forest)')
axes[0, 2].legend()

# 4. Learning Curve (line plot)
axes[1, 0].plot(train_sizes, train_scores_lc.mean(axis=1), 'o-', color='blue', label='Train')
axes[1, 0].fill_between(train_sizes,
                        train_scores_lc.mean(axis=1) - train_scores_lc.std(axis=1),
                        train_scores_lc.mean(axis=1) + train_scores_lc.std(axis=1), alpha=0.2, color='blue')
axes[1, 0].plot(train_sizes, test_scores_lc.mean(axis=1), 's-', color='red', label='Validation')
axes[1, 0].fill_between(train_sizes,
                        test_scores_lc.mean(axis=1) - test_scores_lc.std(axis=1),
                        test_scores_lc.mean(axis=1) + test_scores_lc.std(axis=1), alpha=0.2, color='red')
axes[1, 0].set_xlabel('Training Set Size')
axes[1, 0].set_ylabel('Accuracy')
axes[1, 0].set_title('Learning Curve (Random Forest)')
axes[1, 0].legend()

# 5. Optimal K selection
axes[1, 1].errorbar(list(k_range), cv_means, yerr=np.std(cv_means), fmt='o-', capsize=5, color='purple')
axes[1, 1].axvline(x=optimal_k, color='red', linestyle='--', alpha=0.7, label=f'Optimal K={optimal_k}')
axes[1, 1].set_xlabel('K (Number of Folds)')
axes[1, 1].set_ylabel('Mean Accuracy')
axes[1, 1].set_title('Choosing Optimal K')
axes[1, 1].legend()
axes[1, 1].grid(alpha=0.3)

# 6. Time Series CV visualization
axes[1, 2].plot(range(len(y_time_series)), y_time_series, 'b-', alpha=0.7, label='Time Series')
colors = ['red', 'green', 'purple', 'orange', 'brown']
for fold_num, (train_idx, test_idx) in enumerate(TimeSeriesSplit(n_splits=5).split(X_time)):
    train_start, train_end = train_idx[0] + 5, train_idx[-1] + 5
    test_start, test_end = test_idx[0] + 5, test_idx[-1] + 5
    if fold_num < 3:
        axes[1, 2].axvspan(train_start, train_end, alpha=0.2, color=colors[fold_num], label=f'Fold {fold_num+1} Train')
        axes[1, 2].axvspan(test_start, test_end, alpha=0.4, color=colors[fold_num], label=f'Fold {fold_num+1} Test')
axes[1, 2].set_xlabel('Time Index')
axes[1, 2].set_ylabel('Value')
axes[1, 2].set_title('Time Series Cross-Validation')
axes[1, 2].legend(bbox_to_anchor=(1.05, 1), loc='upper left')

plt.tight_layout()
plt.show()

# FINAL SUMMARY
print("\n" + "="*60)
print("CROSS-VALIDATION SUMMARY AND RECOMMENDATIONS")
print("="*60)

recommendations = {
    "General Purpose": "Use 5-fold or 10-fold cross-validation",
    "Small Datasets": "Consider LOOCV, but be aware of computational cost",
    "Imbalanced Data": "Always use Stratified K-Fold for classification",
    "Time Series": "Use TimeSeriesSplit to respect temporal order",
    "Large Datasets": "5-fold CV gives a good balance of accuracy and speed",
    "Model Selection": "Use validation curves to tune hyperparameters",
    "Performance Assessment": "Use learning curves to diagnose over/underfitting",
    "Computational Budget": "Lower K for faster results, higher K for stable estimates"
}

print("Cross-Validation Recommendations:")
for scenario, rec in recommendations.items():
    print(f"{scenario:20}: {rec}")

print("\nKey Insights:")
print(f"- Optimal K for this dataset: {optimal_k}")
print("- Stratified CV gives more stable results on imbalanced data")
print("- LOOCV is detailed but computationally expensive")
print("- Time Series CV avoids data leakage in temporal data")
print("- Multi-metric evaluation provides more complete insights")
print(f"\nCross-Validation Best Practices:")
print("1. Always use appropriate CV method for your data type")
print("2. Report both mean and standard deviation of CV scores")
print("3. Use stratification for classification with imbalanced classes")
print("4. Respect temporal order in time series data")
print("5. Consider computational cost vs. accuracy trade-offs")
print("6. Use validation curves for hyperparameter tuning")
print("7. Monitor for overfitting using training vs. validation scores")