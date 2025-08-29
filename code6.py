import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    mean_squared_error, r2_score, accuracy_score,
    classification_report, confusion_matrix
)
import warnings
warnings.filterwarnings('ignore')

# Regression algorithms
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.svm import SVR, SVC
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

# DATASET CREATION
np.random.seed(42)
n_samples = 1500

data = {
    'feature_1': np.random.normal(0, 1, n_samples),
    'feature_2': np.random.normal(2, 1.5, n_samples),
    'feature_3': np.random.exponential(1, n_samples),
    'feature_4': np.random.uniform(-2, 2, n_samples),
    'feature_5': np.random.gamma(2, 1, n_samples),
    'categorical_1': np.random.choice(['A', 'B', 'C'], n_samples),
    'categorical_2': np.random.choice(['X', 'Y'], n_samples, p=[0.3, 0.7])
}

df = pd.DataFrame(data)

# Regression target (continuous)
regression_target = (
    2 * df['feature_1'] +
    1.5 * df['feature_2'] +
    -0.8 * df['feature_3'] +
    0.5 * df['feature_4'] +
    0.3 * df['feature_5'] +
    np.random.normal(0, 0.5, n_samples)  # noise
)

# Classification target (categorical)
classification_target = pd.cut(
    regression_target,
    bins=3,
    labels=['Low', 'Medium', 'High']
)

df['regression_target'] = regression_target
df['classification_target'] = classification_target

# Encode categorical variables
df_encoded = pd.get_dummies(df, columns=['categorical_1', 'categorical_2'])

print("Dataset Overview:")
print("="*50)
print(f"Dataset shape: {df_encoded.shape}")
print(f"Features: {[col for col in df_encoded.columns if 'target' not in col]}")
print(f"Regression target range: {df['regression_target'].min():.2f} to {df['regression_target'].max():.2f}")
print(f"Classification target distribution:\n{df['classification_target'].value_counts()}")

# DATA PREPARATION
feature_columns = [col for col in df_encoded.columns if 'target' not in col]
X = df_encoded[feature_columns]
y_reg = df_encoded['regression_target']
y_class = df['classification_target']

# Split data
X_train, X_test, y_train_reg, y_test_reg = train_test_split(X, y_reg, test_size=0.2, random_state=42)
_, _, y_train_class, y_test_class = train_test_split(X, y_class, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nTraining set size: {X_train_scaled.shape}")
print(f"Test set size: {X_test_scaled.shape}")

# REGRESSION MODELS
print("\n" + "="*60)
print("REGRESSION ALGORITHMS")
print("="*60)

regression_algorithms = {
    'Linear Regression': LinearRegression(),
    'Ridge Regression': Ridge(alpha=1.0),
    'Lasso Regression': Lasso(alpha=0.1),
    'Elastic Net': ElasticNet(alpha=0.1, l1_ratio=0.5),
    'Decision Tree': DecisionTreeRegressor(random_state=42),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
    'Support Vector Regression': SVR(kernel='rbf', C=1.0, gamma='scale'),
    'K-Nearest Neighbors': KNeighborsRegressor(n_neighbors=5)
}

regression_results = []
for name, algorithm in regression_algorithms.items():
    print(f"\nTraining {name}...")
    algorithm.fit(X_train_scaled, y_train_reg)
    y_pred_train = algorithm.predict(X_train_scaled)
    y_pred_test = algorithm.predict(X_test_scaled)

    train_mse = mean_squared_error(y_train_reg, y_pred_train)
    test_mse = mean_squared_error(y_test_reg, y_pred_test)
    train_r2 = r2_score(y_train_reg, y_pred_train)
    test_r2 = r2_score(y_test_reg, y_pred_test)

    cv_scores = cross_val_score(algorithm, X_train_scaled, y_train_reg, cv=5, scoring='r2')

    results = {
        'Algorithm': name,
        'Train MSE': train_mse,
        'Test MSE': test_mse,
        'Train R²': train_r2,
        'Test R²': test_r2,
        'CV R² Mean': cv_scores.mean(),
        'CV R² Std': cv_scores.std()
    }
    regression_results.append(results)

    print(f" Test R²: {test_r2:.4f}")
    print(f" Test MSE: {test_mse:.4f}")
    print(f" CV R² Mean: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")

regression_df = pd.DataFrame(regression_results)
print("\nRegression Results Summary:")
print("="*80)
print(regression_df.round(4).to_string(index=False))

# CLASSIFICATION MODELS
print("\n" + "="*60)
print("CLASSIFICATION ALGORITHMS")
print("="*60)

le = LabelEncoder()
y_train_class_encoded = le.fit_transform(y_train_class)
y_test_class_encoded = le.transform(y_test_class)

classification_algorithms = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
    'Support Vector Machine': SVC(kernel='rbf', random_state=42),
    'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
    'Naive Bayes': GaussianNB()
}

classification_results = []
for name, algorithm in classification_algorithms.items():
    print(f"\nTraining {name}...")
    algorithm.fit(X_train_scaled, y_train_class_encoded)
    y_pred_train = algorithm.predict(X_train_scaled)
    y_pred_test = algorithm.predict(X_test_scaled)

    train_accuracy = accuracy_score(y_train_class_encoded, y_pred_train)
    test_accuracy = accuracy_score(y_test_class_encoded, y_pred_test)

    cv_scores = cross_val_score(algorithm, X_train_scaled, y_train_class_encoded, cv=5, scoring='accuracy')

    results = {
        'Algorithm': name,
        'Train Accuracy': train_accuracy,
        'Test Accuracy': test_accuracy,
        'CV Accuracy Mean': cv_scores.mean(),
        'CV Accuracy Std': cv_scores.std()
    }
    classification_results.append(results)

    print(f" Test Accuracy: {test_accuracy:.4f}")
    print(f" CV Accuracy Mean: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")

classification_df = pd.DataFrame(classification_results)
print("\nClassification Results Summary:")
print("="*70)
print(classification_df.round(4).to_string(index=False))

# BEST MODELS
best_regression = regression_df.loc[regression_df['Test R²'].idxmax()]
best_classification = classification_df.loc[classification_df['Test Accuracy'].idxmax()]

print("\nBest Regression Model:", best_regression['Algorithm'])
print(" - Test R²:", round(best_regression['Test R²'], 4))
print(" - Test MSE:", round(best_regression['Test MSE'], 4))

print("\nBest Classification Model:", best_classification['Algorithm'])
print(" - Test Accuracy:", round(best_classification['Test Accuracy'], 4))

# Detailed classification analysis
best_class_name = best_classification['Algorithm']
best_class_model = classification_algorithms[best_class_name]
best_class_model.fit(X_train_scaled, y_train_class_encoded)
y_pred_best = best_class_model.predict(X_test_scaled)

print(f"\nDetailed Classification Report for {best_class_name}:")
print("-"*50)
print(classification_report(y_test_class_encoded, y_pred_best, target_names=le.classes_))

cm = confusion_matrix(y_test_class_encoded, y_pred_best)
print("\nConfusion Matrix:")
print(cm)
# HYPERPARAMETER TUNING
print("\n" + "="*60)
print("HYPERPARAMETER TUNING EXAMPLE")
print("="*60)

# Random Forest Regressor tuning
print("Tuning Random Forest Regressor...")
rf_reg_params = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, None],
    'min_samples_split': [2, 5, 10]
}
rf_reg = RandomForestRegressor(random_state=42)
rf_reg_grid = GridSearchCV(rf_reg, rf_reg_params, cv=5, scoring='r2', n_jobs=-1)
rf_reg_grid.fit(X_train_scaled, y_train_reg)

print(f"Best parameters: {rf_reg_grid.best_params_}")
print(f"Best CV score: {rf_reg_grid.best_score_:.4f}")

rf_reg_tuned_pred = rf_reg_grid.predict(X_test_scaled)
rf_reg_tuned_r2 = r2_score(y_test_reg, rf_reg_tuned_pred)
print(f"Tuned model Test R²: {rf_reg_tuned_r2:.4f}")

# Random Forest Classifier tuning
print("\nTuning Random Forest Classifier...")
rf_class_params = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, None],
    'min_samples_split': [2, 5, 10]
}
rf_class = RandomForestClassifier(random_state=42)
rf_class_grid = GridSearchCV(rf_class, rf_class_params, cv=5, scoring='accuracy', n_jobs=-1)
rf_class_grid.fit(X_train_scaled, y_train_class_encoded)

print(f"Best parameters: {rf_class_grid.best_params_}")
print(f"Best CV score: {rf_class_grid.best_score_:.4f}")

rf_class_tuned_pred = rf_class_grid.predict(X_test_scaled)
rf_class_tuned_acc = accuracy_score(y_test_class_encoded, rf_class_tuned_pred)
print(f"Tuned model Test Accuracy: {rf_class_tuned_acc:.4f}")

# PERFORMANCE VISUALIZATION
print("\n" + "="*60)
print("ALGORITHM PERFORMANCE VISUALIZATION")
print("="*60)

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Regression R² scores
reg_scores = regression_df.sort_values('Test R²', ascending=True)
axes[0, 0].barh(range(len(reg_scores)), reg_scores['Test R²'], color='lightblue', alpha=0.8)
axes[0, 0].set_yticks(range(len(reg_scores)))
axes[0, 0].set_yticklabels(reg_scores['Algorithm'], fontsize=10)
axes[0, 0].set_xlabel('R² Score')
axes[0, 0].set_title('Regression Algorithm Performance (Test R²)')
for i, v in enumerate(reg_scores['Test R²']):
    axes[0, 0].text(v + 0.01, i, f'{v:.3f}', va='center', fontsize=9)

# Classification accuracy scores
class_scores = classification_df.sort_values('Test Accuracy', ascending=True)
axes[0, 1].barh(range(len(class_scores)), class_scores['Test Accuracy'], color='lightcoral', alpha=0.8)
axes[0, 1].set_yticks(range(len(class_scores)))
axes[0, 1].set_yticklabels(class_scores['Algorithm'], fontsize=10)
axes[0, 1].set_xlabel('Accuracy Score')
axes[0, 1].set_title('Classification Algorithm Performance (Test Accuracy)')
for i, v in enumerate(class_scores['Test Accuracy']):
    axes[0, 1].text(v + 0.005, i, f'{v:.3f}', va='center', fontsize=9)

# Regression train vs test
axes[1, 0].scatter(regression_df['Train R²'], regression_df['Test R²'], s=100, alpha=0.7, color="blue")
axes[1, 0].plot([0, 1], [0, 1], 'r--', alpha=0.8, label='Perfect Generalization')
axes[1, 0].set_xlabel('Training R²')
axes[1, 0].set_ylabel('Test R²')
axes[1, 0].set_title('Regression: Training vs Test')
axes[1, 0].legend()
for i, row in regression_df.iterrows():
    axes[1, 0].annotate(row['Algorithm'][:8], (row['Train R²'], row['Test R²']), xytext=(5, 5),
                       textcoords='offset points', fontsize=8, alpha=0.7)

# Classification train vs test
axes[1, 1].scatter(classification_df['Train Accuracy'], classification_df['Test Accuracy'], s=100, alpha=0.7, color="green")
axes[1, 1].plot([0, 1], [0, 1], 'r--', alpha=0.8, label='Perfect Generalization')
axes[1, 1].set_xlabel('Training Accuracy')
axes[1, 1].set_ylabel('Test Accuracy')
axes[1, 1].set_title('Classification: Training vs Test')
axes[1, 1].legend()
for i, row in classification_df.iterrows():
    axes[1, 1].annotate(row['Algorithm'][:8], (row['Train Accuracy'], row['Test Accuracy']),
                        xytext=(5, 5), textcoords='offset points', fontsize=8, alpha=0.7)

plt.tight_layout()
plt.show()

# FEATURE IMPORTANCE
print("\n" + "="*60)
print("FEATURE IMPORTANCE ANALYSIS")
print("="*60)

rf_reg_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_reg_model.fit(X_train_scaled, y_train_reg)
rf_class_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_class_model.fit(X_train_scaled, y_train_class_encoded)

feature_importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Regression_Importance': rf_reg_model.feature_importances_,
    'Classification_Importance': rf_class_model.feature_importances_
}).sort_values('Regression_Importance', ascending=False)

print("Feature Importance from Random Forest:")
print(feature_importance_df.round(4).to_string(index=False))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Regression importance
ax1.barh(feature_importance_df['Feature'], feature_importance_df['Regression_Importance'], color="skyblue")
ax1.set_xlabel("Importance")
ax1.set_title("Feature Importance - Regression")

# Classification importance
feature_importance_df_class = feature_importance_df.sort_values('Classification_Importance', ascending=False)
ax2.barh(feature_importance_df_class['Feature'], feature_importance_df_class['Classification_Importance'], color="lightgreen")
ax2.set_xlabel("Importance")
ax2.set_title("Feature Importance - Classification")

plt.tight_layout()
plt.show()

# ALGORITHM SELECTION GUIDELINES
print("\n" + "="*60)
print("ALGORITHM SELECTION GUIDELINES")
print("="*60)

guidelines = {
    "Linear Regression": "Best for: Linear relationships, interpretability, baseline models.",
    "Ridge/Lasso": "Best for: Regularization, feature selection (Lasso), handling multicollinearity.",
    "Decision Trees": "Best for: Interpretability, non-linear patterns, handling missing values.",
    "Random Forest": "Best for: Robust performance, feature importance, handling noise.",
    "Gradient Boosting": "Best for: High performance, complex patterns, competitions.",
    "SVM": "Best for: High-dimensional data, non-linear patterns with kernels.",
    "KNN": "Best for: Simple implementation, local patterns, recommendation systems.",
    "Naive Bayes": "Best for: Text classification, categorical features, speed."
}

for algo, tip in guidelines.items():
    print(f"{algo}: {tip}")

# FINAL SUMMARY
print("\n" + "="*60)
print("ALGORITHM COMPARISON SUMMARY")
print("="*60)

print(f"Best Regression Algorithm: {best_regression['Algorithm']} (R² = {best_regression['Test R²']:.4f})")
print(f"Best Classification Algorithm: {best_classification['Algorithm']} (Accuracy = {best_classification['Test Accuracy']:.4f})")

print("\nKey Takeaways:")
print("1. Tree-based models (Random Forest, Gradient Boosting) often perform best.")
print("2. Linear models provide good baselines and interpretability.")
print("3. Cross-validation helps assess model reliability.")
print("4. Hyperparameter tuning can significantly improve performance.")
print("5. Feature importance helps explain model decisions.")