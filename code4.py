import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Create a sample dataset for demonstration
np.random.seed(42)
n_samples = 1000
data = {
    'age': np.random.normal(35, 10, n_samples).astype(int),
    'income': np.random.normal(50000, 15000, n_samples),
    'education_years': np.random.normal(16, 3, n_samples),
    'experience': np.random.normal(10, 5, n_samples),
    'satisfaction': np.random.choice(['Low', 'Medium', 'High'], n_samples),
    'department': np.random.choice(['IT', 'Finance', 'HR', 'Marketing'], n_samples)
}

# Ensure realistic values
data['age'] = np.clip(data['age'], 22, 65)
data['income'] = np.clip(data['income'], 30000, 120000)
data['education_years'] = np.clip(data['education_years'], 12, 24).astype(int)
data['experience'] = np.clip(data['experience'], 0, 40)

df = pd.DataFrame(data)

print("Dataset Overview:")
print("="*50)
print(f"Dataset shape: {df.shape}")
print(f"\nData types:\n{df.dtypes}")
print(f"\nFirst 5 rows:\n{df.head()}")

# UNIVARIATE ANALYSIS 
print("\n" + "="*50)
print("UNIVARIATE ANALYSIS")
print("="*50)

# Descriptive statistics
numerical_cols = ['age', 'income', 'education_years', 'experience']
print("\nDescriptive Statistics for Numerical Variables:")
print(df[numerical_cols].describe())

# Missing values
print(f"\nMissing values:\n{df.isnull().sum()}")

# Histograms + KDE
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle('Distribution of Numerical Variables', fontsize=16)
for i, col in enumerate(numerical_cols):
    row = i // 2
    col_idx = i % 2
    axes[row, col_idx].hist(df[col], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    sns.kdeplot(df[col], ax=axes[row, col_idx], color='orange')
    axes[row, col_idx].axvline(df[col].mean(), color='red', linestyle='--', label=f'Mean: {df[col].mean():.2f}')
    axes[row, col_idx].axvline(df[col].median(), color='green', linestyle='--', label=f'Median: {df[col].median():.2f}')
    axes[row, col_idx].set_title(f'Distribution of {col}')
    axes[row, col_idx].legend()
    axes[row, col_idx].grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Boxplots
fig, axes = plt.subplots(1, 4, figsize=(20, 5))
fig.suptitle('Box Plots for Outlier Detection', fontsize=16)
for i, col in enumerate(numerical_cols):
    box_plot = axes[i].boxplot(df[col], patch_artist=True)
    box_plot['boxes'][0].set_facecolor('lightcoral')
    axes[i].set_title(f'Box Plot of {col}')
    axes[i].grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Categorical analysis
categorical_cols = ['satisfaction', 'department']
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle('Distribution of Categorical Variables', fontsize=16)
for i, col in enumerate(categorical_cols):
    value_counts = df[col].value_counts()
    axes[i].bar(value_counts.index, value_counts.values, color=['salmon', 'lightgreen', 'skyblue', 'orange'])
    axes[i].set_title(f'Distribution of {col}')
    axes[i].set_ylabel('Count')
    for j, v in enumerate(value_counts.values):
        axes[i].text(j, v + 10, str(v), ha='center', va='bottom')
plt.tight_layout()
plt.show()

# BIVARIATE ANALYSIS
print("\n" + "="*50)
print("BIVARIATE ANALYSIS")
print("="*50)

# Correlation matrix
correlation_matrix = df[numerical_cols].corr()
print("Correlation Matrix:")
print(correlation_matrix.round(3))

plt.figure(figsize=(10, 8))
mask = np.triu(np.ones_like(correlation_matrix))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
            square=True, linewidths=0.5, cbar_kws={"shrink": .5}, mask=mask)
plt.title('Correlation Matrix of Numerical Variables')
plt.show()

# Scatter plots
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Scatter Plots for Bivariate Analysis', fontsize=16)
relationships = [
    ('age', 'income'), ('education_years', 'income'),
    ('experience', 'income'), ('age', 'experience')
]
for i, (x_var, y_var) in enumerate(relationships):
    row = i // 2
    col = i % 2
    axes[row, col].scatter(df[x_var], df[y_var], alpha=0.6, color='darkblue')
    axes[row, col].set_xlabel(x_var.replace('_', ' ').title())
    axes[row, col].set_ylabel(y_var.replace('_', ' ').title())
    axes[row, col].set_title(f'{x_var.title()} vs {y_var.title()}')

    # Trend line
    z = np.polyfit(df[x_var], df[y_var], 1)
    p = np.poly1d(z)
    axes[row, col].plot(df[x_var].sort_values(), p(df[x_var].sort_values()), "r--", alpha=0.7)

    # Correlation
    corr_coef = df[x_var].corr(df[y_var])
    axes[row, col].text(0.05, 0.95, f'r = {corr_coef:.3f}',
                        transform=axes[row, col].transAxes,
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    axes[row, col].grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Categorical vs Numerical
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Categorical vs Numerical Variable Analysis', fontsize=16)
sns.boxplot(data=df, x='satisfaction', y='income', ax=axes[0, 0])
axes[0, 0].set_title('Income Distribution by Satisfaction Level')
sns.boxplot(data=df, x='department', y='income', ax=axes[0, 1])
axes[0, 1].set_title('Income Distribution by Department')
sns.violinplot(data=df, x='satisfaction', y='age', ax=axes[1, 0])
axes[1, 0].set_title('Age Distribution by Satisfaction Level')
sns.violinplot(data=df, x='department', y='age', ax=axes[1, 1])
axes[1, 1].set_title('Age Distribution by Department')
plt.tight_layout()
plt.show()

# MULTIVARIATE ANALYSIS
print("\n" + "="*50)
print("MULTIVARIATE ANALYSIS")
print("="*50)

sns.pairplot(df[numerical_cols + ['satisfaction']], hue='satisfaction', diag_kind='hist')
plt.suptitle('Pair Plot of All Numerical Variables', y=1.02)
plt.show()

# 3D scatter plots
fig = plt.figure(figsize=(12, 5))
ax1 = fig.add_subplot(121, projection='3d')
scatter = ax1.scatter(df['age'], df['experience'], df['income'],
                      c=df['education_years'], cmap='viridis', alpha=0.6)
ax1.set_xlabel('Age')
ax1.set_ylabel('Experience')
ax1.set_zlabel('Income')
ax1.set_title('3D: Age, Experience, Income (colored by Education)')
plt.colorbar(scatter, ax=ax1, shrink=0.5)

ax2 = fig.add_subplot(122, projection='3d')
colors = {'Low': 'red', 'Medium': 'blue', 'High': 'green'}
for level in df['satisfaction'].unique():
    mask = df['satisfaction'] == level
    ax2.scatter(df.loc[mask, 'age'], df.loc[mask, 'education_years'], df.loc[mask, 'income'],
                c=colors[level], label=level, alpha=0.6)
ax2.set_xlabel('Age')
ax2.set_ylabel('Education Years')
ax2.set_zlabel('Income')
ax2.set_title('3D: Age, Education, Income by Satisfaction')
ax2.legend()
plt.tight_layout()
plt.show()

#STATISTICAL TESTS 
print("\nStatistical Tests:")
print("-" * 30)
satisfaction_groups = [group['income'].values for _, group in df.groupby('satisfaction')]
f_stat, p_value = stats.f_oneway(*satisfaction_groups)
print(f"ANOVA test (Satisfaction vs Income): F-statistic = {f_stat:.4f}, p-value = {p_value:.4f}")

contingency_table = pd.crosstab(df['satisfaction'], df['department'])
chi2, p_chi2, dof, expected = stats.chi2_contingency(contingency_table)
print(f"Chi-square test (Satisfaction vs Department): Chi2 = {chi2:.4f}, p-value = {p_chi2:.4f}")

from scipy.stats import pearsonr
r, p = pearsonr(df['education_years'], df['income'])
print(f"Pearson correlation (Education vs Income): r = {r:.4f}, p-value = {p:.4f}")

print("\n" + "="*50)
print("EDA SUMMARY INSIGHTS")
print("="*50)
print(f"1. Average income: ${df['income'].mean():,.0f}")
print(f"2. Income range: ${df['income'].min():,.0f} - ${df['income'].max():,.0f}")
print(f"3. Strongest correlation with income: {correlation_matrix['income'].abs().sort_values(ascending=False).index[1]}")
print(f"4. Most common satisfaction level: {df['satisfaction'].mode().iloc[0]}")
print(f"5. Department with highest average income: {df.groupby('department')['income'].mean().idxmax()}")

# Outlier detection
def detect_outliers_iqr(data, column):
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    outliers = data[(data[column] < lower) | (data[column] > upper)]
    return len(outliers)

print(f"\nOutlier Analysis (using IQR method):")
for col in numerical_cols:
    n_outliers = detect_outliers_iqr(df, col)
    print(f"- {col}: {n_outliers} outliers ({n_outliers/len(df)*100:.1f}%)")