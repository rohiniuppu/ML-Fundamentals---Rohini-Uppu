import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, PolynomialFeatures
from sklearn.feature_selection import SelectKBest, f_regression, RFE
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LassoCV
from sklearn.metrics import accuracy_score, mean_squared_error
import warnings
warnings.filterwarnings('ignore')
np.random.seed(42)
n_samples = 2000
data = {
    'age': np.random.normal(35, 12, n_samples),
    'income': np.random.normal(50000, 20000, n_samples),
    'education_years': np.random.normal(16, 4, n_samples),
    'experience': np.random.normal(10, 8, n_samples),
    'hours_worked': np.random.normal(40, 8, n_samples),
    'commute_distance': np.random.exponential(15, n_samples),
    'city': np.random.choice(['New York', 'San Francisco', 'Austin', 'Boston', 'Seattle'], n_samples),
    'department': np.random.choice(['IT', 'Finance', 'HR', 'Marketing', 'Operations'], n_samples),
    'employment_type': np.random.choice(['Full-time', 'Part-time', 'Contract'], n_samples)
}

data['age'] = np.clip(data['age'], 22, 65)
data['income'] = np.clip(data['income'], 25000, 150000)
data['education_years'] = np.clip(data['education_years'], 12, 25).astype(int)
data['experience'] = np.clip(data['experience'], 0, 40)
data['hours_worked'] = np.clip(data['hours_worked'], 20, 60)
data['commute_distance'] = np.clip(data['commute_distance'], 1, 50)

df = pd.DataFrame(data)

satisfaction_score = (
    0.3 * (df['income'] - df['income'].min()) / (df['income'].max() - df['income'].min()) +
    0.2 * (1 - (df['commute_distance'] - df['commute_distance'].min()) / (df['commute_distance'].max() - df['commute_distance'].min())) +
    0.2 * (1 - abs(df['hours_worked'] - 40) / 20) +
    0.1 * (df['education_years'] - df['education_years'].min()) / (df['education_years'].max() - df['education_years'].min()) +
    0.2 * np.random.random(n_samples)
)

df['satisfaction'] = pd.cut(satisfaction_score, bins=3, labels=['Low', 'Medium', 'High'])
df['satisfaction_score'] = satisfaction_score

print("Dataset created:", df.shape)

# STEP 1: BASIC FEATURE ENGINEERING
df['income_per_hour'] = df['income'] / (df['hours_worked'] * 52)
df['experience_ratio'] = df['experience'] / df['age']
df['education_premium'] = df['income'] / df['education_years']
df['age_groups'] = pd.cut(df['age'], bins=[0, 30, 40, 50, 65], labels=['Young', 'Mid-Career', 'Experienced', 'Senior'])
df['income_quartile'] = pd.qcut(df['income'], q=4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
df['age_experience_interaction'] = df['age'] * df['experience']
df['education_income_interaction'] = df['education_years'] * df['income'] / 1000
df['high_earner'] = (df['income'] > df['income'].median()).astype(int)
df['long_commute'] = (df['commute_distance'] > df['commute_distance'].quantile(0.75)).astype(int)
df['overtime_worker'] = (df['hours_worked'] > 45).astype(int)

def categorize_experience(exp):
    if exp < 2:
        return 'Entry'
    elif exp < 5:
        return 'Junior'
    elif exp < 10:
        return 'Mid'
    else:
        return 'Senior'

df['experience_level'] = df['experience'].apply(categorize_experience)

# STEP 2: ADVANCED FEATURE ENGINEERING
poly = PolynomialFeatures(degree=2, include_bias=False, interaction_only=True)
poly_features = poly.fit_transform(df[['age', 'income', 'education_years', 'experience']])
poly_feature_names = poly.get_feature_names_out(['age', 'income', 'education_years', 'experience'])
poly_df = pd.DataFrame(poly_features, columns=poly_feature_names)

for i, feature in enumerate(poly_df.columns[:5]):
    df[f'interaction_{i+1}'] = poly_df[feature].values

df['income_bins'] = pd.cut(df['income'], bins=5, labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])
df['age_bins'] = pd.cut(df['age'], bins=4, labels=['Young', 'Adult', 'Middle', 'Senior'])
df['log_income'] = np.log(df['income'])
df['log_commute'] = np.log(df['commute_distance'] + 1)

df = df.sort_values('income').reset_index(drop=True)
df['income_rolling_mean_5'] = df['income'].rolling(window=5, min_periods=1).mean()
df['income_rolling_std_5'] = df['income'].rolling(window=5, min_periods=1).std().fillna(0)

# STEP 3: ENCODING
ordinal_features = ['age_groups', 'income_quartile', 'experience_level', 'income_bins', 'age_bins']
label_encoders = {}
for feature in ordinal_features:
    le = LabelEncoder()
    df[f'{feature}_encoded'] = le.fit_transform(df[feature].astype(str))
    label_encoders[feature] = le

nominal_features = ['city', 'department', 'employment_type']
df_encoded = pd.get_dummies(df, columns=nominal_features, prefix=nominal_features)

# STEP 4: SCALING
numerical_features = df_encoded.select_dtypes(include=[np.number]).columns.tolist()
numerical_features = [col for col in numerical_features if 'satisfaction' not in col]

X = df_encoded[numerical_features]
y_classification = df_encoded['satisfaction']
y_regression = df_encoded['satisfaction_score']

X_train, X_test, y_train_class, y_test_class = train_test_split(
    X, y_classification, test_size=0.2, random_state=42, stratify=y_classification
)
_, _, y_train_reg, y_test_reg = train_test_split(
    X, y_regression, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)

print("Feature scaling completed!")

# STEP 5: FEATURE SELECTION (example: F-test)
selector_f = SelectKBest(score_func=f_regression, k=15)
X_train_selected_f = selector_f.fit_transform(X_train_scaled, y_train_reg)

print("Top features by F-regression test:")
print(pd.DataFrame({
    'feature': X_train_scaled.columns,
    'score': selector_f.scores_,
    'selected': selector_f.get_support()
}).sort_values('score', ascending=False).head(10))
