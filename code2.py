import numpy as np
import pandas as pd
data = {
    'Name': ['Rohini', 'Bhanu', 'Lactu', 'Subbu', 'Uma'],
    'Age': [19,21,17,50,40],
    'Salary': [50000, 60000, 70000, 55000, 65000],
}
df = pd.DataFrame(data)
numpy_array = df[['Age', 'Salary']].values
print("NumPy array from DataFrame:\n", numpy_array)
df['Age_normalized'] = (df['Age'] - df['Age'].mean()) / df['Age'].std()
df['Salary_log'] = np.log(df['Salary'])
print("DataFrame with NumPy transformations:\n", df[['Name', 'Age', 'Age_normalized', 'Salary_log']])
correlation_matrix = np.corrcoef(df['Age'], df['Salary'])
print("Correlation between Age and Salary:\n", correlation_matrix)