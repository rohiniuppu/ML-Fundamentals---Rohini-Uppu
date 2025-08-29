import numpy as np
import pandas as pd

data = {
'Name': ['rukku', 'Bhanu', 'Chall', 'uma', 'subbu'],
'Age': [25, 30, 35, 28, 32],
'Salary': [50000, 60000, 70000, 55000, 65000],
'Department': ['HR', 'IT', 'Finance', 'HR', 'IT']
}
df = pd.DataFrame(data)
print("DataFrame:\n", df)
print("DataFrame info:")
print(df.info())
print("\nBasic statistics:")
print(df.describe())
print("Names only:\n", df['Name'])
print("Employees older than 30:\n", df[df['Age'] > 30])
print("IT department employees:\n", df[df['Department'] == 'IT'])
df['Bonus'] = df['Salary'] * 0.1 # Add new column
df_sorted = df.sort_values('Salary', ascending=False)
print("DataFrame with bonus column:\n", df_sorted)
dept_summary = df.groupby('Department').agg({
'Age': 'mean',
'Salary': ['mean', 'max', 'min']
})
print("Department summary:\n", dept_summary)
df_with_missing = df.copy()
df_with_missing.loc[2, 'Age'] = np.nan
print("Data with missing values:\n", df_with_missing)
print("After filling missing values:\n", df_with_missing.fillna(df_with_missing.mean(numeric_only=True)))
df_with_duplicates = pd.concat([df, df.iloc[:2]], ignore_index=True)
print("Data with duplicates:\n", df_with_duplicates)
print("After removing duplicates:\n", df_with_duplicates.drop_duplicates())