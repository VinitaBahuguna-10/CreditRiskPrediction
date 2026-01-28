import numpy as np
import pandas as pd
import os
import warnings
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

# Points to the root file
df_cr = pd.read_csv("credit_risk_dataset.csv") 
df_cr.drop_duplicates(inplace=True)

df_cr["loan_int_rate"].fillna(df_cr["loan_int_rate"].mean(), inplace=True)
mean_emp_length_by_intent = df_cr.groupby('loan_intent')['person_emp_length'].transform('mean')
df_cr['person_emp_length'] = df_cr['person_emp_length'].fillna(mean_emp_length_by_intent).round(2)

df_cr = df_cr[df_cr['person_age'] <= 75]
df_cr = df_cr[df_cr['person_emp_length'] <= 40]
df_cr.reset_index(drop=True, inplace=True)

# Fixed path: Ensure this folder exists in your 'Loan-Prediction' subfolder
output_path = "credit_risk_cleaned.csv"
df_cr.to_csv(output_path, index=False)
print(f"Cleaned data saved to {output_path}")