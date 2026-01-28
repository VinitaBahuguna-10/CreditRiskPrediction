import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

df = pd.read_csv("credit_risk_cleaned.csv")

cols = ['person_age', 'person_income', 'person_emp_length', 'loan_amnt', 
        'loan_int_rate', 'loan_percent_income', 'cb_person_cred_hist_length',
        'person_home_ownership', 'loan_intent', 'loan_grade', 'cb_person_default_on_file']

X = df[cols]
y = df['loan_status']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=12, stratify=y)

preprocessor = ColumnTransformer(transformers=[
    ("num", StandardScaler(), ['person_age', 'person_income', 'person_emp_length', 'loan_amnt', 'loan_int_rate', 'loan_percent_income', 'cb_person_cred_hist_length']),
    ("cat_ohe", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), ['person_home_ownership', 'loan_intent', 'loan_grade']),
    ("cat_ord", OrdinalEncoder(), ['cb_person_default_on_file'])
])

model = XGBClassifier(
    base_score=0.2, booster="gbtree", colsample_bytree=0.5, 
    learning_rate=0.1, max_depth=18, n_estimators=500, 
    gamma=1, reg_alpha=1, reg_lambda=1, random_state=15
)

pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
pipe.fit(X_train, y_train)

if not os.path.exists('Loan-Prediction/Model'):
    os.makedirs('Loan-Prediction/Model')

joblib.dump(pipe, "Loan-Prediction/Model/best_pipeline.pkl")
print("Model saved to Loan-Prediction/Model/best_pipeline.pkl")