import streamlit as st
import pandas as pd
import joblib
import base64
import os

st.set_page_config(page_title="Loan Eligibility Analyzer", layout="wide")

def set_bg(main_bg):
    if os.path.exists(main_bg):
        with open(main_bg, "rb") as f:
            encoded = base64.b64encode(f.read()).decode()
        st.markdown(f"""<style>.stApp {{background: url(data:image/jpg;base64,{encoded}); background-size: cover;}}</style>""", unsafe_allow_allow_html=True)

set_bg("Loan-Prediction/image/background_6.jpg")

pages = ["Introduction", "Predict Eligibility"]
option = st.sidebar.selectbox("Menu", pages)

if option == "Introduction":
    st.title("Loan Eligibility Analyzer 🏦")
    data_path = "Loan-Prediction/Data/credit_risk_cleaned.csv"
    if os.path.exists(data_path):
        st.dataframe(pd.read_csv(data_path).head())

else:
    st.header("Check Loan Eligibility")
    c1, c2 = st.columns(2)
    with c1:
        age = st.slider("Age", 20, 85, 25)
        income = st.number_input("Annual Income", 1000, 1000000, 50000)
        emp = st.number_input("Work Experience", 0, 50, 2)
        ho = st.selectbox("Ownership", ["RENT", "OWN", "MORTGAGE", "OTHER"])
        intent = st.selectbox("Intent", ['EDUCATION', 'MEDICAL', 'VENTURE', 'PERSONAL', 'DEBTCONSOLIDATION', 'HOMEIMPROVEMENT'])
    with c2:
        grade = st.selectbox("Grade", ['A', 'B', 'C', 'D', 'E', 'F', 'G'])
        amt = st.number_input("Amount", 100, 500000, 5000)
        rate = st.number_input("Rate", 1.0, 25.0, 11.0)
        hist = st.slider("Credit History", 0, 40, 5)
        def_h = st.selectbox("Default?", ["N", "Y"])

    if st.button("Predict"):
        model_path = "Loan-Prediction/Model/best_pipeline.pkl"
        if os.path.exists(model_path):
            pipe = joblib.load(model_path)
            input_df = pd.DataFrame([[age, income, emp, amt, rate, round(amt/income, 2), hist, ho, intent, grade, def_h]], 
                                    columns=['person_age', 'person_income', 'person_emp_length', 'loan_amnt', 'loan_int_rate', 'loan_percent_income', 'cb_person_cred_hist_length', 'person_home_ownership', 'loan_intent', 'loan_grade', 'cb_person_default_on_file'])
            
            res = pipe.predict(input_df)[0]
            if res == 1:
                st.error("RISK OF DEFAULT")
                img = "Loan-Prediction/image/Not_approve.png"
            else:
                st.success("ELIGIBLE")
                img = "Loan-Prediction/image/approved.png"
            
            if os.path.exists(img):
                st.image(img, width=300)
        else:
            st.error("Model file not found.")