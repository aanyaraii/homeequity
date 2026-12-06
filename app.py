# -*- coding: utf-8 -*-

"""
BUS 458: Analytics - From Data to Decisions
Streamlit Loan Approval Prediction Dashboard
"""

import streamlit as st
import pickle
import pandas as pd
import sklearn

# ---------------------------------------------------------
# 1. PAGE CONFIGURATION & MODEL LOADING
# ---------------------------------------------------------
st.set_page_config(
    page_title="Loan Approval Dashboard",
    page_icon="🏦",
    layout="wide"
)

@st.cache_resource
def load_model():
    with open("my_model.pkl", "rb") as file:
        return pickle.load(file)

bundle = load_model()

model = bundle["model"]
scaler = bundle["scaler"]
model_columns = bundle["feature_columns"]
numeric_features = bundle["numeric_features"]
raw_feature_columns = bundle["raw_feature_columns"]
imputation_values = bundle.get("imputation_values", {})

st.title("Loan Approval Prediction Dashboard")
st.write("BUS 458 Interactive Decision Tool")
st.divider()

# ---------------------------------------------------------
# 2. INPUT FORM
# ---------------------------------------------------------
st.subheader("Applicant Financial Profile")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("##### Loan Information")

    requested_amount = st.number_input(
        "Requested Loan Amount ($)",
        min_value=0.0,
        value=10000.0,
        step=500.0
    )

    reason = st.selectbox(
        "Reason for Loan",
        ["Debt Consolidation", "Home Improvement", "Other"]
    )

    employment_status = st.selectbox(
        "Employment Status",
        ["Employed", "Self-Employed", "Unemployed", "Other"]
    )

with col2:
    st.markdown("##### Income & Housing")

    monthly_income = st.number_input(
        "Monthly Gross Income ($)",
        min_value=0.0,
        value=5000.0,
        step=250.0
    )

    housing_payment = st.number_input(
        "Monthly Housing Payment ($)",
        min_value=0.0,
        value=1200.0,
        step=100.0
    )

    employment_sector = st.selectbox(
        "Employment Sector",
        ["Private", "Public", "Self-Employed", "Other"]
    )

with col3:
    st.markdown("##### Credit & Financial History")

    fico_score = st.number_input(
        "FICO Score",
        min_value=300,
        max_value=850,
        value=680,
        step=1
    )

    bankruptcy = st.selectbox(
        "Ever Bankrupt or Foreclosed?",
        ["No", "Yes"]
    )

    lender = st.selectbox(
        "Lender",
        ["A", "B", "C"]
    )

# ---------------------------------------------------------
# 3. DATA PREPROCESSING
# ---------------------------------------------------------
input_data = pd.DataFrame({
    "Reason": [reason],
    "Requested_Loan_Amount": [requested_amount],
    "FICO_score": [fico_score],
    "Employment_Status": [employment_status],
    "Employment_Sector": [employment_sector],
    "Monthly_Gross_Income": [monthly_income],
    "Monthly_Housing_Payment": [housing_payment],
    "Ever_Bankrupt_or_Foreclose": [bankruptcy],
    "Lender": [lender]
})

# Ensure the form contains the expected original predictors
input_data = input_data.reindex(columns=raw_feature_columns)

# Apply saved training imputation values, if available
if imputation_values:
    input_data = input_data.fillna(imputation_values)

# Encode categorical variables using the training approach
input_data_encoded = pd.get_dummies(
    input_data,
    drop_first=True,
    dtype=int
)

# Match the exact columns and order used during training
input_data_encoded = input_data_encoded.reindex(
    columns=model_columns,
    fill_value=0
)

# Apply the saved scaler
input_data_encoded[numeric_features] = scaler.transform(
    input_data_encoded[numeric_features]
)

# ---------------------------------------------------------
# 4. PREDICTION & RESULTS
# ---------------------------------------------------------
st.divider()

if st.button(
    "Evaluate Loan Application",
    type="primary",
    use_container_width=True
):
    try:
        prediction = model.predict(input_data_encoded)[0]
        probabilities = model.predict_proba(input_data_encoded)[0]

        # Locate the probability associated with the Approved class
        approved_index = list(model.classes_).index(1)
        approval_probability = probabilities[approved_index]

        st.subheader("Prediction Results")

        if prediction == 1:
            st.success("Prediction: Loan Approved")
        else:
            st.error("Prediction: Loan Not Approved")

        st.metric(
            "Estimated Approval Probability",
            f"{approval_probability * 100:.1f}%"
        )

        st.caption(
            "This is a machine learning estimate, not a guarantee "
            "of an actual lender's decision."
        )

    except Exception as e:
        st.error(f"Prediction error: {e}")
