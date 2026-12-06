# -*- coding: utf-8 -*-

"""
BUS 458 Final — Loan Approval Predictor (Streamlit app)
Loads the trained Decision Tree saved as my_model.pkl and scores one applicant.
Every preprocessing step done in training (dummy encoding, column order) is replayed here.
"""
import pickle

import pandas as pd
import streamlit as st

# ---------------------------------------------------------
# Page setup
# ---------------------------------------------------------
st.set_page_config(
    page_title="Loan Approval Dashboard",
    page_icon="💲",
    layout="wide"
)

@st.cache_resource
def load_model():
    with open("my_model.pkl", "rb") as file:
        return pickle.load(file)


model = load_model()

# The exact columns (and order) the model was trained on.
# sklearn stores them on the model when it is fit on a DataFrame.
FEATURE_COLUMNS = list(model.feature_names_in_)

PAYOUTS = {"A": 250, "B": 350, "C": 150}
CUTOFF = 0.15  # lowered cutoff chosen in the notebook (F1/ROC analysis); 0.5 misses most approvals

# ---------------------------------------------------------
# Header
# ---------------------------------------------------------
st.title("Loan Approval Dashboard 💲")
st.write("BUS 458 Interactive Decision Tool by Aanya Rai and Ushma Pathak")
st.markdown(
    "Enter an applicant's information to estimate their chance of loan approval "
    "and see which lending partner is expected to pay out the most."
)
st.divider()

# ---------------------------------------------------------
# Input form — sidebar inputs (results get the whole main page)
# ---------------------------------------------------------
# ---------------------------------------------------------
# Input form — sidebar with sliders, toggles and buttons
# ---------------------------------------------------------
with st.sidebar:
    st.header("📝 Applicant Details")

    st.markdown("**💳 Credit**")
    fico = st.slider("FICO score", min_value=300, max_value=850, value=650, step=5)
    bankrupt_on = st.toggle("Ever bankrupt or foreclosed?")
    bankrupt = "Yes" if bankrupt_on else "No"
    lender = st.segmented_control("Lender", ["A", "B", "C"], default="A") or "A"

    st.markdown("**🏠 Loan & Housing**")
    reason = st.pills(
        "Reason for loan",
        ["cover_an_unexpected_cost", "credit_card_refinancing", "debt_conslidation",
         "home_improvement", "major_purchase", "other"],
        default="debt_conslidation",
        format_func=lambda s: s.replace("_", " ").replace("conslidation", "consolidation").title(),
    ) or "debt_conslidation"
    requested = st.slider("Requested loan amount ($)", min_value=5000, max_value=125000,
                          value=40000, step=1000, format="$%d")
    housing = st.slider("Monthly housing payment ($)", min_value=300, max_value=3500,
                        value=1600, step=50, format="$%d")

    st.markdown("**💼 Employment & Income**")
    status = st.segmented_control(
        "Employment status", ["full_time", "part_time", "unemployed"], default="full_time",
        format_func=lambda s: s.replace("_", " ").title(),
    ) or "full_time"
    sector = st.selectbox(
        "Employment sector",
        ["communication_services", "consumer_discretionary", "consumer_staples", "energy",
         "financials", "health_care", "industrials", "information_technology",
         "materials", "real_estate", "utilities"],
        format_func=lambda s: s.replace("_", " ").title(),
    )
    income = st.slider("Monthly gross income ($)", min_value=0, max_value=20000,
                       value=5000, step=100, format="$%d")
    
# ---------------------------------------------------------
# Build a one-row DataFrame and encode it exactly like training
# ---------------------------------------------------------
def build_row(lender_choice):
    raw = pd.DataFrame([{
        "Reason": reason,
        "Requested_Loan_Amount": float(requested),
        "FICO_score": float(fico),
        "Employment_Status": status,
        "Employment_Sector": sector,
        "Monthly_Gross_Income": float(income),
        "Monthly_Housing_Payment": float(housing),
        "Ever_Bankrupt_or_Foreclose": 1 if bankrupt == "Yes" else 0,
        "Lender": lender_choice,
    }])
    # drop_first=False here: with only ONE row, drop_first=True would delete every category.
    # reindex then keeps only the model's columns, in the model's order (baseline levels drop out).
    encoded = pd.get_dummies(raw, dtype=int)
    return encoded.reindex(columns=FEATURE_COLUMNS, fill_value=0)


st.divider()

# ---------------------------------------------------------
# Score the applicant
# ---------------------------------------------------------
if st.button(" Evaluate Application", type="primary", width="stretch"):
    prob = model.predict_proba(build_row(lender))[0, 1]

    left, right = st.columns([1, 2])
    with left:
        st.metric("Approval probability", f"{prob:.0%}")
        if prob >= CUTOFF:
            st.success(f"Likely **APPROVED** by Lender {lender}")
        else:
            st.error(f"Likely **DENIED** by Lender {lender}")
        st.caption(f"Decision cutoff: {CUTOFF:.0%}")

    with right:
        # Lender routing: score the same applicant at A, B and C, then compare expected payout
        rows = []
        for l, bounty in PAYOUTS.items():
            p = model.predict_proba(build_row(l))[0, 1]
            rows.append({"Lender": l, "Payout ($)": bounty,
                         "Approval probability": p, "Expected payout ($)": p * bounty})
        routing = pd.DataFrame(rows).set_index("Lender")
        best = routing["Expected payout ($)"].idxmax()

        st.markdown(f"#### Recommended lender: **{best}**")
        st.dataframe(
            routing.style.format({"Approval probability": "{:.0%}", "Expected payout ($)": "${:.2f}",
                                  "Payout ($)": "${:.0f}"}),
            width="stretch",
        )
        st.caption("Expected payout = approval probability × lender payout.")

st.divider()
st.caption("BUS 458 Final Project · Decision Tree model (scikit-learn) · Built with Streamlit")
