"""Bank Term Deposit Predictor - Team 8.

The app loads the fitted pipeline from model.joblib. Training is a separate,
one-time step; clicking Predict only runs inference.
"""
from __future__ import annotations

from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
FEATURES = [
    "age", "job", "marital", "education", "default", "balance", "housing",
    "loan", "contact", "day", "month", "campaign", "pdays", "previous",
    "poutcome", "prev_contacted",
]
JOBS = ["admin.", "blue-collar", "entrepreneur", "housemaid", "management",
        "retired", "self-employed", "services", "student", "technician",
        "unemployed", "unknown"]
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]

st.set_page_config(page_title="Bank Term Deposit Predictor | Team 8", page_icon="🏦", layout="wide")


@st.cache_resource(show_spinner="Loading saved model...")
def load_model():
    path = ROOT / "model.joblib"
    if not path.exists():
        raise FileNotFoundError("model.joblib is missing. Run train_model.py first.")
    model = joblib.load(path)
    if not hasattr(model, "predict"):
        raise TypeError("Saved object must be a fitted scikit-learn pipeline.")
    return model


@st.cache_data(show_spinner=False)
def get_metrics():
    path = ROOT / "model_metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


st.title("🏦 Bank Term Deposit Predictor")
st.write("Predict whether a client will subscribe to a term deposit based on customer details and previous marketing history.")
st.caption("Team 8 · UCI Bank Marketing · Educational demonstration · Binary classification")

try:
    model = load_model()
except Exception as exc:
    st.error("The saved model could not be loaded. Install requirements and run train_model.py.")
    st.code(f"{type(exc).__name__}: {exc}")
    st.stop()

metrics = get_metrics()
with st.sidebar:
    st.header("About the model")
    st.write("**Algorithm:** Decision Tree (depth 10, min 20 samples per leaf, balanced classes)")
    if metrics:
        st.metric("Held-out test F1 (subscriber class)", f"{metrics.get('f1_yes', 0):.4f}")
        st.metric("Test recall (subscriber class)", f"{metrics.get('recall_yes', 0):.1%}")
        st.metric("5-fold CV mean F1", f"{metrics.get('cv_mean_f1', 0):.4f}")
    st.caption("Predictions are estimates, not guarantees or financial advice.")

col_a, col_b = st.columns(2, gap="large")
with st.form("client_form"):
    with col_a:
        st.subheader("Customer details")
        age = st.number_input("Age (years)", min_value=18, max_value=100, value=40, step=1)
        job = st.selectbox("Job", JOBS, index=4)
        marital = st.selectbox("Marital status", ["married", "single", "divorced"])
        education = st.selectbox("Education", ["primary", "secondary", "tertiary", "unknown"], index=1)
        balance = st.number_input("Average annual balance (€)", min_value=-100000, max_value=1000000, value=1500, step=100)
        default = st.selectbox("Credit in default?", ["no", "yes"])
        housing = st.selectbox("Housing loan?", ["no", "yes"], index=1)
        loan = st.selectbox("Personal loan?", ["no", "yes"])
    with col_b:
        st.subheader("Campaign information")
        contact = st.selectbox("Contact method", ["cellular", "telephone", "unknown"])
        month = st.selectbox("Campaign month", MONTHS, index=4)
        day = st.number_input("Day of month", min_value=1, max_value=31, value=15, step=1)
        campaign = st.number_input("Contacts in current campaign", min_value=1, max_value=100, value=1, step=1)
        contacted = st.radio("Previously contacted in an earlier campaign?", ["No", "Yes"], horizontal=True)
        if contacted == "No":
            st.caption("Previous contact: none recorded (pdays = -1).")
            pdays, previous, poutcome = -1, 0, "unknown"
        else:
            pdays = st.number_input("Days since previous contact", min_value=1, max_value=1500, value=90, step=1)
            previous = st.number_input("Contacts in previous campaign", min_value=1, max_value=1000, value=2, step=1)
            poutcome = st.selectbox("Previous campaign outcome", ["failure", "other", "success", "unknown"], index=0)
        st.info("Current call duration is excluded, matching the training notebook.")
        st.write("**Prediction target:** term deposit subscription (Yes / No)")
    clicked = st.form_submit_button("Predict subscription", type="primary", use_container_width=True)

if clicked:
    row = pd.DataFrame([{
        "age": int(age), "job": job, "marital": marital, "education": education,
        "default": default, "balance": int(balance), "housing": housing, "loan": loan,
        "contact": contact, "day": int(day), "month": month, "campaign": int(campaign),
        "pdays": int(pdays), "previous": int(previous), "poutcome": poutcome,
        "prev_contacted": int(pdays != -1),
    }], columns=FEATURES)
    try:
        prediction = int(model.predict(row)[0])
        if prediction == 1:
            st.success("**Prediction: YES - The customer is predicted to subscribe.**")
        else:
            st.warning("**Prediction: NO - The customer is predicted not to subscribe.**")
        with st.expander("Input details used by the model"):
            st.dataframe(row.T.rename(columns={0: "Value"}), use_container_width=True)
    except Exception as exc:
        st.error(f"Prediction failed: {type(exc).__name__}: {exc}")

with st.expander("How this model was trained"):
    st.markdown("""
    - **Data:** 45,211 records from the UCI Bank Marketing `bank-full.csv` dataset.
    - **Target:** `y` = term deposit subscription (`yes` or `no`).
    - **Features:** 16 pre-outcome columns, including engineered `prev_contacted`; `duration` is excluded.
    - **Split:** stratified 80/20 split, `random_state=42`.
    - **Preprocessing:** StandardScaler for numeric features and OneHotEncoder (`drop='first'`) for categorical features inside a pipeline.
    - **Model:** DecisionTreeClassifier with `max_depth=10`, `min_samples_leaf=20`, `class_weight='balanced'`, `random_state=42`.
    - **Training:** performed once by `train_model.py`; the app loads `model.joblib` and does not retrain on prediction.
    """)
