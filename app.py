import joblib
import pandas as pd
import streamlit as st

THRESHOLD = 0.15   # chosen with assumed costs: 500 per lost customer, 100 per unneeded offer

st.title("Customer Churn Predictor")
st.write("Enter a customer's details to see how likely they are to leave.")


@st.cache_resource          # load the model once, not on every click
def load_model():
    return joblib.load("churn_model.joblib")


model = load_model()

# ---------- 1. Inputs ----------
left, right = st.columns(2)

with left:
    st.subheader("Customer")
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior citizen", ["No", "Yes"])
    partner = st.selectbox("Has a partner", ["No", "Yes"])
    dependents = st.selectbox("Has dependents", ["No", "Yes"])

    st.subheader("Account")
    tenure = st.slider("Months as a customer", 0, 72, 6)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    payment = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                                              "Bank transfer (automatic)", "Credit card (automatic)"])
    paperless = st.selectbox("Paperless billing", ["Yes", "No"])
    monthly = st.number_input("Monthly charges", 18.0, 120.0, 80.0)

with right:
    st.subheader("Services")
    phone = st.selectbox("Phone service", ["Yes", "No"])
    if phone == "Yes":
        lines = st.selectbox("Multiple lines", ["No", "Yes"])
    else:
        lines = "No phone service"

    internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
    extras = {}
    for column, label in [("OnlineSecurity", "Online security"), ("OnlineBackup", "Online backup"),
                          ("DeviceProtection", "Device protection"), ("TechSupport", "Tech support"),
                          ("StreamingTV", "Streaming TV"), ("StreamingMovies", "Streaming movies")]:
        if internet == "No":
            extras[column] = "No internet service"
        else:
            extras[column] = st.selectbox(label, ["No", "Yes"])

# ---------- 2. One-row table with the same columns as the training data ----------
customer = pd.DataFrame([{
    "gender": gender,
    "SeniorCitizen": 1 if senior == "Yes" else 0,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone,
    "MultipleLines": lines,
    "InternetService": internet,
    **extras,
    "Contract": contract,
    "PaperlessBilling": paperless,
    "PaymentMethod": payment,
    "MonthlyCharges": monthly,
    "TotalCharges": tenure * monthly,      # an estimate
}])

# ---------- 3. Prediction ----------
if st.button("Predict"):
    risk = model.predict_proba(customer)[0, 1]
    st.metric("Risk of leaving", f"{risk:.0%}")
    if risk >= THRESHOLD:
        st.warning("At or above the 15% threshold: send a retention offer.")
    else:
        st.success("Below the 15% threshold: no offer needed.")
    st.caption("The threshold is based on assumed costs. Total charges are estimated as months x monthly charges.")
