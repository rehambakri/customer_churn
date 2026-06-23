import joblib
import pandas as pd
import streamlit as st

# 1. Load the exported pipeline artifact
model_pipeline = joblib.load("telco_churn_pipeline.pkl")

# 2. Set up the Web App Title and Layout
st.set_page_config(page_title="Telco Churn Predictor", layout="centered")
st.title(" Telecom Customer Churn Prediction App")
st.write(
    "Enter the customer's account characteristics below to check their risk of churn."
)

st.divider()

# 3. Create Form Fields matching your dataset's columns exactly
st.subheader("Customer Demographics & Services")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior = st.selectbox("Senior Citizen?", ["No", "Yes"])
    partner = st.selectbox("Has Partner?", ["Yes", "No"])
    dependents = st.selectbox("Has Dependents?", ["No", "Yes"])
    phone_service = st.selectbox("Phone Service?", ["Yes", "No"])
    multiple_lines = st.selectbox(
        "Multiple Lines?", ["No phone service", "No", "Yes"]
    )

with col2:
    internet_service = st.selectbox(
        "Internet Service Provider", ["DSL", "Fiber optic", "No"]
    )
    online_security = st.selectbox(
        "Online Security?", ["No", "Yes", "No internet service"]
    )
    online_backup = st.selectbox(
        "Online Backup?", ["Yes", "No", "No internet service"]
    )
    device_protection = st.selectbox(
        "Device Protection?", ["No", "Yes", "No internet service"]
    )
    tech_support = st.selectbox(
        "Tech Support?", ["No", "Yes", "No internet service"]
    )
    streaming_tv = st.selectbox(
        "Streaming TV?", ["No", "Yes", "No internet service"]
    )
    streaming_movies = st.selectbox(
        "Streaming Movies?", ["No", "Yes", "No internet service"]
    )

st.divider()
st.subheader("Account & Financial Contract Metrics")

col3, col4 = st.columns(2)

with col3:
    contract = st.selectbox(
        "Contract Type", ["Month-to-month", "One year", "Two year"]
    )
    paperless = st.selectbox("Paperless Billing?", ["Yes", "No"])
    payment = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
    )

with col4:
    tenure = st.number_input(
        "Tenure (Months customer has stayed)",
        min_value=0,
        max_value=100,
        value=1,
    )
    monthly_charges = st.number_input(
        "Monthly Charges ($)", min_value=0.0, max_value=200.0, value=50.0
    )
    total_charges = st.number_input(
        "Total Charges ($)", min_value=0.0, max_value=10000.0, value=50.0
    )

# 4. Predict Button Logic
st.divider()
if st.button("Analyze Customer Retention Risk", type="primary"):
    # Map visual selections to match the preprocessed structural types
    senior_int = 1 if senior == "Yes" else 0

    # Build input dictionary exactly matching original X columns
    input_data = {
        "gender": gender,
        "SeniorCitizen": senior_int,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": int(tenure),
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": float(monthly_charges),
        "TotalCharges": float(total_charges),
    }

    # Convert single dictionary directly to DataFrame row
    input_df = pd.DataFrame([input_data])

    # Run predictions through the saved pipeline object
    prediction = model_pipeline.predict(input_df)[0]
    prediction_proba = model_pipeline.predict_proba(input_df)[0][1]

    # Display results visually
    if prediction == 1:
        st.error(
            f"🚨 **High Risk of Churn!** This customer has a **{prediction_proba:.1%}** probability of leaving the service."
        )
        st.warning(
            "Recommendation: Offer a long-term contract incentive or a billing discount immediately."
        )
    else:
        st.success(
            f"✅ **Low Risk/Loyal Customer.** Probability of churn is only **{prediction_proba:.1%}**."
        )