import joblib
import pandas as pd
import streamlit as st

COMPANY_PLAYBOOKS = {
    "Month-to-month": "DOC-1: Retention policies dictate that month-to-month contracts should be offered a 1-year contract waiver with a 15% discount on standard rates.",
    "Fiber optic": "DOC-2: Broadband pricing complaints regarding Fiber connections should be resolved by offering a complimentary 3-month upgrade to the Premium Security bundle.",
    "Electronic check": "DOC-3: Financial operations mandates migrating non-automated billing methods to Auto-pay via credit card or direct debit by issuing a one-time $5 billing credit.",
}

def engineer_charges_ratio(X_df):
    """Creates a ratio feature of MonthlyCharges relative to TotalCharges.

    Handles potential division-by-zero safely by adding a small epsilon.
    """
    X_out = X_df.copy()
    epsilon = 1e-5
    X_out["ChargesRatio"] = X_out["MonthlyCharges"] / (
        X_out["TotalCharges"] + epsilon
    )
    return X_out


# 1. Load the exported pipeline artifact
model_pipeline = joblib.load("./DataSet/telco_churn_pipeline.pkl")

# 2. Set up the Web App Title and Layout
st.set_page_config(page_title="Telco Churn Predictor", layout="centered")
st.title(" Telecom Customer Churn Prediction App")
st.write(
    "Enter the customer's account characteristics below to check their risk of churn."
)

st.divider()

# 3. Create Form Fields for ONLY the 9 critical columns
st.subheader("Customer Services & Settings")

col1, col2 = st.columns(2)

with col1:
    internet_service = st.selectbox(
        "Internet Service Provider", ["DSL", "Fiber optic", "No"]
    )
    online_security = st.selectbox(
        "Online Security?", ["No", "Yes", "No internet service"]
    )
    tech_support = st.selectbox(
        "Tech Support?", ["No", "Yes", "No internet service"]
    )

with col2:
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

st.divider()
st.subheader("Account & Financial Contract Metrics")

col3, col4 = st.columns(2)

with col3:
    tenure = st.number_input(
        "Tenure (Months customer has stayed)",
        min_value=0,
        max_value=100,
        value=1,
    )

with col4:
    monthly_charges = st.number_input(
        "Monthly Charges ($)", min_value=0.0, max_value=200.0, value=50.0
    )
    total_charges = st.number_input(
        "Total Charges ($)", min_value=0.0, max_value=10000.0, value=50.0
    )

# 4. Predict Button Logic
# 4. Predict Button Logic
st.divider()
if st.button("Analyze Customer Retention Risk", type="primary"):

    # 1. Build the input dictionary using exactly the 9 trained parameters
    input_data = {
        "tenure": int(tenure),
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "TechSupport": tech_support,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": float(monthly_charges),
        "TotalCharges": float(total_charges),
    }

    # 2. Convert to DataFrame row
    input_df = pd.DataFrame([input_data])

    # 3. Run predictions
    prediction = model_pipeline.predict(input_df)[0]
    prediction_proba = model_pipeline.predict_proba(input_df)[0][1]

    # Display results visually
    if prediction == 1:
        st.error(
            f" **High Risk of Churn!** This customer has a **{prediction_proba:.1%}** probability of leaving the service."
        )

        # --- SIMULATED RAG: Document Retrieval Step ---
        retrieved_chunks = []
        if contract in COMPANY_PLAYBOOKS:
            retrieved_chunks.append(COMPANY_PLAYBOOKS[contract])
        if internet_service in COMPANY_PLAYBOOKS:
            retrieved_chunks.append(COMPANY_PLAYBOOKS[internet_service])
        if payment in COMPANY_PLAYBOOKS:
            retrieved_chunks.append(COMPANY_PLAYBOOKS[payment])


        # --- DYNAMIC PRESCRIPTIVE STRATEGY ---
        st.subheader(" Adaptive Prescriptive Strategy")

        # Now, the recommendations are directly tied to what was retrieved!
        if retrieved_chunks:
            for chunk in retrieved_chunks:
                # Clean up the document ID string for display if needed
                clean_recommendation = chunk.split(": ")[1] if ": " in chunk else chunk
                st.warning(f" **Action Item:** {clean_recommendation}")
        else:
            # Fallback baseline recommendation if no special rules hit
            st.warning(
                " **Action Item:** Schedule a standard proactive customer success follow-up call to assess pricing or contract satisfaction."
            )

    else:
        st.success(
            f" **Low Risk/Loyal Customer.** Probability of churn is only **{prediction_proba:.1%}**."
        )