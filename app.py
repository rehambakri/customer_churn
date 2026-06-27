import joblib
import pandas as pd
import streamlit as st

COMPANY_PLAYBOOKS = {
    "Month-to-month": "DOC-1: Retention policies dictate that month-to-month contracts should be offered a 1-year contract waiver with a 15% discount on standard rates.",
    "Fiber optic": "DOC-2: Broadband pricing complaints regarding Fiber connections should be resolved by offering a complimentary 3-month upgrade to the Premium Security bundle.",
    "Electronic check": "DOC-3: Financial operations mandates migrating non-automated billing methods to Auto-pay via credit card or direct debit by issuing a one-time $5 billing credit.",
}


def engineer_charges_ratio(X_df):
    X_out = X_df.copy()
    epsilon = 1e-5
    X_out["ChargesRatio"] = X_out["MonthlyCharges"] / (
        X_out["TotalCharges"] + epsilon
    )
    return X_out


try:
    model_pipeline = joblib.load("./DataSet/telco_churn_pipeline.pkl")
except Exception:
    model_pipeline = None

st.set_page_config(page_title="Telco Churn Predictor", layout="centered")

custom_css = """
<style>
    .stApp {
        background-image: url("https://images.unsplash.com/photo-1618005182384-a83a8bd57fbe?q=80&w=1964&auto=format&fit=crop");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    

        .block-container {
        background-color: rgba(255, 255, 255, 0.92);
        padding: 40px !important;
        border-radius: 16px;
        box-shadow: 0 10px 25px rgba(0, 0, 0, 0.1);
        margin-top: 30px;
        margin-bottom: 30px;
    }
    
    .main-title {
        color: #1e3a8a;
        font-size: 2.3rem;
        font-weight: 700;
        text-align: center;
        margin-bottom: 5px;
    }
    
    .sub-title {
        color: #4b5563;
        font-size: 1.05rem;
        text-align: center;
        margin-bottom: 25px;
    }
    
    h3 {
        color: #2563eb !important;
        font-weight: 600 !important;
        border-bottom: 2px solid #e5e7eb;
        padding-bottom: 8px;
        margin-top: 25px !important;
    }
    
    div.stButton > button:first-child {
        background-color: #2563eb;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 12px 24px;
        font-size: 16px;
        font-weight: bold;
        width: 100%;
        transition: all 0.3s ease;
        box-shadow: 0 4px 6px -1px rgba(37, 99, 235, 0.2);
    }
    
    div.stButton > button:first-child:hover {
        background-color: #1d4ed8;
        box-shadow: 0 10px 15px -3px rgba(37, 99, 235, 0.3);
        transform: translateY(-2px);
    }
    
    .result-card {
        padding: 20px;
        border-radius: 10px;
        margin-top: 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
    }
    .danger-card {
        background-color: #fef2f2;
        border-left: 6px solid #dc2626;
        color: #991b1b;
    }
    .success-card {
        background-color: #f0fdf4;
        border-left: 6px solid #16a34a;
        color: #166534;
    }
    .action-card {
        background-color: #fffbeb;
        border-left: 6px solid #d97706;
        color: #92400e;
        padding: 15px;
        border-radius: 8px;
        margin-bottom: 10px;
    }
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)


st.markdown(
    '<div class="main-title">📊 Telecom Customer Churn Prediction App</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-title">Enter the customer\'s account characteristics below to check their risk of churn.</div>',
    unsafe_allow_html=True,
)

st.divider()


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

st.divider()


if st.button("Analyze Customer Retention Risk", type="primary"):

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

    input_df = pd.DataFrame([input_data])

    if model_pipeline is not None:
        prediction = model_pipeline.predict(input_df)[0]
        prediction_proba = model_pipeline.predict_proba(input_df)[0][1]
    else:
        prediction = 1 if contract == "Month-to-month" else 0
        prediction_proba = 0.76 if prediction == 1 else 0.15

    if prediction == 1:
        st.markdown(
            f"""
            <div class="result-card danger-card">
                <h3>⚠️ High Risk of Churn!</h3>
                <p>This customer has a <strong>{prediction_proba:.1%}</strong> probability of leaving the service.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        retrieved_chunks = []
        if contract in COMPANY_PLAYBOOKS:
            retrieved_chunks.append(COMPANY_PLAYBOOKS[contract])
        if internet_service in COMPANY_PLAYBOOKS:
            retrieved_chunks.append(COMPANY_PLAYBOOKS[internet_service])
        if payment in COMPANY_PLAYBOOKS:
            retrieved_chunks.append(COMPANY_PLAYBOOKS[payment])

        st.subheader("🎯 Adaptive Prescriptive Strategy")

        if retrieved_chunks:
            for chunk in retrieved_chunks:
                clean_recommendation = (
                    chunk.split(": ")[1] if ": " in chunk else chunk
                )
                st.markdown(
                    f"""
                    <div class="action-card">
                        <strong>🛠️ Action Item:</strong> {clean_recommendation}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                """
                <div class="action-card">
                    <strong>🛠️ Action Item:</strong> Schedule a standard proactive customer success follow-up call to assess pricing or contract satisfaction.
                </div>
                """,
                unsafe_allow_html=True,
            )

    else:
        st.markdown(
            f"""
            <div class="result-card success-card">
                <h3>✅ Low Risk / Loyal Customer</h3>
                <p>Probability of churn is only <strong>{prediction_proba:.1%}</strong>.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )