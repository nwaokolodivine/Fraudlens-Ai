
import streamlit as st
import pandas as pd
import requests
import joblib

st.set_page_config(
    page_title="FraudLens AI",
    page_icon="🛡️",
    layout="wide"
)

API_URL = "http://127.0.0.1:8000/predict"

artifacts = joblib.load("fraudlens_artifacts.joblib")
model = artifacts["model"]

st.markdown("""
<style>
.stApp {
    background-color: #0b1120;
    color: white;
}
[data-testid="stMetric"] {
    background-color: #151f33;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #26354d;
}
</style>
""", unsafe_allow_html=True)

st.title("🛡️ FraudLens AI")
st.caption("Intelligent Transaction Fraud Detection & Risk Scoring Platform")

st.divider()

st.sidebar.title("FraudLens Control Panel")
st.sidebar.success("ML Model: Random Forest")
st.sidebar.write("Threshold:", round(artifacts["threshold"], 5))
st.sidebar.write("Features:", len(artifacts["feature_names"]))

# Model performance metrics
col1, col2, col3, col4 = st.columns(4

)

col1.metric("Precision", "97.18%")
col2.metric("Recall", "72.63%")
col3.metric("F1 Score", "83.13%")
col4.metric("PR-AUC", "0.8001")

st.divider()

# Transaction analyzer
st.header("🔎 Transaction Risk Analyzer")

@st.cache_data
def load_data():
    return pd.read_csv("creditcard.csv")

df = load_data()

sample_type = st.selectbox(
    "Choose a transaction sample",
    ["Fraudulent transaction", "Legitimate transaction"]
)

class_value = 1 if sample_type == "Fraudulent transaction" else 0

sample_pool = df[df["Class"] == class_value].drop("Class", axis=1)

sample_index = st.number_input(
    "Sample index",
    min_value=0,
    max_value=len(sample_pool) - 1,
    value=0,
    step=1
)

transaction = sample_pool.iloc[int(sample_index)].to_dict()

with st.expander("View transaction input features"):
    st.json(transaction)

if st.button("🚨 Analyze Transaction", type="primary"):
    try:
        response = requests.post(
            API_URL,
            json={"transaction": transaction},
            timeout=30
        )

        if response.status_code == 200:
            result = response.json()

            st.subheader("Prediction Results")

            a, b, c = st.columns(3)

            a.metric("Risk Score", f'{result["risk_score"]}/100')
            b.metric(
                "Fraud Probability",
                f'{result["fraud_probability"] * 100:.2f}%'
            )
            c.metric("Risk Level", result["risk_level"])

            if result["model_decision"] == "FRAUD":
                st.error("🚨 FRAUD DETECTED")
            else:
                st.success("✅ TRANSACTION CLASSIFIED AS LEGITIMATE")

            st.info(
                f'Recommended Action: **{result["recommended_action"]}**'
            )

            st.progress(min(result["risk_score"] / 100, 1.0))

        else:
            st.error(f"API Error: {response.status_code}")
            st.write(response.text)

    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to FraudLens API. Make sure FastAPI is running.")

    except Exception as e:
        st.error(f"Error: {e}")

st.divider()

# Feature importance
st.header("📊 Model Feature Importance")

importance_df = pd.DataFrame({
    "Feature": artifacts["feature_names"],
    "Importance": model.feature_importances_
}).sort_values("Importance", ascending=False).head(10)

st.bar_chart(
    importance_df.set_index("Feature")["Importance"],
    horizontal=True
)

st.divider()

st.caption(
    "FraudLens AI | Machine Learning Powered Transaction Risk Analysis"
)
