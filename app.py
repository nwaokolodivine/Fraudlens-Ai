import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).parent

st.set_page_config(
    page_title="FraudLens AI",
    page_icon="🛡️",
    layout="wide"
)


@st.cache_resource
def load_artifacts():
    return joblib.load(BASE_DIR / "fraudlens_artifacts.joblib")


artifacts = load_artifacts()
model = artifacts["model"]
scaler = artifacts["scaler"]
threshold = artifacts["threshold"]
feature_names = artifacts["feature_names"]


def score_transaction(transaction: dict) -> dict:
    """Same scoring logic as the FastAPI /predict endpoint, run in-process."""
    input_df = pd.DataFrame([transaction], columns=feature_names)
    input_df[["Time", "Amount"]] = scaler.transform(input_df[["Time", "Amount"]])

    probability = float(model.predict_proba(input_df)[0, 1])
    risk_score = round(probability * 100, 2)

    if risk_score < 25:
        risk_level, action = "LOW", "Approve"
    elif risk_score < 50:
        risk_level, action = "MODERATE", "Monitor"
    elif risk_score < 75:
        risk_level, action = "HIGH", "Flag for review"
    else:
        risk_level, action = "CRITICAL", "Prioritize investigation"

    return {
        "fraud_probability": round(probability, 4),
        "risk_score": risk_score,
        "risk_level": risk_level,
        "model_decision": "FRAUD" if probability >= threshold else "LEGITIMATE",
        "recommended_action": action,
        "threshold": round(threshold, 5),
    }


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
st.sidebar.write("Threshold:", round(threshold, 5))
st.sidebar.write("Features:", len(feature_names))

# Model performance metrics
col1, col2, col3, col4 = st.columns(4)

col1.metric("Precision", "97.18%")
col2.metric("Recall", "72.63%")
col3.metric("F1 Score", "83.13%")
col4.metric("PR-AUC", "0.8001")

st.divider()

# Transaction analyzer
st.header("🔎 Transaction Risk Analyzer")


@st.cache_data
def load_data():
    return pd.read_csv(BASE_DIR / "creditcard_sample.csv")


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
        result = score_transaction(transaction)

        st.subheader("Prediction Results")

        a, b, c = st.columns(3)

        a.metric("Risk Score", f'{result["risk_score"]}/100')
        b.metric("Fraud Probability", f'{result["fraud_probability"] * 100:.2f}%')
        c.metric("Risk Level", result["risk_level"])

        if result["model_decision"] == "FRAUD":
            st.error("🚨 FRAUD DETECTED")
        else:
            st.success("✅ TRANSACTION CLASSIFIED AS LEGITIMATE")

        st.info(f'Recommended Action: **{result["recommended_action"]}**')

        st.progress(min(result["risk_score"] / 100, 1.0))

    except Exception as e:
        st.error(f"Error: {e}")

st.divider()

# Bulk Transaction Analysis
st.header("📂 Bulk Transaction Analysis")

st.write(
    "Upload a CSV file containing transaction records. "
    "FraudLens AI will analyse each transaction and generate "
    "individual fraud predictions and risk scores."
)

uploaded_file = st.file_uploader(
    "Upload transaction records",
    type=["csv"],
    help="Your CSV must contain all features required by the trained model."
)

if uploaded_file is not None:

    try:
        uploaded_df = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Dataset")
        st.write(f"Total records: {len(uploaded_df):,}")
        st.dataframe(uploaded_df.head(10), use_container_width=True)

        # Remove target column if the dataset contains it
        prediction_df = uploaded_df.drop(
            columns=["Class"],
            errors="ignore"
        )

        # Check required model features
        missing_features = [
            feature for feature in feature_names
            if feature not in prediction_df.columns
        ]

        if missing_features:
            st.error(
                "Your file is missing required model features: "
                + ", ".join(missing_features)
            )

            st.info(
                "Please upload a dataset containing all the "
                "features expected by the FraudLens AI model."
            )

        else:

            if st.button(
                "🚨 Analyse All Transactions",
                type="primary"
            ):

                # Arrange columns in the exact training order
                input_df = prediction_df[feature_names].copy()

                # Convert features to numeric values
                input_df = input_df.apply(
                    pd.to_numeric,
                    errors="coerce"
                )

                # Validate missing and invalid values
                if input_df.isnull().any().any():

                    st.error(
                        "Your dataset contains missing or "
                        "non-numeric values in required features. "
                        "Please clean the dataset and try again."
                    )

                else:

                    with st.spinner(
                        "Analysing transactions..."
                    ):

                        # Apply the original trained scaler
                        input_df[["Time", "Amount"]] = (
                            scaler.transform(
                                input_df[["Time", "Amount"]]
                            )
                        )

                        # Generate fraud probabilities
                        probabilities = model.predict_proba(
                            input_df
                        )[:, 1]

                        # Generate risk scores
                        risk_scores = probabilities * 100

                        # Assign risk categories
                        risk_levels = []
                        recommended_actions = []

                        for score in risk_scores:

                            if score < 25:
                                risk_levels.append("LOW")
                                recommended_actions.append("Approve")

                            elif score < 50:
                                risk_levels.append("MODERATE")
                                recommended_actions.append("Monitor")

                            elif score < 75:
                                risk_levels.append("HIGH")
                                recommended_actions.append("Flag for review")

                            else:
                                risk_levels.append("CRITICAL")
                                recommended_actions.append(
                                    "Prioritize investigation"
                                )

                        # Build results table
                        results_df = uploaded_df.drop(
                            columns=["Class"],
                            errors="ignore"
                        ).copy()

                        results_df["Fraud Probability (%)"] = (
                            probabilities * 100
                        ).round(2)

                        results_df["Risk Score"] = (
                            risk_scores
                        ).round(2)

                        results_df["Risk Level"] = risk_levels

                        results_df["Model Decision"] = [
                            "FRAUD" if probability >= threshold
                            else "LEGITIMATE"
                            for probability in probabilities
                        ]

                        results_df["Recommended Action"] = (
                            recommended_actions
                        )

                    st.success(
                        "Transaction analysis completed!"
                    )

                    # Summary metrics
                    total = len(results_df)

                    fraud_count = (
                        results_df["Model Decision"] == "FRAUD"
                    ).sum()

                    legitimate_count = total - fraud_count

                    high_risk_count = (
                        results_df["Risk Level"].isin(
                            ["HIGH", "CRITICAL"]
                        )
                    ).sum()

                    col1, col2, col3, col4 = st.columns(4)

                    col1.metric("Total Transactions", f"{total:,}")
                    col2.metric("Flagged as Fraud", f"{fraud_count:,}")
                    col3.metric("Legitimate", f"{legitimate_count:,}")
                    col4.metric("High/Critical Risk", f"{high_risk_count:,}")

                    st.divider()

                    st.subheader("Transaction Analysis Results")

                    st.dataframe(
                        results_df,
                        use_container_width=True
                    )

                    st.subheader("Risk Distribution")

                    risk_distribution = (
                        results_df["Risk Level"]
                        .value_counts()
                    )

                    st.bar_chart(risk_distribution)

                    # Download report
                    csv_report = results_df.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        label="📥 Download Fraud Analysis Report",
                        data=csv_report,
                        file_name="fraudlens_analysis_report.csv",
                        mime="text/csv"
                    )

    except Exception as e:
        st.error(f"An error occurred while processing the file: {e}")

st.divider()

# Feature importance
st.header("📊 Model Feature Importance")

importance_df = pd.DataFrame({
    "Feature": feature_names,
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
