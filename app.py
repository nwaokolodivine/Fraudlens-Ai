import io
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from statement_processing.opay_analyzer import analyze_opay_pdf


BASE_DIR = Path(__file__).parent

st.set_page_config(
    page_title="FraudLens AI",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    return joblib.load(BASE_DIR / "fraudlens_artifacts.joblib")


@st.cache_data
def load_data():
    return pd.read_csv(BASE_DIR / "creditcard_sample.csv")


artifacts = load_artifacts()
model = artifacts["model"]
scaler = artifacts["scaler"]
threshold = artifacts["threshold"]
feature_names = list(artifacts["feature_names"])


def get_risk_details(probability: float) -> dict:
    """Convert the model probability into the app's existing risk bands."""
    risk_score = round(float(probability) * 100, 2)

    if risk_score < 25:
        risk_level, action = "LOW", "Approve"
        explanation = "The model assigned a low fraud-risk score. Apply normal monitoring."
    elif risk_score < 50:
        risk_level, action = "MODERATE", "Monitor"
        explanation = "The model assigned a moderate risk score. Monitor this transaction."
    elif risk_score < 75:
        risk_level, action = "HIGH", "Flag for review"
        explanation = "The model assigned an elevated risk score. Review the transaction before taking action."
    else:
        risk_level, action = "CRITICAL", "Prioritize investigation"
        explanation = "The model assigned a very high risk score. Prioritise human investigation."

    return {
        "fraud_probability": round(float(probability), 4),
        "risk_score": risk_score,
        "risk_level": risk_level,
        "model_decision": "FRAUD" if probability >= threshold else "LEGITIMATE",
        "recommended_action": action,
        "risk_explanation": explanation,
    }


def prepare_model_input(transaction_df: pd.DataFrame) -> pd.DataFrame:
    """Validate and arrange uploaded records in the model's training feature order."""
    if transaction_df.empty:
        raise ValueError("The uploaded file contains no transaction records.")

    if transaction_df.columns.duplicated().any():
        duplicates = transaction_df.columns[transaction_df.columns.duplicated()].tolist()
        raise ValueError("Duplicate column names found: " + ", ".join(map(str, duplicates)))

    # Class is an optional ground-truth label, never a model input.
    model_source = transaction_df.drop(columns=["Class"], errors="ignore")
    missing_features = [name for name in feature_names if name not in model_source.columns]
    if missing_features:
        raise ValueError(
            "Your file is missing required model features: " + ", ".join(missing_features)
        )

    model_input = model_source[feature_names].copy()
    model_input = model_input.apply(pd.to_numeric, errors="coerce")

    invalid_mask = model_input.isna()
    if invalid_mask.any().any():
        invalid_columns = invalid_mask.any()[invalid_mask.any()].index.tolist()
        raise ValueError(
            "Missing or non-numeric values were found in these required features: "
            + ", ".join(invalid_columns)
        )

    if not np.isfinite(model_input.to_numpy(dtype=float)).all():
        raise ValueError("The file contains infinite or non-finite numeric values.")

    required_scaler_columns = ["Time", "Amount"]
    absent_scaler_columns = [c for c in required_scaler_columns if c not in model_input.columns]
    if absent_scaler_columns:
        raise ValueError("The model input is missing scaler columns: " + ", ".join(absent_scaler_columns))

    return model_input


def score_transaction(transaction: dict) -> dict:
    """Score one transaction using the original trained model and scaler."""
    input_df = pd.DataFrame([transaction], columns=feature_names)
    input_df = prepare_model_input(input_df)
    input_df[["Time", "Amount"]] = scaler.transform(input_df[["Time", "Amount"]])
    probability = float(model.predict_proba(input_df)[0, 1])
    return get_risk_details(probability)


def read_uploaded_file(uploaded_file) -> pd.DataFrame:
    """Read a supported CSV or Excel upload."""
    filename = uploaded_file.name.lower()
    file_bytes = uploaded_file.getvalue()

    if filename.endswith(".csv"):
        return pd.read_csv(io.BytesIO(file_bytes))
    if filename.endswith(".xlsx"):
        return pd.read_excel(io.BytesIO(file_bytes), engine="openpyxl")

    raise ValueError("Unsupported file type. Please upload a CSV or .xlsx file.")


def analyse_transactions(uploaded_df: pd.DataFrame) -> pd.DataFrame:
    """Run batch predictions and return a results table with recommended actions."""
    input_df = prepare_model_input(uploaded_df)
    scaled_input = input_df.copy()
    scaled_input[["Time", "Amount"]] = scaler.transform(scaled_input[["Time", "Amount"]])

    probabilities = model.predict_proba(scaled_input)[:, 1]
    risk_details = [get_risk_details(p) for p in probabilities]

    # Preserve original uploaded columns for traceability, but make clear that
    # Class is an optional supplied label and is not used as a model feature.
    results_df = uploaded_df.copy()
    if "Class" in results_df.columns:
        results_df = results_df.rename(columns={"Class": "Actual Class (provided)"})

    results_df["Fraud Probability (%)"] = [round(p * 100, 2) for p in probabilities]
    results_df["Risk Score"] = [item["risk_score"] for item in risk_details]
    results_df["Risk Level"] = [item["risk_level"] for item in risk_details]
    results_df["Model Decision"] = [item["model_decision"] for item in risk_details]
    results_df["Recommended Action"] = [item["recommended_action"] for item in risk_details]
    results_df["Risk Explanation"] = [item["risk_explanation"] for item in risk_details]

    return results_df


# Styling retained from the user's existing dark dashboard.
st.markdown(
    """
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
    """,
    unsafe_allow_html=True,
)

st.title("🛡️ FraudLens AI")
st.caption("Intelligent Transaction Fraud Detection & Risk Scoring Platform")
st.divider()

st.sidebar.title("FraudLens Control Panel")
st.sidebar.success("ML Model: Random Forest")
st.sidebar.write("Threshold:", round(float(threshold), 5))
st.sidebar.write("Features:", len(feature_names))
st.sidebar.caption("Risk scores are model-generated indicators, not proof of fraud.")

# Model performance metrics (existing displayed values retained).
col1, col2, col3, col4 = st.columns(4)
col1.metric("Precision", "97.18%")
col2.metric("Recall", "72.63%")
col3.metric("F1 Score", "83.13%")
col4.metric("PR-AUC", "0.8001")

st.divider()

# Individual transaction analyzer.
st.header("🔎 Transaction Risk Analyzer")

try:
    df = load_data()
    if "Class" not in df.columns:
        st.error("The sample dataset must contain a 'Class' column.")
    else:
        sample_type = st.selectbox(
            "Choose a transaction sample",
            ["Fraudulent transaction", "Legitimate transaction"],
        )
        class_value = 1 if sample_type == "Fraudulent transaction" else 0
        sample_pool = df[df["Class"] == class_value].drop(columns=["Class"])

        if sample_pool.empty:
            st.warning("There are no records of this type in creditcard_sample.csv.")
        else:
            sample_index = st.number_input(
                "Sample index",
                min_value=0,
                max_value=len(sample_pool) - 1,
                value=0,
                step=1,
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
                        st.error("🚨 MODEL FLAGGED THIS TRANSACTION")
                    else:
                        st.success("✅ MODEL CLASSIFIED THIS TRANSACTION AS LEGITIMATE")

                    st.info(f'Recommended Action: **{result["recommended_action"]}**')
                    st.caption(result["risk_explanation"])
                    st.progress(min(result["risk_score"] / 100, 1.0))
                except Exception as exc:
                    st.error(f"Could not analyse this transaction: {exc}")
except FileNotFoundError:
    st.warning("Sample data file not found. Add creditcard_sample.csv beside app.py to use the individual sample analyser.")
except Exception as exc:
    st.error(f"Could not load the sample dataset: {exc}")

st.divider()

# Bulk transaction analysis.
st.header("📂 Bulk Transaction Analysis")
st.write(
    "Upload a CSV or Excel file containing the exact features used by the trained model. "
    "FraudLens AI will score each row and provide a recommended action."
)
st.warning(
    "This version accepts the model's original feature format (Time, V1–V28 and Amount). "
    "Ordinary OPay or bank transaction histories are not compatible with this model yet."
)

uploaded_file = st.file_uploader(
    "Upload transaction records",
    type=["csv", "xlsx"],
    help="CSV or .xlsx file with all required model features.",
)

if uploaded_file is not None:
    try:
        uploaded_df = read_uploaded_file(uploaded_file)
        st.subheader("Uploaded Dataset")
        st.write(f"**File:** {uploaded_file.name}  ·  **Records:** {len(uploaded_df):,}")
        st.dataframe(uploaded_df.head(10), use_container_width=True)

        missing_features = [
            feature for feature in feature_names
            if feature not in uploaded_df.drop(columns=["Class"], errors="ignore").columns
        ]
        if missing_features:
            st.error("Missing required model features: " + ", ".join(missing_features))
        elif uploaded_df.empty:
            st.error("The uploaded file contains no transaction records.")
        else:
            if st.button("🚨 Analyse All Transactions", type="primary"):
                with st.spinner("Validating and analysing transactions..."):
                    results_df = analyse_transactions(uploaded_df)

                st.success("Transaction analysis completed.")

                total = len(results_df)
                fraud_count = int((results_df["Model Decision"] == "FRAUD").sum())
                legitimate_count = total - fraud_count
                high_critical_count = int(results_df["Risk Level"].isin(["HIGH", "CRITICAL"]).sum())

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Transactions Analysed", f"{total:,}")
                m2.metric("Flagged by Model", f"{fraud_count:,}")
                m3.metric("Classified Legitimate", f"{legitimate_count:,}")
                m4.metric("High / Critical Risk", f"{high_critical_count:,}")

                st.subheader("Recommended Action Summary")
                action_order = ["Approve", "Monitor", "Flag for review", "Prioritize investigation"]
                action_counts = results_df["Recommended Action"].value_counts()
                action_cols = st.columns(4)
                for column, action in zip(action_cols, action_order):
                    column.metric(action, f"{int(action_counts.get(action, 0)):,}")

                st.subheader("Risk Distribution")
                risk_order = ["LOW", "MODERATE", "HIGH", "CRITICAL"]
                risk_counts = results_df["Risk Level"].value_counts().reindex(risk_order, fill_value=0)
                st.bar_chart(risk_counts)

                st.subheader("Transactions Requiring Attention")
                attention_df = results_df[results_df["Risk Level"].isin(["HIGH", "CRITICAL"])]
                if attention_df.empty:
                    st.success("No transactions fell into the HIGH or CRITICAL risk bands in this upload.")
                else:
                    st.dataframe(attention_df, use_container_width=True)

                st.subheader("All Transaction Results")
                st.dataframe(results_df, use_container_width=True)

                csv_report = results_df.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    label="📥 Download Complete Fraud Analysis Report (CSV)",
                    data=csv_report,
                    file_name="fraudlens_analysis_report.csv",
                    mime="text/csv",
                )

    except ImportError:
        st.error("Excel support needs openpyxl. Add 'openpyxl' to your requirements.txt and redeploy.")
    except Exception as exc:
        st.error(f"Could not process the uploaded file: {exc}")

st.divider()


# OPay statement analysis (separate from the original credit-card Random Forest).
st.divider()
st.header("🏦 OPay Statement Analysis")
st.write(
    "Upload a text-based OPay statement PDF to extract transactions and review "
    "unusual activity using a separate Isolation Forest pipeline."
)
st.info(
    "This is an unsupervised anomaly-review tool, not a confirmed fraud classifier. "
    "It analyses the uploaded statement on its own and does not use the credit-card "
    "Random Forest model."
)

opay_pdf = st.file_uploader(
    "Upload OPay statement PDF",
    type=["pdf"],
    key="opay_statement_pdf",
    help="Upload a text-based OPay statement containing Wallet Account and/or Savings Account sections.",
)

if opay_pdf is not None:
    if st.button("🔍 Analyse OPay Statement", type="primary", key="analyse_opay_pdf"):
        with st.spinner("Extracting transactions and analysing activity..."):
            try:
                analysis = analyze_opay_pdf(opay_pdf.getvalue())
                raw_opay = analysis["raw_transactions"]
                activity_opay = analysis["activity"]
                opay_summary = analysis["summary"]

                st.success("OPay statement analysis completed.")

                st.subheader("Statement Overview")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Ledger Rows Extracted", f'{opay_summary["raw_ledger_rows"]:,}')
                c2.metric("Usable Activity Rows", f'{opay_summary["unique_activity_rows"]:,}')
                c3.metric("Potential Anomalies", f'{opay_summary["potential_anomalies"]:,}')
                c4.metric("Mirrored Reference Groups", f'{opay_summary["mirrored_reference_groups"]:,}')

                st.caption(
                    f'Wallet rows: {opay_summary["wallet_rows"]:,} · '
                    f'Savings rows: {opay_summary["savings_rows"]:,} · '
                    f'Rows in mirrored groups excluded from activity modelling: '
                    f'{opay_summary["rows_in_mirrored_groups"]:,}'
                )

                st.subheader("Review Priority")
                r1, r2, r3 = st.columns(3)
                r1.metric("High", opay_summary["high_priority"])
                r2.metric("Medium", opay_summary["medium_priority"])
                r3.metric("Low", opay_summary["low_priority"])

                flagged_opay = activity_opay[activity_opay["risk_flag"] == 1].copy()
                display_columns = [
                    "transaction_time",
                    "description",
                    "amount",
                    "transaction_category",
                    "account_type",
                    "anomaly_score",
                    "risk_priority_score",
                    "risk_level",
                    "anomaly_reasons",
                ]
                st.subheader("Transactions Requiring Review")
                if flagged_opay.empty:
                    st.success("No transactions were flagged by this statement-level anomaly baseline.")
                else:
                    st.dataframe(
                        flagged_opay[display_columns].sort_values(
                            "risk_priority_score", ascending=False
                        ),
                        use_container_width=True,
                    )

                with st.expander("View extracted ledger rows"):
                    st.dataframe(raw_opay, use_container_width=True)
                with st.expander("View all analysed activity"):
                    st.dataframe(activity_opay, use_container_width=True)

                csv_bytes = activity_opay.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    "📥 Download OPay Analysis Report (CSV)",
                    data=csv_bytes,
                    file_name="fraudlens_opay_analysis_report.csv",
                    mime="text/csv",
                    key="download_opay_report",
                )
                st.caption(opay_summary["analysis_note"])

            except Exception as exc:
                st.error(f"Could not analyse this OPay statement: {exc}")


# Global model feature importance.
st.header("📊 Model Feature Importance")
if hasattr(model, "feature_importances_"):
    importance_df = pd.DataFrame(
        {
            "Feature": feature_names,
            "Importance": model.feature_importances_,
        }
    ).sort_values("Importance", ascending=False).head(10)
    st.bar_chart(importance_df.set_index("Feature")["Importance"], horizontal=True)
else:
    st.info("Feature importance is not available for this model type.")

st.divider()
st.caption("FraudLens AI | Machine Learning Powered Transaction Risk Analysis")
st.caption("Risk assessments are decision-support signals and should be reviewed by a qualified person.")
