
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI(
    title="FraudLens AI API",
    description="Intelligent Transaction Fraud Detection and Risk Scoring API",
    version="1.0.0"
)

artifacts = joblib.load("fraudlens_artifacts.joblib")

model = artifacts["model"]
scaler = artifacts["scaler"]
threshold = artifacts["threshold"]
feature_names = artifacts["feature_names"]


class TransactionRequest(BaseModel):
    transaction: dict[str, float]


@app.get("/")
def home():
    return {
        "project": "FraudLens AI",
        "status": "online",
        "description": "AI-powered transaction fraud detection and risk scoring"
    }


@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": True}


@app.post("/predict")
def predict(request: TransactionRequest):
    try:
        transaction = request.transaction

        missing_features = [
            feature for feature in feature_names
            if feature not in transaction
        ]

        if missing_features:
            raise HTTPException(
                status_code=400,
                detail={"missing_features": missing_features}
            )

        input_df = pd.DataFrame(
            [transaction],
            columns=feature_names
        )

        # Apply the same preprocessing used during training
        input_df[["Time", "Amount"]] = scaler.transform(
            input_df[["Time", "Amount"]]
        )

        probability = float(model.predict_proba(input_df)[0, 1])
        risk_score = round(probability * 100, 2)

        if risk_score < 25:
            risk_level = "LOW"
            action = "Approve"

        elif risk_score < 50:
            risk_level = "MODERATE"
            action = "Monitor"

        elif risk_score < 75:
            risk_level = "HIGH"
            action = "Flag for review"

        else:
            risk_level = "CRITICAL"
            action = "Prioritize investigation"

        decision = (
            "FRAUD"
            if probability >= threshold
            else "LEGITIMATE"
        )

        return {
            "fraud_probability": round(probability, 4),
            "risk_score": risk_score,
            "risk_level": risk_level,
            "model_decision": decision,
            "recommended_action": action,
            "threshold": round(threshold, 5)
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
