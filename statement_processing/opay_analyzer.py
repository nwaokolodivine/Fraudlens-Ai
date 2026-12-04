"""OPay PDF statement parsing and anomaly analysis for FraudLens AI.

This is an unsupervised review aid. It does not establish that a transaction is fraud.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .opay_parser import group_transaction_lines, identify_account_section


CHANNELS = {"Mobile", "POS", "USSD", "WEB"}
AMOUNT_PATTERN = re.compile(r"^(?:--|\d{1,3}(?:,\d{3})*(?:\.\d{2})?)$")


def _parse_transaction_group_v2(lines: list[str]) -> dict[str, Any] | None:
    """Parse the OPay row using the channel position, as validated in the notebook."""
    if len(lines) < 8:
        return None

    channel_index = next(
        (i for i, line in enumerate(lines) if line.strip() in CHANNELS),
        None,
    )
    if channel_index is None or channel_index < 5 or channel_index + 1 >= len(lines):
        return None

    debit = lines[channel_index - 3].strip()
    credit = lines[channel_index - 2].strip()
    balance = lines[channel_index - 1].strip()

    if not all(AMOUNT_PATTERN.fullmatch(v) for v in (debit, credit, balance)):
        return None

    return {
        "transaction_time": lines[0].strip(),
        "value_date": lines[1].strip(),
        "description": " ".join(lines[2:channel_index - 3]).strip(),
        "debit": debit,
        "credit": credit,
        "balance_after": balance,
        "channel": lines[channel_index].strip(),
        "transaction_reference": lines[channel_index + 1].strip(),
    }


def _amount_to_float(value: str) -> float:
    value = str(value).strip()
    if value == "--":
        return 0.0
    return float(value.replace(",", ""))


def _classify_transaction(description: str) -> str:
    description = str(description).lower()

    if "auto-save to owealth" in description:
        return "internal_transfer"
    if "withdrawal and payment" in description:
        return "internal_transfer_candidate"
    if "owealth interest" in description:
        return "interest"
    if "stamp duty" in description:
        return "tax"
    if "ussd charge" in description:
        return "bank_charge"
    if "vat on transfer fee" in description:
        return "tax"
    if "airtime" in description:
        return "airtime"
    if "mobile data" in description:
        return "data_purchase"
    if any(word in description for word in ("sportybet", "bet9ja", "beaufortbet", "betting")):
        return "betting"
    if "opay card payment" in description:
        return "card_payment"
    if "transfer from" in description:
        return "incoming_transfer"
    if "transfer to" in description:
        return "outgoing_transfer"
    if "access bank" in description and "mobile trf" in description:
        return "incoming_transfer"
    return "other"


def _explain_anomaly(row: pd.Series) -> list[str]:
    reasons: list[str] = []

    if int(row.get("unusually_large", 0)) == 1:
        reasons.append("Unusually large for its transaction category")
    if float(row.get("amount_vs_category_average", 0)) >= 2:
        reasons.append("Amount is at least 2x category average")
    if float(row.get("transactions_last_24h_prior", 0)) >= 5:
        reasons.append("High transaction frequency within 24 hours")

    gap = float(row.get("minutes_since_previous_account_txn", 0))
    if 0 < gap <= 5:
        reasons.append("Transaction occurred shortly after another transaction")

    if int(row.get("is_late_night", 0)) == 1 and row.get("transaction_category") != "interest":
        reasons.append("Transaction occurred during late-night hours")

    if not reasons:
        reasons.append("Unusual combination of behavioural features detected")
    return reasons


def _extract_pages(pdf_bytes: bytes) -> list[dict[str, Any]]:
    try:
        import pymupdf
        document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except ImportError:
        try:
            import fitz
            document = fitz.open(stream=pdf_bytes, filetype="pdf")
        except ImportError as exc:
            raise RuntimeError(
                "PDF support is missing. Install PyMuPDF with: pip install pymupdf"
            ) from exc

    pages = []
    try:
        for page_number, page in enumerate(document, start=1):
            pages.append({
                "page_number": page_number,
                "text": page.get_text("text"),
            })
    finally:
        document.close()
    return pages


def _parse_pdf_rows(pdf_bytes: bytes) -> pd.DataFrame:
    if not pdf_bytes:
        raise ValueError("The uploaded PDF is empty.")

    pages = _extract_pages(pdf_bytes)
    if not pages:
        raise ValueError("No pages were found in the uploaded PDF.")

    grouped_rows: list[list[str]] = []
    page_numbers: list[int] = []
    for page in pages:
        groups = group_transaction_lines(page["text"])
        grouped_rows.extend(groups)
        page_numbers.extend([page["page_number"]] * len(groups))

    if not grouped_rows:
        raise ValueError(
            "No OPay transactions were detected. Check that this is a text-based OPay statement PDF."
        )

    account_sections = identify_account_section(pages)
    if len(account_sections) != len(grouped_rows):
        raise ValueError(
            "The account-section count does not match the extracted transaction count. "
            "The PDF layout may differ from the supported OPay format."
        )

    parsed_rows = []
    failed = 0
    for lines, page_number, account_section in zip(
        grouped_rows, page_numbers, account_sections
    ):
        row = _parse_transaction_group_v2(lines)
        if row is None:
            failed += 1
            continue

        if account_section not in {"Wallet Account", "Savings Account"}:
            raise ValueError(
                f"Could not identify the account section for a transaction on page {page_number}."
            )

        row["page_number"] = page_number
        row["account_type"] = (
            "Wallet" if account_section == "Wallet Account" else "Savings"
        )
        parsed_rows.append(row)

    if failed:
        raise ValueError(
            f"{failed} of {len(grouped_rows)} transaction rows could not be parsed. "
            "Analysis stopped rather than silently ignoring records."
        )

    df = pd.DataFrame(parsed_rows)
    for column in ("debit", "credit", "balance_after"):
        df[column] = df[column].map(_amount_to_float)

    df["transaction_time"] = pd.to_datetime(
        df["transaction_time"],
        format="%d %b %Y %H:%M:%S",
        errors="coerce",
    )
    df["value_date"] = pd.to_datetime(
        df["value_date"],
        format="%d %b %Y",
        errors="coerce",
    )

    if df[["transaction_time", "value_date"]].isna().any().any():
        raise ValueError("One or more transaction dates could not be interpreted.")

    if df["transaction_reference"].astype(str).str.strip().eq("").any():
        raise ValueError("One or more transactions have an empty reference.")

    return df


def _build_customer_events(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    ref_counts = raw["transaction_reference"].value_counts()
    unique_refs = ref_counts[ref_counts == 1].index
    mirrored_refs = ref_counts[ref_counts == 2].index
    ambiguous_refs = ref_counts[ref_counts > 2].index

    customer_events = raw[
        raw["transaction_reference"].isin(unique_refs)
    ].copy()

    counts = {
        "raw_ledger_rows": int(len(raw)),
        "unique_activity_rows": int(len(customer_events)),
        "mirrored_reference_groups": int(len(mirrored_refs)),
        "rows_in_mirrored_groups": int(raw["transaction_reference"].isin(mirrored_refs).sum()),
        "ambiguous_reference_groups_excluded": int(len(ambiguous_refs)),
    }

    if customer_events.empty:
        raise ValueError(
            "No single-reference customer activity rows remained after excluding mirrored ledger entries."
        )

    customer_events["amount"] = customer_events["debit"] + customer_events["credit"]
    customer_events["direction"] = np.select(
        [customer_events["debit"] > 0, customer_events["credit"] > 0],
        ["debit", "credit"],
        default="unknown",
    )
    customer_events["transaction_category"] = (
        customer_events["description"].apply(_classify_transaction)
    )
    customer_events["hour"] = customer_events["transaction_time"].dt.hour
    customer_events["day_of_week"] = customer_events["transaction_time"].dt.dayofweek
    customer_events["is_weekend"] = (
        customer_events["day_of_week"] >= 5
    ).astype(int)
    customer_events["is_late_night"] = (
        (customer_events["hour"] >= 23) | (customer_events["hour"] < 5)
    ).astype(int)

    return customer_events, counts


def analyze_opay_pdf(pdf_bytes: bytes) -> dict[str, Any]:
    """Parse an OPay statement and return ledger, activity, scored results and summary."""
    raw = _parse_pdf_rows(pdf_bytes)
    customer_events, summary = _build_customer_events(raw)

    data = customer_events.sort_values("transaction_time").reset_index(drop=True).copy()

    # Category-specific IQR thresholds. These are descriptive heuristics, not fraud labels.
    category_counts = data.groupby("transaction_category")["amount"].transform("size")
    category_q1 = data.groupby("transaction_category")["amount"].transform(
        lambda s: s.quantile(0.25)
    )
    category_q3 = data.groupby("transaction_category")["amount"].transform(
        lambda s: s.quantile(0.75)
    )
    data["category_upper_threshold"] = category_q3 + 1.5 * (category_q3 - category_q1)
    data["unusually_large"] = (
        (data["amount"] > data["category_upper_threshold"]) &
        (category_counts >= 5)
    ).astype(int)

    category_average = data.groupby("transaction_category")["amount"].transform("mean")
    data["amount_vs_category_average"] = (
        data["amount"] / category_average.replace(0, np.nan)
    ).fillna(0)
    overall_average = float(data["amount"].mean())
    data["amount_vs_overall_average"] = (
        data["amount"] / overall_average if overall_average else 0
    )

    # Account-specific activity history. Counts use prior transactions only.
    data["transactions_last_24h_prior"] = 0.0
    data["transactions_last_7d_prior"] = 0.0
    data["minutes_since_previous_account_txn"] = 0.0

    for _, group in data.groupby("account_type"):
        group = group.sort_values("transaction_time")
        indexed = group.set_index("transaction_time")

        count_24h = indexed["amount"].rolling("24h").count().shift(1).fillna(0)
        count_7d = indexed["amount"].rolling("7d").count().shift(1).fillna(0)
        minutes = group["transaction_time"].diff().dt.total_seconds() / 60

        data.loc[group.index, "transactions_last_24h_prior"] = count_24h.to_numpy()
        data.loc[group.index, "transactions_last_7d_prior"] = count_7d.to_numpy()
        data.loc[group.index, "minutes_since_previous_account_txn"] = (
            minutes.fillna(0).to_numpy()
        )

    data["log_amount"] = np.log1p(data["amount"].clip(lower=0))
    data["log_minutes_since_previous"] = np.log1p(
        data["minutes_since_previous_account_txn"].clip(lower=0)
    )
    data["hour_sin"] = np.sin(2 * np.pi * data["hour"] / 24)
    data["hour_cos"] = np.cos(2 * np.pi * data["hour"] / 24)
    data["weekday_sin"] = np.sin(2 * np.pi * data["day_of_week"] / 7)
    data["weekday_cos"] = np.cos(2 * np.pi * data["day_of_week"] / 7)

    numeric_features = [
        "log_amount",
        "amount_vs_category_average",
        "amount_vs_overall_average",
        "hour_sin",
        "hour_cos",
        "weekday_sin",
        "weekday_cos",
        "is_weekend",
        "is_late_night",
        "transactions_last_24h_prior",
        "transactions_last_7d_prior",
        "log_minutes_since_previous",
    ]
    categorical_features = ["transaction_category", "direction", "account_type"]

    X = pd.get_dummies(
        data[numeric_features + categorical_features],
        columns=categorical_features,
        dtype=int,
    )

    if len(data) < 20:
        raise ValueError(
            f"Only {len(data)} usable activity records were found. "
            "At least 20 are required for this prototype anomaly analysis."
        )
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("The engineered model features contain non-finite values.")

    contamination = min(0.05, max(1 / len(data), 0.01))
    detector = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
    )
    detector.fit(X)

    data["anomaly_prediction"] = detector.predict(X)
    data["anomaly_score"] = -detector.decision_function(X)
    data["risk_flag"] = (data["anomaly_prediction"] == -1).astype(int)
    data["anomaly_reasons"] = data.apply(_explain_anomaly, axis=1)

    # Transparent heuristic review-priority score; not a fraud probability.
    data["risk_priority_score"] = data["anomaly_score"].rank(pct=True) * 35
    data.loc[data["unusually_large"] == 1, "risk_priority_score"] += 25
    data.loc[
        data["amount_vs_category_average"] >= 2, "risk_priority_score"
    ] += 15
    data.loc[
        data["minutes_since_previous_account_txn"].between(0.000001, 5),
        "risk_priority_score",
    ] += 10
    data.loc[
        data["transactions_last_24h_prior"] >= 5, "risk_priority_score"
    ] += 10
    data.loc[
        (data["is_late_night"] == 1) &
        (data["transaction_category"] != "interest"),
        "risk_priority_score",
    ] += 5
    data.loc[
        data["transaction_category"].isin(["interest", "tax", "bank_charge"]),
        "risk_priority_score",
    ] -= 20
    data["risk_priority_score"] = data["risk_priority_score"].clip(0, 100).round(2)

    data["risk_level"] = "Not flagged"
    data.loc[data["risk_flag"] == 1, "risk_level"] = "Low"
    data.loc[
        (data["risk_flag"] == 1) & (data["risk_priority_score"] >= 40),
        "risk_level",
    ] = "Medium"
    data.loc[
        (data["risk_flag"] == 1) & (data["risk_priority_score"] >= 70),
        "risk_level",
    ] = "High"

    summary.update({
        "wallet_rows": int((raw["account_type"] == "Wallet").sum()),
        "savings_rows": int((raw["account_type"] == "Savings").sum()),
        "potential_anomalies": int(data["risk_flag"].sum()),
        "high_priority": int((data["risk_level"] == "High").sum()),
        "medium_priority": int((data["risk_level"] == "Medium").sum()),
        "low_priority": int((data["risk_level"] == "Low").sum()),
        "analysis_note": (
            "Anomalies are unusual patterns, not confirmed fraud. "
            "The Isolation Forest is fitted to this uploaded statement; "
            "the priority score is a heuristic, not a calibrated fraud probability."
        ),
    })

    return {
        "raw_transactions": raw,
        "activity": data,
        "summary": summary,
    }
