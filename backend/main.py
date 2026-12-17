import json
import os
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from supabase import create_client

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / "backend" / ".env")

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

if not SUPABASE_URL or not SUPABASE_KEY:
    raise RuntimeError("Missing SUPABASE_URL or SUPABASE_KEY environment variables")

supabase_client = create_client(SUPABASE_URL, SUPABASE_KEY)

MODEL_PATH = ROOT / "ml" / "data" / "random_forest_model.pkl"

model = joblib.load(MODEL_PATH)

FEATURES = [
    "amount",
    "step",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]

app = FastAPI(title="GraphShield AI API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class Transaction(BaseModel):
    amount: float = Field(ge=0)
    step: int = Field(ge=0)
    oldbalanceOrg: float = Field(ge=0)
    newbalanceOrig: float = Field(ge=0)
    oldbalanceDest: float = Field(ge=0)
    newbalanceDest: float = Field(ge=0)


@app.get("/")
def home():
    return {"message": "GraphShield AI API is running"}


@app.post("/predict")
def predict(transaction: Transaction):
    row = pd.DataFrame(
        [transaction.model_dump()],
        columns=FEATURES,
    )

    fraud_probability = float(model.predict_proba(row)[0][1])
    threshold = 0.5
    prediction = int(fraud_probability >= threshold)

    # Save transaction in Supabase
    transaction_response = (
        supabase_client.table("transactions")
        .insert(
            {
                "amount": transaction.amount,
                "transaction_time": datetime.now(timezone.utc).isoformat(),
                "is_fraud": bool(prediction),
            }
        )
        .execute()
    )

    response_data = transaction_response.data
    if not isinstance(response_data, list) or not response_data:
        raise RuntimeError("Supabase did not return the saved transaction")

    transaction_row = response_data[0]
    if not isinstance(transaction_row, dict) or "id" not in transaction_row:
        raise RuntimeError("Supabase response is missing the transaction ID")

    transaction_id = transaction_row["id"]

    # Save prediction in Supabase
    supabase_client.table("fraud_predictions").insert(
        {
            "transaction_id": transaction_id,
            "fraud_probability": fraud_probability,
            "predicted_label": prediction,
            "model_version": "random_forest_v1",
        }
    ).execute()

    return {
        "transaction_id": transaction_id,
        "fraud_probability": fraud_probability,
        "prediction": prediction,
        "label": "Fraud" if prediction else "Legitimate",
        "threshold": threshold,
        "database_status": "Saved successfully",
    }


@app.get("/history")
def get_prediction_history():
    # Fetch the latest 50 transactions.
    transactions = (
        supabase_client.table("transactions")
        .select("*")
        .order("created_at", desc=True)
        .limit(50)
        .execute()
    )

    transaction_data = [
        item
        for item in (transactions.data or [])
        if isinstance(item, dict)
    ]
    if not transaction_data:
        return {"total": 0, "history": []}

    transaction_ids = [
        str(item["id"])
        for item in transaction_data
        if "id" in item
    ]

    predictions = (
        supabase_client.table("fraud_predictions")
        .select("*")
        .in_("transaction_id", transaction_ids)
        .execute()
    )

    prediction_map = {
        item["transaction_id"]: item
        for item in (predictions.data or [])
        if isinstance(item, dict) and "transaction_id" in item
    }

    history = []
    for transaction in transaction_data:
        transaction_id = transaction.get("id")
        if transaction_id is None:
            continue

        prediction = prediction_map.get(transaction_id)
        if prediction:
            history.append(
                {
                    "transaction_id": transaction_id,
                    "amount": transaction["amount"],
                    "is_fraud": transaction["is_fraud"],
                    "fraud_probability": prediction["fraud_probability"],
                    "predicted_label": prediction["predicted_label"],
                    "model_version": prediction["model_version"],
                    "created_at": transaction["created_at"],
                }
            )

    return {"total": len(history), "history": history}


@lru_cache(maxsize=1)
def load_graph_dataset():
    graph_file = ROOT / "ml" / "data" / "processed_transactions.csv"

    if not graph_file.exists():
        raise RuntimeError("Processed transaction dataset not found")

    return pd.read_csv(graph_file)


@app.get("/graph")
def get_transaction_graph():
    df = load_graph_dataset()

    # Keep every fraudulent transaction and sample legitimate ones.
    fraud_edges = df[df["isFraud"] == 1]

    legitimate_edges = df[df["isFraud"] == 0].sample(
        n=min(500, len(df[df["isFraud"] == 0])),
        random_state=42,
    )

    selected = pd.concat([fraud_edges, legitimate_edges]).reset_index(drop=True)

    # Build account statistics.
    outgoing = selected.groupby("nameOrig").agg(
        outgoing_count=("nameDest", "count"),
        total_sent=("amount", "sum"),
    )

    incoming = selected.groupby("nameDest").agg(
        incoming_count=("nameOrig", "count"),
        total_received=("amount", "sum"),
    )

    accounts = set(selected["nameOrig"]) | set(selected["nameDest"])

    nodes = []

    for account in accounts:
        sent = outgoing.loc[account] if account in outgoing.index else None
        received = incoming.loc[account] if account in incoming.index else None

        nodes.append(
            {
                "id": str(account),
                "type": "account",
                "outgoing_count": int(sent["outgoing_count"]) if sent is not None else 0,
                "incoming_count": int(received["incoming_count"]) if received is not None else 0,
                "total_sent": float(sent["total_sent"]) if sent is not None else 0,
                "total_received": float(received["total_received"]) if received is not None else 0,
            }
        )

    edges = []

    for index, row in selected.iterrows():
        edges.append(
            {
                "id": f"transaction-{index}",
                "source": str(row["nameOrig"]),
                "target": str(row["nameDest"]),
                "amount": float(row["amount"]),
                "transaction_type": str(row["type"]),
                "step": int(row["step"]),
                "is_fraud": bool(row["isFraud"]),
            }
        )

    return {
        "total_nodes": len(nodes),
        "total_edges": len(edges),
        "fraud_edges": int(selected["isFraud"].sum()),
        "legitimate_edges": int((selected["isFraud"] == 0).sum()),
        "nodes": nodes,
        "edges": edges,
    }


@app.get("/model/feature-importance")
def get_feature_importance():
    file_path = ROOT / "ml" / "data" / "feature_importance.json"

    if not file_path.exists():
        return {"error": "Feature importance file not found"}

    with open(file_path, "r") as file:
        data = json.load(file)

    return data


@app.get("/model/metrics")
def get_model_metrics():
    file_path = ROOT / "ml" / "data" / "baseline_metrics.json"

    if not file_path.exists():
        return {"error": "Model metrics file not found"}

    with open(file_path, "r") as file:
        data = json.load(file)

    return data
