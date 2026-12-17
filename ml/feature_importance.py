import json
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "ml" / "data" / "random_forest_model.pkl"
OUTPUT_PATH = ROOT / "ml" / "data" / "feature_importance.json"

FEATURES = [
    "amount",
    "step",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]

print("Loading Random Forest model...")

model = joblib.load(MODEL_PATH)

importance_values = model.feature_importances_

importance_data = []

for feature, importance in zip(FEATURES, importance_values):
    importance_data.append({
        "feature": feature,
        "importance": float(importance),
        "percentage": round(float(importance) * 100, 2),
    })

importance_data.sort(
    key=lambda item: item["importance"],
    reverse=True,
)

result = {
    "model": "Random Forest",
    "features": importance_data,
}

OUTPUT_PATH.write_text(
    json.dumps(result, indent=2)
)

print("\nFEATURE IMPORTANCE RESULTS")

for item in importance_data:
    print(
        f"{item['feature']}: "
        f"{item['percentage']}%"
    )

print(f"\nSaved results to: {OUTPUT_PATH}")