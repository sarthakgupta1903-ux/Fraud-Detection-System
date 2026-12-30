from src.validation import Transaction
from pydantic import ValidationError
import math
import joblib
import pandas as pd
from pathlib import Path

# Locate the project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Define model path
MODEL_PATH = BASE_DIR / "model" / "fraud_detection_model.joblib"

# Load the saved artifact
artifact = joblib.load(MODEL_PATH)

# Extract model and metadata
model = artifact["pipeline"]
feature_columns = artifact["feature_columns"]
review_threshold = artifact["review_threshold"]
block_threshold = artifact["block_threshold"]

def get_action(probability):

    if probability >= block_threshold:
        return "BLOCK"

    elif probability >= review_threshold:
        return "REVIEW"

    else:
        return "APPROVE"

    
RAW = list(Transaction.model_fields)
OPTIONAL_VALUES = ("account_age_days", "distance_from_home_km", "ip_risk_score")


def prepare_row(row):
    data = dict(row)
    for name in OPTIONAL_VALUES:
        if name in data and pd.isna(data[name]):
            data[name] = None
    for name in artifact["categorical_columns"]:
        if isinstance(data.get(name), str):
            data[name] = data[name].strip().title()
    txn = Transaction.model_validate(data).model_dump()
    ratio = txn["amount_usd"] / txn["avg_amount_30d"]
    if not math.isfinite(ratio):
        raise ValueError("The amount ratio exceeds the supported range.")
    txn["amount_ratio"] = ratio
    for name in OPTIONAL_VALUES:
        if txn[name] is None:
            txn[name] = float("nan")
    return txn


def predict_transaction(transaction):
    frame = pd.DataFrame([prepare_row(transaction)])[feature_columns]
    probability = float(model.predict_proba(frame)[0, 1])
    return {"risk_score": round(probability * 100, 2), "action": get_action(probability)}


def predict_batch(df):
    if df.empty:
        raise ValueError("No transactions found.")
    missing = [k for k in RAW if k not in df]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    rows = []
    for index, row in enumerate(df[RAW].to_dict("records"), start=2):
        try:
            rows.append(prepare_row(row))
        except ValidationError as exc:
            details = [f"- {e['loc'][0]}: {e['msg']}" for e in exc.errors()]
            raise ValueError(f"Invalid CSV row {index}\n\n" + "\n".join(details)) from exc
    X = pd.DataFrame(rows)[feature_columns]
    probs = model.predict_proba(X)[:, 1]
    result = df.copy()
    result["amount_usd"] = X["amount_usd"].to_numpy()
    result["amount_ratio"] = X["amount_ratio"].to_numpy().round(2)
    result["risk_score"] = [round(float(p)*100, 2) for p in probs]
    result["action"] = [get_action(p) for p in probs]
    return result


if __name__ == "__main__":
    sample = pd.read_csv(BASE_DIR / "sample_data" / "fraud_batch_test.csv")
    print(predict_transaction(sample.iloc[0].to_dict()))
