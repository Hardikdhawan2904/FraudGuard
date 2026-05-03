"""Thin compatibility shim — delegates to train_pipeline."""
from ml.train_pipeline import train_full_pipeline, predict_transaction, get_pipeline_state

def train_models(transactions):
    return train_full_pipeline(transactions)

def predict(tx):
    return predict_transaction(tx)

def get_models():
    state = get_pipeline_state()
    return {
        "lr":  state.get("models", {}).get("logistic_regression"),
        "rf":  state.get("models", {}).get("random_forest"),
        "iso": state.get("models", {}).get("isolation_forest"),
        "scaler": state.get("scaler"),
        "trained": bool(state),
    }
