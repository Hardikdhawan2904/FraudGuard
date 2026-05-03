import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from data.generator import generate_historical_transactions
from ml.train_pipeline import train_full_pipeline
from state import app_state
from routers import transactions, analytics, models, admin
from websocket.handler import websocket_transactions


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Generating synthetic transaction data (2000 transactions)...")
    historical = generate_historical_transactions(2000)
    app_state["transactions"] = historical
    fraud_count = sum(1 for t in historical if t["is_fraud"])
    print(f"Generated {len(historical)} transactions ({fraud_count} fraud, {fraud_count/len(historical)*100:.1f}%)")

    print("Training production ML pipeline (this may take ~60s)...")
    train_full_pipeline(historical)
    print("Pipeline training complete")

    app_state["models_trained"] = True
    print("Startup complete — FraudGuard API is ready")
    yield
    print("Shutting down...")


app = FastAPI(
    title="FraudGuard API",
    description="Credit Card Fraud Detection & Risk Intelligence",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(transactions.router)
app.include_router(analytics.router)
app.include_router(models.router)
app.include_router(admin.router)


@app.websocket("/ws/transactions")
async def ws_transactions(websocket: WebSocket):
    await websocket_transactions(websocket)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "transactions": len(app_state["transactions"]),
        "models_trained": app_state["models_trained"],
    }
