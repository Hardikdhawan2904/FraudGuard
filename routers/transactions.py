from fastapi import APIRouter, Query, HTTPException
from typing import Optional, List
from state import app_state

router = APIRouter(prefix="/api/transactions", tags=["transactions"])


@router.get("")
async def get_transactions(
    page: int = Query(1, ge=1),
    limit: int = Query(20, ge=1, le=100),
    risk_filter: str = Query("all"),
    search: Optional[str] = Query(None),
):
    transactions = app_state["transactions"]

    filtered = transactions

    if risk_filter == "fraud":
        filtered = [t for t in filtered if t["is_fraud"]]
    elif risk_filter == "safe":
        filtered = [t for t in filtered if not t["is_fraud"] and t["risk_score"] < 0.3]
    elif risk_filter == "suspicious":
        filtered = [t for t in filtered if t["risk_score"] >= 0.3 and not t["is_fraud"]]
    elif risk_filter == "high":
        filtered = [t for t in filtered if t["risk_score"] >= 0.7]

    if search:
        s = search.lower()
        filtered = [
            t for t in filtered
            if s in t["user_id"].lower()
            or s in t["merchant"].lower()
            or s in t["id"].lower()
            or s in t["location"]["city"].lower()
        ]

    total = len(filtered)
    start = (page - 1) * limit
    end = start + limit
    page_data = filtered[start:end]

    return {
        "data": page_data,
        "total": total,
        "page": page,
        "limit": limit,
        "total_pages": max(1, (total + limit - 1) // limit),
    }


@router.get("/stats")
async def get_stats():
    transactions = app_state["transactions"]
    total = len(transactions)
    fraud_count = sum(1 for t in transactions if t["is_fraud"])
    flagged_count = sum(1 for t in transactions if t["risk_score"] >= 0.7 and not t["is_fraud"])
    safe_count = total - fraud_count - flagged_count
    avg_risk = sum(t["risk_score"] for t in transactions) / total if total else 0
    total_amount = sum(t["amount"] for t in transactions if not t["is_fraud"])
    fraud_amount = sum(t["amount"] for t in transactions if t["is_fraud"])

    prev_total = max(1, int(total * 0.92))
    prev_fraud = max(0, int(fraud_count * 0.88))

    return {
        "total_transactions": total,
        "fraud_detected": fraud_count,
        "safe_transactions": safe_count,
        "flagged_transactions": flagged_count,
        "avg_risk_score": round(avg_risk, 4),
        "amount_protected": round(total_amount, 2),
        "fraud_amount": round(fraud_amount, 2),
        "fraud_rate": round(fraud_count / total * 100, 2) if total else 0,
        "changes": {
            "total_pct": round((total - prev_total) / prev_total * 100, 1),
            "fraud_pct": round((fraud_count - prev_fraud) / max(1, prev_fraud) * 100, 1),
        },
    }


@router.get("/{transaction_id}")
async def get_transaction(transaction_id: str):
    transactions = app_state["transactions"]
    tx = next((t for t in transactions if t["id"] == transaction_id), None)
    if not tx:
        raise HTTPException(status_code=404, detail="Transaction not found")
    return tx
