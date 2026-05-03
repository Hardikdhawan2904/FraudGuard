import base64
import csv
import io
from collections import defaultdict
from fastapi import APIRouter
from state import app_state

router = APIRouter(prefix="/api/admin", tags=["admin"])


@router.get("/flagged")
async def get_flagged():
    transactions = app_state["transactions"]
    flagged = [t for t in transactions if t["risk_score"] > 0.7]
    flagged.sort(key=lambda x: x["risk_score"], reverse=True)
    return {
        "data": flagged,
        "total": len(flagged),
        "critical": sum(1 for t in flagged if t["risk_score"] > 0.9),
        "high": sum(1 for t in flagged if 0.7 < t["risk_score"] <= 0.9),
    }


@router.get("/users")
async def get_users():
    transactions = app_state["transactions"]
    users: dict = defaultdict(lambda: {
        "total": 0,
        "fraud": 0,
        "total_amount": 0.0,
        "max_risk": 0.0,
        "locations": set(),
    })

    for tx in transactions:
        uid = tx["user_id"]
        users[uid]["total"] += 1
        users[uid]["total_amount"] += tx["amount"]
        if tx["is_fraud"]:
            users[uid]["fraud"] += 1
        if tx["risk_score"] > users[uid]["max_risk"]:
            users[uid]["max_risk"] = tx["risk_score"]
        users[uid]["locations"].add(tx["location"]["country"])

    result = []
    for uid, data in users.items():
        total = data["total"]
        fraud = data["fraud"]
        fraud_rate = round(fraud / total * 100, 2) if total else 0.0
        risk_level = "high" if data["max_risk"] > 0.7 else ("medium" if data["max_risk"] > 0.4 else "low")
        result.append({
            "user_id": uid,
            "transaction_count": total,
            "fraud_incidents": fraud,
            "fraud_rate": fraud_rate,
            "total_amount": round(data["total_amount"], 2),
            "max_risk_score": round(data["max_risk"], 4),
            "unique_countries": len(data["locations"]),
            "risk_level": risk_level,
        })

    result.sort(key=lambda x: x["max_risk_score"], reverse=True)
    return {"data": result, "total": len(result)}


@router.post("/export")
async def export_transactions():
    transactions = app_state["transactions"]
    output = io.StringIO()
    fieldnames = [
        "id", "user_id", "amount", "merchant", "merchant_category",
        "city", "country", "timestamp", "is_fraud", "risk_score",
        "risk_factors",
    ]
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    for tx in transactions:
        writer.writerow({
            "id": tx["id"],
            "user_id": tx["user_id"],
            "amount": tx["amount"],
            "merchant": tx["merchant"],
            "merchant_category": tx["merchant_category"],
            "city": tx["location"]["city"],
            "country": tx["location"]["country"],
            "timestamp": tx["timestamp"],
            "is_fraud": tx["is_fraud"],
            "risk_score": tx["risk_score"],
            "risk_factors": "|".join(tx.get("risk_factors", [])),
        })

    csv_bytes = output.getvalue().encode("utf-8")
    b64 = base64.b64encode(csv_bytes).decode("utf-8")
    return {"csv_base64": b64, "filename": "transactions_export.csv", "count": len(transactions)}
