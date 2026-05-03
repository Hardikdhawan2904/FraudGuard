from fastapi import APIRouter
from datetime import datetime, timedelta
from collections import defaultdict
from state import app_state

router = APIRouter(prefix="/api/analytics", tags=["analytics"])


@router.get("/fraud-rate")
async def get_fraud_rate():
    transactions = app_state["transactions"]
    now = datetime.utcnow()
    daily: dict = defaultdict(lambda: {"total": 0, "fraudulent": 0})

    for tx in transactions:
        try:
            ts = datetime.fromisoformat(tx["timestamp"])
        except Exception:
            continue
        days_ago = (now - ts).days
        if days_ago > 30:
            continue
        date_key = (now - timedelta(days=days_ago)).strftime("%Y-%m-%d")
        daily[date_key]["total"] += 1
        if tx["is_fraud"]:
            daily[date_key]["fraudulent"] += 1

    result = []
    for i in range(30, -1, -1):
        date = (now - timedelta(days=i)).strftime("%Y-%m-%d")
        d = daily.get(date, {"total": 0, "fraudulent": 0})
        total = d["total"]
        fraudulent = d["fraudulent"]
        fraud_rate = round(fraudulent / total * 100, 2) if total > 0 else 0.0
        result.append({
            "date": date,
            "total": total,
            "fraudulent": fraudulent,
            "fraud_rate": fraud_rate,
        })

    return result


@router.get("/amount-distribution")
async def get_amount_distribution():
    transactions = app_state["transactions"]
    buckets = [
        (0, 25, "$0-25"),
        (25, 50, "$25-50"),
        (50, 100, "$50-100"),
        (100, 200, "$100-200"),
        (200, 500, "$200-500"),
        (500, 1000, "$500-1k"),
        (1000, 2000, "$1k-2k"),
        (2000, float("inf"), "$2k+"),
    ]
    result = []
    for low, high, label in buckets:
        bucket_txs = [
            t for t in transactions
            if low <= t["amount"] < high
        ]
        fraud_in_bucket = sum(1 for t in bucket_txs if t["is_fraud"])
        result.append({
            "bucket": label,
            "count": len(bucket_txs),
            "fraud_count": fraud_in_bucket,
        })
    return result


@router.get("/hourly-pattern")
async def get_hourly_pattern():
    transactions = app_state["transactions"]
    hourly: dict = defaultdict(lambda: {"count": 0, "fraud_count": 0})
    for tx in transactions:
        h = tx.get("hour", 0)
        hourly[h]["count"] += 1
        if tx["is_fraud"]:
            hourly[h]["fraud_count"] += 1

    return [
        {
            "hour": h,
            "count": hourly[h]["count"],
            "fraud_count": hourly[h]["fraud_count"],
        }
        for h in range(24)
    ]


@router.get("/top-merchants")
async def get_top_merchants():
    transactions = app_state["transactions"]
    merchants: dict = defaultdict(lambda: {"transaction_count": 0, "fraud_count": 0, "category": ""})
    for tx in transactions:
        m = tx["merchant"]
        merchants[m]["transaction_count"] += 1
        merchants[m]["category"] = tx["merchant_category"]
        if tx["is_fraud"]:
            merchants[m]["fraud_count"] += 1

    result = []
    for merchant, data in merchants.items():
        total = data["transaction_count"]
        fraud = data["fraud_count"]
        fraud_rate = round(fraud / total * 100, 2) if total > 0 else 0.0
        result.append({
            "merchant": merchant,
            "transaction_count": total,
            "fraud_count": fraud,
            "fraud_rate": fraud_rate,
            "category": data["category"],
        })

    result.sort(key=lambda x: x["fraud_rate"], reverse=True)
    return result[:15]


@router.get("/geo-distribution")
async def get_geo_distribution():
    transactions = app_state["transactions"]
    countries: dict = defaultdict(lambda: {"count": 0, "fraud_count": 0})
    for tx in transactions:
        c = tx["location"]["country"]
        countries[c]["count"] += 1
        if tx["is_fraud"]:
            countries[c]["fraud_count"] += 1

    result = []
    for country, data in countries.items():
        result.append({
            "country": country,
            "count": data["count"],
            "fraud_count": data["fraud_count"],
            "fraud_rate": round(data["fraud_count"] / data["count"] * 100, 2) if data["count"] > 0 else 0.0,
        })

    result.sort(key=lambda x: x["fraud_count"], reverse=True)
    return result
