"""
Realistic synthetic fraud dataset — production-grade, research-level.

Non-trivial by design:
- Four user types (conservative → business) with distinct spending profiles
- Four fraud types with overlapping characteristics
- Three hard-negative legitimate patterns (travel abroad, nightshift, bulk-small)
- Concept drift: card-testing ring emerges in last 30 days
- ~15% of legitimate transactions are hard negatives
"""
import random
import uuid
from datetime import datetime, timedelta
from typing import List, Dict, Any
import numpy as np

MERCHANT_CATEGORIES = ["retail", "food", "travel", "gas", "entertainment", "healthcare"]

MERCHANTS = {
    "retail":        ["Amazon", "Walmart", "Target", "Best Buy", "Costco", "Nordstrom", "eBay", "Etsy"],
    "food":          ["McDonald's", "Starbucks", "Uber Eats", "DoorDash", "Chipotle", "Grubhub", "Domino's"],
    "travel":        ["Delta Airlines", "Marriott", "Airbnb", "Expedia", "Hilton", "United", "Booking.com"],
    "gas":           ["Shell", "ExxonMobil", "BP", "Chevron", "Sunoco", "Marathon"],
    "entertainment": ["Netflix", "Spotify", "Steam", "AMC Theaters", "Ticketmaster", "PlayStation"],
    "healthcare":    ["CVS Pharmacy", "Walgreens", "Kaiser", "Aetna", "Blue Cross"],
}

CITIES = [
    {"city": "New York",     "country": "US"},
    {"city": "Los Angeles",  "country": "US"},
    {"city": "Chicago",      "country": "US"},
    {"city": "Houston",      "country": "US"},
    {"city": "Phoenix",      "country": "US"},
    {"city": "Philadelphia", "country": "US"},
    {"city": "San Antonio",  "country": "US"},
    {"city": "Dallas",       "country": "US"},
    {"city": "Seattle",      "country": "US"},
    {"city": "Miami",        "country": "US"},
    {"city": "London",       "country": "GB"},
    {"city": "Paris",        "country": "FR"},
    {"city": "Tokyo",        "country": "JP"},
    {"city": "Sydney",       "country": "AU"},
    {"city": "Toronto",      "country": "CA"},
    {"city": "Dubai",        "country": "AE"},
    {"city": "Singapore",    "country": "SG"},
    {"city": "Berlin",       "country": "DE"},
    {"city": "Mumbai",       "country": "IN"},
    {"city": "São Paulo",    "country": "BR"},
]
DOMESTIC_CITIES = [c for c in CITIES if c["country"] == "US"]
FOREIGN_CITIES  = [c for c in CITIES if c["country"] != "US"]

MERCHANT_RISK = {
    "retail": 0.10, "food": 0.15, "travel": 0.35,
    "gas": 0.25, "entertainment": 0.20, "healthcare": 0.10,
}

USER_IDS = [f"USR_{str(i).zfill(5)}" for i in range(1, 201)]

_rng = random.Random(42)
USER_TYPE_MAP: Dict[str, str] = {}
USER_PROFILE:  Dict[str, Dict] = {}
USER_HOME:     Dict[str, Dict] = {}

_type_weights = [0.50, 0.30, 0.15, 0.05]
_type_names   = ["conservative", "moderate", "high_spender", "business"]
_type_params  = {
    "conservative": {"mean": 55,  "std": 30},
    "moderate":     {"mean": 160, "std": 80},
    "high_spender": {"mean": 450, "std": 220},
    "business":     {"mean": 950, "std": 450},
}

for uid in USER_IDS:
    utype = _rng.choices(_type_names, weights=_type_weights, k=1)[0]
    USER_TYPE_MAP[uid] = utype
    USER_PROFILE[uid]  = _type_params[utype].copy()
    USER_HOME[uid]     = _rng.choice(DOMESTIC_CITIES)


_HOUR_WEIGHTS = [
    1, 1, 1, 1, 2, 4,
    5, 7, 9, 10, 10, 10,
    10, 10, 9, 9, 9, 10,
    11, 13, 13, 11, 7, 3,
]

def _sample_hour() -> int:
    return random.choices(range(24), weights=_HOUR_WEIGHTS, k=1)[0]

def _fraud_hour() -> int:
    weights = [5, 4, 4, 4, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4, 5, 5, 5, 5]
    return random.choices(range(24), weights=weights, k=1)[0]


def _risk_factors(amount, hour, is_foreign, cat, velocity_1h, velocity_24h, loc_changed, dev_z):
    factors = []
    if dev_z > 2.5:
        factors.append("High deviation from user mean")
    if dev_z > 1.5:
        factors.append("Unusual spend for user")
    if amount > 1000:
        factors.append("High amount")
    if 1 <= hour <= 5:
        factors.append("Unusual hour (1-5 AM)")
    if is_foreign:
        factors.append("Foreign transaction")
    if loc_changed:
        factors.append("Location change detected")
    if velocity_1h >= 3:
        factors.append("Unusual transaction velocity")
    if velocity_24h >= 8:
        factors.append("High 24h transaction frequency")
    if cat == "travel":
        factors.append("High-risk merchant category")
    return factors


def _rule_risk_score(is_fraud, amount, hour, is_foreign, cat, v1h, v24h, loc_changed, dev_z):
    s = 0.04
    if dev_z > 3:    s += 0.22
    elif dev_z > 2:  s += 0.12
    elif dev_z > 1:  s += 0.06
    if amount > 2000: s += 0.20
    elif amount > 800: s += 0.11
    if 1 <= hour <= 4: s += 0.18
    elif hour in (0, 5, 23): s += 0.08
    if is_foreign:  s += 0.14
    if loc_changed: s += 0.08
    s += MERCHANT_RISK.get(cat, 0.15) * 0.35
    if v1h >= 3:  s += 0.15
    if v24h >= 8: s += 0.10
    s += random.gauss(0, 0.04)
    s = max(0.02, min(0.97, s))
    if is_fraud:
        s = max(s, 0.48 + random.uniform(0, 0.48))
    return round(s, 4)


# ── Fraud generators ──────────────────────────────────────────────────────────

def _make_card_testing_fraud(uid, ts, user_home):
    amount = round(random.uniform(0.50, 19.99), 2)
    hour   = random.randint(0, 23)
    loc    = random.choice(CITIES)
    cat    = random.choice(MERCHANT_CATEGORIES)
    return amount, hour, loc, cat

def _make_account_takeover(uid, ts, user_home, profile):
    multiplier = random.uniform(2.5, 8.0)
    amount     = round(profile["mean"] * multiplier + random.gauss(0, profile["std"]), 2)
    amount     = max(50.0, amount)
    hour       = _fraud_hour()
    loc        = random.choice(FOREIGN_CITIES) if random.random() < 0.70 else random.choice(CITIES)
    cat        = random.choice(["travel", "retail", "gas", "entertainment"])
    return amount, hour, loc, cat

def _make_gradual_fraud(uid, ts, user_home, profile):
    multiplier = random.uniform(1.4, 2.8)
    amount     = round(profile["mean"] * multiplier + random.gauss(0, profile["std"] * 0.5), 2)
    amount     = max(5.0, amount)
    hour       = _sample_hour()
    loc        = random.choice(DOMESTIC_CITIES) if random.random() < 0.6 else user_home
    cat        = random.choice(MERCHANT_CATEGORIES)
    return amount, hour, loc, cat

def _make_impersonation_fraud(uid, ts, user_home, profile):
    amount = max(1.0, round(random.gauss(profile["mean"], profile["std"] * 0.6), 2))
    hour   = _sample_hour()
    loc    = user_home
    cat    = random.choice(MERCHANT_CATEGORIES)
    return amount, hour, loc, cat


# ── Hard-negative legitimate generators ──────────────────────────────────────

def _make_legit_travel_abroad(uid, ts, home, profile):
    """Business traveler: large foreign purchase, daytime, legitimate."""
    amount = round(profile["mean"] * random.uniform(1.5, 3.2) + random.gauss(0, profile["std"] * 0.3), 2)
    amount = max(30.0, amount)
    hour   = random.randint(9, 17)
    loc    = random.choice(FOREIGN_CITIES)
    cat    = random.choice(["travel", "entertainment", "retail"])
    return amount, hour, loc, cat

def _make_legit_nightshift(uid, ts, home, profile):
    """Night-shift worker: normal small amount, home city, late night."""
    amount = max(2.0, round(abs(random.gauss(profile["mean"] * 0.35, profile["std"] * 0.2)), 2))
    hour   = random.choice([22, 23, 0, 1, 2, 3, 4])
    loc    = home if random.random() < 0.85 else random.choice(DOMESTIC_CITIES)
    cat    = random.choice(["food", "gas"])
    return amount, hour, loc, cat

def _make_legit_bulk_small(uid, ts, home, profile):
    """Rapid micro-purchases (coffee + gas + lunch): tiny amounts, home city."""
    amount = round(random.uniform(2.0, 28.0), 2)
    hour   = random.randint(7, 20)
    loc    = home
    cat    = random.choice(["food", "gas", "retail"])
    return amount, hour, loc, cat


# ── Main generator ────────────────────────────────────────────────────────────

def generate_historical_transactions(count: int = 8000) -> List[Dict[str, Any]]:
    """
    Generate realistic synthetic transactions over 120 days:
    - Concept drift in last 30 days (card-testing ring)
    - Hard-negative legitimate patterns (15% of legit)
    - Forward-only velocity tracking (no leakage)
    """
    now        = datetime.utcnow()
    TOTAL_DAYS = 120
    DRIFT_DAYS = 30

    timestamps = sorted([
        now - timedelta(days=random.uniform(0, TOTAL_DAYS),
                        seconds=random.randint(0, 86400))
        for _ in range(count)
    ])

    drift_cutoff = now - timedelta(days=DRIFT_DAYS)

    user_tx_ts:    Dict[str, List[float]] = {uid: [] for uid in USER_IDS}
    user_last_loc: Dict[str, str]         = {}

    transactions: List[Dict] = []

    for ts in timestamps:
        uid     = random.choice(USER_IDS)
        profile = USER_PROFILE[uid]
        home    = USER_HOME[uid]

        in_drift = ts >= drift_cutoff

        base_rate = {"conservative": 0.09, "moderate": 0.10,
                     "high_spender": 0.11, "business": 0.12}[USER_TYPE_MAP[uid]]
        if in_drift:
            base_rate = min(base_rate * 1.4, 0.50)

        is_fraud      = random.random() < base_rate
        hard_neg_type = "none"

        if is_fraud:
            weights = [0.40, 0.25, 0.20, 0.15] if in_drift else [0.20, 0.35, 0.30, 0.15]
            fraud_type = random.choices(
                ["card_testing", "account_takeover", "gradual_fraud", "impersonation"],
                weights=weights,
            )[0]
            if fraud_type == "card_testing":
                amount, hour, loc, cat = _make_card_testing_fraud(uid, ts, home)
            elif fraud_type == "account_takeover":
                amount, hour, loc, cat = _make_account_takeover(uid, ts, home, profile)
            elif fraud_type == "gradual_fraud":
                amount, hour, loc, cat = _make_gradual_fraud(uid, ts, home, profile)
            else:
                amount, hour, loc, cat = _make_impersonation_fraud(uid, ts, home, profile)
        else:
            fraud_type = "legitimate"
            if random.random() < 0.15:
                hard_neg_type = random.choices(
                    ["travel_abroad", "nightshift", "bulk_small"],
                    weights=[0.40, 0.35, 0.25],
                )[0]
                if hard_neg_type == "travel_abroad":
                    amount, hour, loc, cat = _make_legit_travel_abroad(uid, ts, home, profile)
                elif hard_neg_type == "nightshift":
                    amount, hour, loc, cat = _make_legit_nightshift(uid, ts, home, profile)
                else:
                    amount, hour, loc, cat = _make_legit_bulk_small(uid, ts, home, profile)
            else:
                if random.random() < 0.08:
                    amount = round(profile["mean"] * random.uniform(2.0, 4.0), 2)
                else:
                    amount = max(0.5, round(random.gauss(profile["mean"], profile["std"]), 2))
                hour = int(ts.hour) if random.random() < 0.7 else _sample_hour()
                loc  = home if random.random() < 0.72 else random.choice(DOMESTIC_CITIES)
                if random.random() < 0.05:
                    loc = random.choice(FOREIGN_CITIES)
                cat = random.choice(MERCHANT_CATEGORIES)

        ts_epoch     = ts.timestamp()
        history      = user_tx_ts[uid]
        v_1h         = sum(1 for t in history if t >= ts_epoch - 3600)
        v_24h        = sum(1 for t in history if t >= ts_epoch - 86400)
        time_since_h = (ts_epoch - history[-1]) / 3600.0 if history else 168.0

        last_city   = user_last_loc.get(uid)
        loc_changed = (last_city is not None and last_city != loc["city"])

        is_foreign = loc["country"] != "US"
        dev_z      = (amount - profile["mean"]) / (profile["std"] + 1e-6)
        amount_z   = float(np.clip(dev_z, -6.0, 6.0))

        risk_factors = _risk_factors(amount, hour, is_foreign, cat, v_1h, v_24h, loc_changed, dev_z)
        risk_score   = _rule_risk_score(is_fraud, amount, hour, is_foreign, cat, v_1h, v_24h, loc_changed, dev_z)

        merchant = random.choice(MERCHANTS[cat])
        ts_adj   = ts.replace(hour=hour, minute=random.randint(0, 59))

        tx = {
            "id":                   str(uuid.uuid4()),
            "user_id":              uid,
            "amount":               round(max(0.01, amount), 2),
            "merchant":             merchant,
            "merchant_category":    cat,
            "location":             loc,
            "timestamp":            ts_adj.isoformat(),
            "is_fraud":             is_fraud,
            "risk_score":           risk_score,
            "risk_factors":         risk_factors,
            "hour":                 hour,
            "is_foreign":           is_foreign,
            "velocity":             v_1h,
            "velocity_24h":         v_24h,
            "location_change_flag": loc_changed,
            "amount_z_score":       round(amount_z, 4),
            "fraud_type":           fraud_type,
            "hard_negative_type":   hard_neg_type,
            "in_drift_window":      in_drift,
        }

        transactions.append(tx)
        history.append(ts_epoch)
        user_last_loc[uid] = loc["city"]

    transactions.sort(key=lambda x: x["timestamp"], reverse=True)
    return transactions


def generate_realtime_transaction() -> Dict[str, Any]:
    uid     = random.choice(USER_IDS)
    profile = USER_PROFILE[uid]
    home    = USER_HOME[uid]
    now     = datetime.utcnow()
    hour    = now.hour

    base_rate = {"conservative": 0.09, "moderate": 0.10,
                 "high_spender": 0.11, "business": 0.12}
    is_fraud  = random.random() < base_rate[USER_TYPE_MAP[uid]]

    if is_fraud:
        fraud_type = random.choices(
            ["card_testing", "account_takeover", "gradual_fraud", "impersonation"],
            weights=[0.20, 0.35, 0.30, 0.15],
        )[0]
        if fraud_type == "card_testing":
            amount, hour, loc, cat = _make_card_testing_fraud(uid, now, home)
        elif fraud_type == "account_takeover":
            amount, hour, loc, cat = _make_account_takeover(uid, now, home, profile)
        elif fraud_type == "gradual_fraud":
            amount, hour, loc, cat = _make_gradual_fraud(uid, now, home, profile)
        else:
            amount, hour, loc, cat = _make_impersonation_fraud(uid, now, home, profile)
    else:
        fraud_type = "legitimate"
        amount = max(0.5, round(random.gauss(profile["mean"], profile["std"]), 2))
        loc    = home if random.random() < 0.72 else random.choice(DOMESTIC_CITIES)
        cat    = random.choice(MERCHANT_CATEGORIES)

    is_foreign  = loc["country"] != "US"
    dev_z       = (amount - profile["mean"]) / (profile["std"] + 1e-6)
    amount_z    = float(np.clip(dev_z, -6.0, 6.0))
    v_1h        = random.randint(0, 3)
    v_24h       = random.randint(0, 6)
    loc_changed = random.random() < 0.15

    risk_factors = _risk_factors(amount, hour, is_foreign, cat, v_1h, v_24h, loc_changed, dev_z)
    risk_score   = _rule_risk_score(is_fraud, amount, hour, is_foreign, cat, v_1h, v_24h, loc_changed, dev_z)

    return {
        "id":                   str(uuid.uuid4()),
        "user_id":              uid,
        "amount":               round(max(0.01, amount), 2),
        "merchant":             random.choice(MERCHANTS[cat]),
        "merchant_category":    cat,
        "location":             loc,
        "timestamp":            now.isoformat(),
        "is_fraud":             is_fraud,
        "risk_score":           risk_score,
        "risk_factors":         risk_factors,
        "hour":                 hour,
        "is_foreign":           is_foreign,
        "velocity":             v_1h,
        "velocity_24h":         v_24h,
        "location_change_flag": loc_changed,
        "amount_z_score":       round(amount_z, 4),
        "fraud_type":           fraud_type,
        "hard_negative_type":   "none",
        "in_drift_window":      False,
    }
