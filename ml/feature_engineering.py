"""
Feature engineering — 23 features, zero data leakage.

User-level stats (mean, std, frequency) are always computed
from training data only and passed in via user_stats dict.
Velocity and location features use a forward-only chronological scan.
New behavioral features: rolling means/std, EMA, category entropy,
location switch frequency, category deviation.
"""
import numpy as np
from datetime import datetime
from math import log2
from collections import Counter, deque
from typing import Dict, List, Any

MERCHANT_RISK = {
    "retail": 0.10, "food": 0.15, "travel": 0.35,
    "gas": 0.25, "entertainment": 0.20, "healthcare": 0.10,
}

FEATURE_NAMES = [
    # Amount
    "amount_log",
    "amount_normalized",
    "amount_z_score",
    # Time
    "hour_sin",
    "hour_cos",
    "is_weekend",
    # Context
    "is_foreign",
    "merchant_risk",
    "location_change_flag",
    # Velocity
    "transactions_in_last_1h",
    "transactions_in_last_24h",
    "time_since_last_tx_hours",
    # User behavioral
    "avg_amount_per_user",
    "transaction_frequency",
    "deviation_from_user_mean",
    # Raw velocity (from generator)
    "raw_velocity_1h",
    # Behavioral sequence features (7)
    "rolling_mean_5",
    "rolling_mean_10",
    "rolling_std_5",
    "ema_amount",
    "merchant_cat_entropy",
    "location_switch_freq",
    "merchant_cat_deviation",
    # Advanced behavioral features (4 new)
    "user_spending_volatility",
    "merchant_familiarity",
    "location_rarity",
    "session_burst_score",
]

FEATURE_DESCRIPTIONS = {
    "amount_log":               "Transaction amount (log-scaled)",
    "amount_normalized":        "Amount relative to dataset maximum",
    "amount_z_score":           "Standard deviations from user's typical spend",
    "hour_sin":                 "Time of day (sine component)",
    "hour_cos":                 "Time of day (cosine component)",
    "is_weekend":               "Weekend transaction flag",
    "is_foreign":               "Foreign country transaction",
    "merchant_risk":            "Merchant category risk score",
    "location_change_flag":     "Location changed from last transaction",
    "transactions_in_last_1h":  "Transaction count in last 1 hour",
    "transactions_in_last_24h": "Transaction count in last 24 hours",
    "time_since_last_tx_hours": "Hours since user's last transaction",
    "avg_amount_per_user":      "User's average transaction amount (train stats)",
    "transaction_frequency":    "User transaction frequency (train stats)",
    "deviation_from_user_mean": "Amount deviation from user mean (σ-normalised)",
    "raw_velocity_1h":          "Raw 1-hour velocity from generator",
    "rolling_mean_5":           "Mean of user's last 5 transaction amounts (normalized)",
    "rolling_mean_10":          "Mean of user's last 10 transaction amounts (normalized)",
    "rolling_std_5":            "Std dev of user's last 5 amounts (normalized)",
    "ema_amount":               "Exponential moving average of spending (α=0.3, normalized)",
    "merchant_cat_entropy":     "Entropy of user's recent merchant category distribution",
    "location_switch_freq":     "Fraction of recent transactions with location change",
    "merchant_cat_deviation":   "Whether current category deviates from user's typical pattern",
    "user_spending_volatility": "Std dev of user's last 10 amounts (normalized by user history std)",
    "merchant_familiarity":     "Fraction of recent transactions in same merchant category (habit signal)",
    "location_rarity":          "How unusual this location is for the user (1 - location frequency)",
    "session_burst_score":      "Transaction count in last 15 minutes, normalized (session intensity)",
}


def compute_user_stats(transactions: List[Dict]) -> Dict[str, Any]:
    """
    Compute per-user aggregate statistics.
    MUST be called only on training data to avoid leakage.
    """
    user_amounts: Dict[str, List[float]] = {}
    all_amounts: List[float] = []

    for tx in transactions:
        uid = tx["user_id"]
        amt = float(tx["amount"])
        user_amounts.setdefault(uid, []).append(amt)
        all_amounts.append(amt)

    stats: Dict[str, Any] = {}
    for uid, amounts in user_amounts.items():
        arr = np.array(amounts)
        stats[uid] = {
            "mean":  float(np.mean(arr)),
            "std":   float(np.std(arr) + 1e-8),
            "count": len(arr),
            "max":   float(np.max(arr)),
        }

    all_arr = np.array(all_amounts) if all_amounts else np.array([100.0])
    stats["__global__"] = {
        "mean":  float(np.mean(all_arr)),
        "std":   float(np.std(all_arr) + 1e-8),
        "count": len(all_amounts),
        "max":   float(np.max(all_arr)),
    }
    return stats


def compute_velocity_features(transactions: List[Dict]) -> Dict[str, Dict]:
    """
    Forward-only chronological scan to compute per-transaction:
    - transactions_in_last_1h
    - transactions_in_last_24h
    - time_since_last_tx_hours
    - location_change_flag (city changed from user's previous transaction)
    - rolling_amounts_5: last 5 transaction amounts (before this tx)
    - rolling_amounts_10: last 10 transaction amounts (before this tx)
    - recent_cats: last 10 merchant categories (before this tx)
    - recent_loc_changes: last 10 location change bools (before this tx)
    - ema_amount_raw: EMA value BEFORE updating with this tx's amount

    No future data is used — each transaction only sees prior ones.
    """
    sorted_txs = sorted(transactions, key=lambda x: x["timestamp"])

    user_ts_list:    Dict[str, List[float]] = {}  # uid -> [epoch timestamps]
    user_last_city:  Dict[str, str]         = {}  # uid -> last city name

    # Per-user deques for behavioral features
    user_recent_amounts:     Dict[str, deque] = {}  # deque(maxlen=10)
    user_recent_cats:        Dict[str, deque] = {}  # deque(maxlen=10)
    user_recent_loc_changes: Dict[str, deque] = {}  # deque(maxlen=10)
    user_ema:                Dict[str, float] = {}  # current EMA
    user_recent_cities:      Dict[str, deque] = {}  # deque(maxlen=20) for location_rarity

    velocity_map: Dict[str, Dict] = {}

    EMA_ALPHA = 0.3

    for tx in sorted_txs:
        uid = tx["user_id"]
        try:
            ts_epoch = datetime.fromisoformat(tx["timestamp"]).timestamp()
        except Exception:
            ts_epoch = 0.0

        amount       = float(tx.get("amount", 0.0))
        cat          = tx.get("merchant_category", "retail")
        current_city = tx.get("location", {}).get("city", "")

        history = user_ts_list.get(uid, [])

        last_1h    = sum(1 for t in history if t >= ts_epoch - 3600)
        last_24h   = sum(1 for t in history if t >= ts_epoch - 86400)
        time_since = (ts_epoch - history[-1]) / 3600.0 if history else 168.0

        last_city   = user_last_city.get(uid)
        loc_changed = 1.0 if (last_city is not None and last_city != current_city) else 0.0

        # Initialize user deques if first time seen
        if uid not in user_recent_amounts:
            user_recent_amounts[uid]     = deque(maxlen=10)
            user_recent_cats[uid]        = deque(maxlen=10)
            user_recent_loc_changes[uid] = deque(maxlen=10)
            user_recent_cities[uid]      = deque(maxlen=20)
            user_ema[uid]                = 0.0  # will be initialized on first tx

        # Snapshot state BEFORE appending this transaction (forward-only)
        ra_snapshot   = list(user_recent_amounts[uid])
        rc_snapshot   = list(user_recent_cats[uid])
        rlc_snapshot  = list(user_recent_loc_changes[uid])
        rloc_snapshot = list(user_recent_cities[uid])
        ema_snapshot  = float(user_ema[uid])
        burst_15m     = sum(1 for t in history if t >= ts_epoch - 900)

        velocity_map[tx["id"]] = {
            "transactions_in_last_1h":  last_1h,
            "transactions_in_last_24h": last_24h,
            "time_since_last_tx_hours": min(time_since, 720.0),
            "location_change_flag":     loc_changed,
            "rolling_amounts_5":        ra_snapshot[-5:],
            "rolling_amounts_10":       ra_snapshot,
            "recent_cats":              rc_snapshot,
            "recent_loc_changes":       rlc_snapshot,
            "ema_amount_raw":           ema_snapshot,
            "recent_cities":            rloc_snapshot,
            "burst_15m":                burst_15m,
        }

        # Update EMA: first transaction seeds with amount, subsequent update normally
        if len(user_recent_amounts[uid]) == 0:
            user_ema[uid] = amount
        else:
            user_ema[uid] = EMA_ALPHA * amount + (1 - EMA_ALPHA) * user_ema[uid]

        # Append AFTER snapshot (forward-only, no leakage)
        user_recent_amounts[uid].append(amount)
        user_recent_cats[uid].append(cat)
        user_recent_loc_changes[uid].append(loc_changed)
        user_recent_cities[uid].append(current_city)

        user_ts_list.setdefault(uid, []).append(ts_epoch)
        user_last_city[uid] = current_city

    return velocity_map


def extract_features(
    tx: Dict,
    user_stats: Dict,
    velocity_map: Dict = None,
) -> np.ndarray:
    uid = tx["user_id"]
    u   = user_stats.get(uid) or user_stats["__global__"]
    g   = user_stats["__global__"]

    amount = float(tx.get("amount", 100))
    hour   = int(tx.get("hour", 12))
    cat    = tx.get("merchant_category", "retail")

    # Amount features
    amount_log        = float(np.log1p(amount))
    amount_normalized = min(amount / (g["max"] + 1e-8), 1.0)
    amount_z          = float(np.clip(tx.get("amount_z_score",
                            (amount - u["mean"]) / u["std"]), -6.0, 6.0))

    # Time features
    hour_sin   = float(np.sin(2 * np.pi * hour / 24))
    hour_cos   = float(np.cos(2 * np.pi * hour / 24))
    try:
        ts_dt      = datetime.fromisoformat(tx["timestamp"])
        is_weekend = 1.0 if ts_dt.weekday() >= 5 else 0.0
    except Exception:
        is_weekend = 0.0

    # Context features
    is_foreign    = 1.0 if tx.get("is_foreign", False) else 0.0
    merchant_risk = MERCHANT_RISK.get(cat, 0.15)

    # Velocity / location from precomputed map
    tx_id = tx.get("id", "")
    if velocity_map and tx_id in velocity_map:
        v = velocity_map[tx_id]
        last_1h        = min(float(v["transactions_in_last_1h"])  / 10.0, 1.0)
        last_24h       = min(float(v["transactions_in_last_24h"]) / 30.0, 1.0)
        time_since     = min(v["time_since_last_tx_hours"]        / 720.0, 1.0)
        loc_changed    = float(v["location_change_flag"])

        # ── New behavioral features from velocity_map ─────────────────────────
        ra5 = v.get("rolling_amounts_5", [])
        ra10 = v.get("rolling_amounts_10", [])

        # rolling_mean_5
        if ra5:
            rolling_mean_5 = min(float(np.mean(ra5)) / (u["mean"] + 1e-8), 3.0)
        else:
            rolling_mean_5 = 1.0

        # rolling_mean_10
        if ra10:
            rolling_mean_10 = min(float(np.mean(ra10)) / (u["mean"] + 1e-8), 3.0)
        else:
            rolling_mean_10 = 1.0

        # rolling_std_5
        if len(ra5) >= 2:
            rolling_std_5 = min(float(np.std(ra5)) / (u["std"] + 1e-8), 3.0)
        else:
            rolling_std_5 = 0.0

        # ema_amount
        ema_raw = v.get("ema_amount_raw", u["mean"])
        if ema_raw == 0.0:
            ema_raw = u["mean"]
        ema_amount = min(float(ema_raw) / (u["mean"] + 1e-8), 3.0)

        # merchant_cat_entropy
        rcats = v.get("recent_cats", [])
        if rcats:
            counts = Counter(rcats)
            total = len(rcats)
            entropy = -sum((c / total) * log2(c / total + 1e-9) for c in counts.values())
            merchant_cat_entropy = float(entropy / log2(6))
        else:
            merchant_cat_entropy = 0.0

        # location_switch_freq
        rlc = v.get("recent_loc_changes", [])
        location_switch_freq = float(np.mean(rlc)) if rlc else 0.0

        # merchant_cat_deviation
        current_cat = tx.get("merchant_category", "retail")
        if rcats:
            modal_cat = Counter(rcats).most_common(1)[0][0]
            merchant_cat_deviation = 0.0 if current_cat == modal_cat else 1.0
        else:
            merchant_cat_deviation = 0.0

        # user_spending_volatility: std of last 10 amounts, normalized by user std
        user_spending_volatility = (
            min(float(np.std(ra10)) / (u["std"] + 1e-8), 3.0) if len(ra10) >= 2 else 0.0
        )

        # merchant_familiarity: fraction of recent cats matching current category
        if rcats:
            merchant_familiarity = float(sum(1 for c in rcats if c == current_cat)) / len(rcats)
        else:
            merchant_familiarity = 1.0 / 6.0  # uniform prior (6 categories)

        # location_rarity: 1 - frequency of current city in recent city history
        loc_field = tx.get("location", {})
        current_city_str = loc_field.get("city", "") if isinstance(loc_field, dict) else ""
        rloc_cities = v.get("recent_cities", [])
        if rloc_cities:
            loc_count = sum(1 for loc in rloc_cities if loc == current_city_str)
            location_rarity = 1.0 - float(loc_count) / float(len(rloc_cities))
        else:
            location_rarity = 0.5  # unknown location → neutral prior

        # session_burst_score: transactions in last 15 min, normalized
        session_burst_score = min(float(v.get("burst_15m", 0)) / 5.0, 1.0)

    else:
        # Real-time prediction fallback — no velocity_map entry
        raw_v       = int(tx.get("velocity", 0))
        last_1h     = min(float(raw_v) / 10.0, 1.0)
        last_24h    = min(float(tx.get("velocity_24h", raw_v)) / 30.0, 1.0)
        time_since  = 0.5
        loc_changed = 1.0 if tx.get("location_change_flag", False) else 0.0

        # Defaults for new features when no history available
        rolling_mean_5           = 1.0
        rolling_mean_10          = 1.0
        rolling_std_5            = 0.0
        ema_amount               = 1.0
        merchant_cat_entropy     = 0.5
        location_switch_freq     = 0.0
        merchant_cat_deviation   = 0.0
        user_spending_volatility = 0.0
        merchant_familiarity     = 1.0 / 6.0
        location_rarity          = 0.5
        session_burst_score      = 0.0

    # User behavioral features (train-stats only)
    avg_amount  = min(u["mean"] / 5000.0, 1.0)
    frequency   = min(float(u["count"]) / 300.0, 1.0)
    deviation   = float(np.clip((amount - u["mean"]) / u["std"], -6.0, 6.0))

    raw_v_1h = min(float(tx.get("velocity", 0)) / 10.0, 1.0)

    return np.array([
        amount_log,
        amount_normalized,
        amount_z,
        hour_sin,
        hour_cos,
        is_weekend,
        is_foreign,
        merchant_risk,
        loc_changed,
        last_1h,
        last_24h,
        time_since,
        avg_amount,
        frequency,
        deviation,
        raw_v_1h,
        # Behavioral sequence features
        rolling_mean_5,
        rolling_mean_10,
        rolling_std_5,
        ema_amount,
        merchant_cat_entropy,
        location_switch_freq,
        merchant_cat_deviation,
        # Advanced behavioral features
        user_spending_volatility,
        merchant_familiarity,
        location_rarity,
        session_burst_score,
    ], dtype=np.float64)


def extract_feature_matrix(
    transactions: List[Dict],
    user_stats: Dict,
    velocity_map: Dict = None,
) -> np.ndarray:
    rows = [extract_features(tx, user_stats, velocity_map) for tx in transactions]
    return np.array(rows, dtype=np.float64)


def explain_prediction(tx: Dict, fraud_probability: float, feature_vec: np.ndarray) -> str:
    """Return a human-readable explanation of the prediction."""
    lines = []
    amount  = float(tx.get("amount", 0))
    hour    = int(tx.get("hour", 12))
    dev_z   = float(tx.get("amount_z_score", 0))
    v_1h    = int(tx.get("velocity", 0))
    v_24h   = int(tx.get("velocity_24h", 0))
    foreign = tx.get("is_foreign", False)
    loc_chg = tx.get("location_change_flag", False)

    if dev_z > 2.5:
        lines.append(f"High deviation from normal behaviour ({dev_z:.1f}σ above user average)")
    elif dev_z > 1.5:
        lines.append(f"Spend above typical user pattern ({dev_z:.1f}σ)")
    if v_1h >= 3:
        lines.append(f"Unusual transaction velocity ({v_1h} txns in last hour)")
    if v_24h >= 8:
        lines.append(f"High 24-hour activity ({v_24h} transactions today)")
    if 1 <= hour <= 5:
        lines.append(f"Transaction at unusual hour ({hour}:00 AM)")
    if foreign:
        lines.append("Foreign-country transaction")
    if loc_chg:
        lines.append("Location changed from previous transaction")
    if amount > 1000:
        lines.append(f"High transaction amount (${amount:,.2f})")

    # New behavioral feature explanations
    if len(feature_vec) > 16:
        rolling_mean_5       = float(feature_vec[16])
        merchant_cat_entropy = float(feature_vec[20])
        if rolling_mean_5 > 1.5:
            lines.append(f"Recent spending significantly above user baseline (rolling avg ratio: {rolling_mean_5:.2f}x)")
        if merchant_cat_entropy > 0.7:
            lines.append(f"Unusually diverse merchant category pattern (entropy: {merchant_cat_entropy:.2f})")
    if len(feature_vec) > 23:
        user_spending_volatility = float(feature_vec[23])
        merchant_familiarity     = float(feature_vec[24])
        location_rarity          = float(feature_vec[25])
        session_burst_score      = float(feature_vec[26])
        if user_spending_volatility > 1.5:
            lines.append(f"High spending volatility in recent transactions (σ ratio: {user_spending_volatility:.2f}x)")
        if merchant_familiarity < 0.10:
            lines.append("Unusual merchant category — not typical for this user")
        if location_rarity > 0.80:
            lines.append(f"Rare location for this user ({location_rarity:.0%} unfamiliarity)")
        if session_burst_score > 0.60:
            lines.append(f"Rapid session activity detected (burst: {session_burst_score:.0%})")

    if not lines:
        if fraud_probability >= 0.5:
            lines.append("Combination of subtle risk signals detected by model")
        else:
            lines.append("Transaction consistent with normal user behaviour")

    return "; ".join(lines)
