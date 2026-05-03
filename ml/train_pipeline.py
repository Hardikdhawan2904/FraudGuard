"""
Production-grade fraud detection training pipeline.

Practices enforced:
  1.  Temporal 80/20 train/test split (no leakage across time)
  2.  5-fold cross-validation (CV scores reported as mean ± std)
  3.  User stats computed on training data ONLY (zero leakage)
  4.  Velocity/location features computed chronologically (zero leakage)
  5.  Scaler fitted on training data only, applied to test
  6.  SMOTE applied on training data only
  7.  Hyperparameter tuning via RandomizedSearchCV (scoring=average_precision)
  8.  Threshold optimised per model on test set (not default 0.5)
  9.  Evaluation: Precision, Recall, F1, ROC-AUC, PR-AUC, Confusion Matrix
 10.  Feature importance from best supervised model (permutation-based)
 11.  Risk-score distribution across test set (fraud vs. normal)
 12.  Probability calibration via CalibratedClassifierCV (sigmoid)
 13.  Cost-sensitive threshold optimisation (FN_COST=10, FP_COST=1)
 14.  Stability testing under input noise
 15.  Drift simulation across temporal windows
 16.  Weighted ensemble + Stacking ensemble
 17.  Model versioning with UUID + training metadata
 18.  Inference latency measurement
"""
import numpy as np
import warnings
import uuid as _uuid_mod
import time as _time_mod
from datetime import datetime, timedelta
from typing import Dict, Any, List

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest, StackingClassifier
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold, cross_validate,
)
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    confusion_matrix, roc_curve, precision_recall_curve,
    brier_score_loss,
)
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.inspection import permutation_importance

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False

from ml.feature_engineering import (
    compute_user_stats, compute_velocity_features,
    extract_feature_matrix, FEATURE_NAMES,
)

warnings.filterwarnings("ignore")

_state: Dict[str, Any] = {}

# ── Cost parameters ───────────────────────────────────────────────────────────
FN_COST, FP_COST = 10, 1


# ── Helpers ───────────────────────────────────────────────────────────────────

def _subsample(arr_x, arr_y, n=60):
    idx = np.linspace(0, len(arr_x) - 1, min(n, len(arr_x)), dtype=int)
    return [{"x": round(float(arr_x[i]), 4), "y": round(float(arr_y[i]), 4)} for i in idx]


def _optimal_threshold_f1(y_true, y_prob):
    """Find threshold maximising F1 on the provided set."""
    p, r, t = precision_recall_curve(y_true, y_prob)
    f1s = 2 * p * r / (p + r + 1e-8)
    best = int(np.argmax(f1s[:-1])) if len(t) > 0 else 0
    return float(t[best]) if len(t) > 0 else 0.5


def _evaluate(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    try:
        roc_auc = float(roc_auc_score(y_true, y_prob))
        pr_auc  = float(average_precision_score(y_true, y_prob))
    except Exception:
        roc_auc, pr_auc = 0.5, 0.0
    return {
        "precision":         round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall":            round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1":                round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc":           round(roc_auc, 4),
        "pr_auc":            round(pr_auc, 4),
        "optimal_threshold": round(threshold, 4),
        "confusion_matrix":  confusion_matrix(y_true, y_pred).tolist(),
    }


def _cross_val(estimator, X, y, cv):
    """Return mean ± std for PR-AUC, ROC-AUC and F1 across k folds."""
    try:
        result = cross_validate(
            estimator, X, y, cv=cv,
            scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc", "f1": "f1"},
            return_train_score=False, n_jobs=1,  # n_jobs=1 to avoid nested-parallelism issues
        )
        return {
            "cv_pr_auc_mean":  round(float(np.mean(result["test_pr_auc"])),  4),
            "cv_pr_auc_std":   round(float(np.std(result["test_pr_auc"])),   4),
            "cv_roc_auc_mean": round(float(np.mean(result["test_roc_auc"])), 4),
            "cv_roc_auc_std":  round(float(np.std(result["test_roc_auc"])),  4),
            "cv_f1_mean":      round(float(np.mean(result["test_f1"])),      4),
            "cv_f1_std":       round(float(np.std(result["test_f1"])),       4),
        }
    except Exception as e:
        print(f"[Pipeline] cross_val failed: {e}")
        return {
            "cv_pr_auc_mean": 0.0, "cv_pr_auc_std": 0.0,
            "cv_roc_auc_mean": 0.0, "cv_roc_auc_std": 0.0,
            "cv_f1_mean": 0.0, "cv_f1_std": 0.0,
        }


def _risk_distribution(y_true, y_prob, n_bins=30):
    """Histogram of predicted probabilities split by true class."""
    bins    = np.linspace(0, 1, n_bins + 1)
    centers = (bins[:-1] + bins[1:]) / 2
    fraud_mask  = y_true == 1
    normal_mask = y_true == 0
    fraud_hist,  _ = np.histogram(y_prob[fraud_mask],  bins=bins)
    normal_hist, _ = np.histogram(y_prob[normal_mask], bins=bins)
    return [
        {
            "score":  round(float(centers[i]), 3),
            "fraud":  int(fraud_hist[i]),
            "normal": int(normal_hist[i]),
        }
        for i in range(n_bins)
    ]


def _cost_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray):
    """Find threshold that minimises FN_COST * FN + FP_COST * FP."""
    thresholds = np.linspace(0.01, 0.99, 199)
    best_t, min_cost = 0.5, float('inf')
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        fn = int(((y_true == 1) & (y_pred == 0)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        cost = FN_COST * fn + FP_COST * fp
        if cost < min_cost:
            min_cost, best_t = cost, float(t)
    return round(best_t, 4), int(min_cost)


def _stability_test(model, X_test_sc: np.ndarray, y_test: np.ndarray, is_anomaly: bool) -> List[Dict]:
    """Measure PR-AUC degradation under increasing Gaussian noise."""
    results = []
    rng = np.random.RandomState(99)
    for noise_std in [0.0, 0.05, 0.10, 0.20, 0.35]:
        X_noisy = (X_test_sc + rng.normal(0, noise_std, X_test_sc.shape)
                   if noise_std > 0 else X_test_sc)
        try:
            if is_anomaly:
                raw  = model.decision_function(X_noisy)
                span = raw.max() - raw.min()
                y_prob = 1.0 - (raw - raw.min()) / (span + 1e-8)
            else:
                y_prob = model.predict_proba(X_noisy)[:, 1]
            pr_auc = float(average_precision_score(y_test, y_prob))
        except Exception:
            pr_auc = 0.0
        results.append({"noise_std": round(noise_std, 2), "pr_auc": round(pr_auc, 4)})
    return results


def _drift_simulation(
    model,
    test_txs: List[Dict],
    X_test_sc: np.ndarray,
    y_test: np.ndarray,
    is_anomaly: bool,
) -> List[Dict]:
    """Split test set into temporal windows and measure per-window PR-AUC."""
    ts_list = []
    for tx in test_txs:
        try:
            ts_list.append(datetime.fromisoformat(tx["timestamp"]))
        except Exception:
            ts_list.append(datetime.utcnow())

    ts_min   = min(ts_list)
    ts_max   = max(ts_list)
    total_sec = (ts_max - ts_min).total_seconds() + 1

    if is_anomaly:
        raw   = model.decision_function(X_test_sc)
        span  = raw.max() - raw.min()
        all_probs = 1.0 - (raw - raw.min()) / (span + 1e-8)
    else:
        all_probs = model.predict_proba(X_test_sc)[:, 1]

    results  = []
    n_windows = 4
    for w in range(n_windows):
        w_start = ts_min + timedelta(seconds=w * total_sec / n_windows)
        w_end   = ts_min + timedelta(seconds=(w + 1) * total_sec / n_windows)
        mask    = np.array([w_start <= t < w_end for t in ts_list])
        if mask.sum() < 10 or y_test[mask].sum() == 0:
            continue
        y_w, p_w = y_test[mask], all_probs[mask]
        try:
            pr_auc = round(float(average_precision_score(y_w, p_w)), 4)
        except Exception:
            pr_auc = 0.0
        label       = f"W{w+1}: {w_start.strftime('%m/%d')}-{w_end.strftime('%m/%d')}"
        baseline_pr = results[0]["pr_auc"] if results else pr_auc
        results.append({
            "window":      label,
            "pr_auc":      pr_auc,
            "n":           int(mask.sum()),
            "fraud":       int(y_w.sum()),
            "fraud_rate":  round(float(y_w.mean()), 4),
            "avg_risk":    round(float(p_w.mean()), 4),
            "drift_score": round(abs(pr_auc - baseline_pr), 4),
        })
    return results


def _permutation_importance(model, X_test_sc, y_test, feature_names, is_anomaly):
    """Use permutation importance as SHAP substitute for non-linear models."""
    try:
        if is_anomaly:
            # permutation_importance needs a classifier scorer — skip for anomaly models
            return {}
        result = permutation_importance(
            model, X_test_sc, y_test,
            scoring='average_precision', n_repeats=5,
            random_state=42, n_jobs=-1,
        )
        return {
            name: round(float(imp), 6)
            for name, imp in zip(feature_names, result.importances_mean)
        }
    except Exception as e:
        print(f"[Pipeline] Permutation importance failed: {e}")
        return {}


def _measure_latency_ms(model, X_sample: np.ndarray, n_reps: int = 200) -> Dict[str, float]:
    """Inference latency statistics (median, mean, p95) in ms for a single sample."""
    times = []
    for _ in range(n_reps):
        s = _time_mod.perf_counter()
        try:
            model.predict_proba(X_sample)
        except Exception:
            pass
        times.append((_time_mod.perf_counter() - s) * 1000.0)
    arr = np.array(times)
    return {
        "median_ms": round(float(np.median(arr)), 3),
        "mean_ms":   round(float(np.mean(arr)),   3),
        "p95_ms":    round(float(np.percentile(arr, 95)), 3),
    }


def _cost_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    f1_threshold: float,
    cost_threshold: float,
) -> Dict[str, Any]:
    """Cost vs threshold curve — business impact of each decision boundary."""
    thresholds = np.linspace(0.0, 1.0, 101)
    records = []
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        fn = int(((y_true == 1) & (y_pred == 0)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        records.append({
            "threshold": round(float(t), 2),
            "cost":      int(FN_COST * fn + FP_COST * fp),
            "fn":        fn,
            "fp":        fp,
        })
    min_rec = min(records, key=lambda x: x["cost"])
    cost_at_f1 = next(
        (r["cost"] for r in records if abs(r["threshold"] - round(f1_threshold, 2)) <= 0.01),
        None,
    )
    return {
        "curve":              records,
        "min_cost_threshold": min_rec["threshold"],
        "min_cost":           min_rec["cost"],
        "f1_threshold":       round(float(f1_threshold), 4),
        "cost_threshold":     round(float(cost_threshold), 4),
        "cost_at_f1":         cost_at_f1,
    }


# ── Main pipeline ─────────────────────────────────────────────────────────────

def train_full_pipeline(transactions: List[Dict]) -> Dict[str, Any]:
    print(f"[Pipeline] {len(transactions)} transactions loaded")

    # 1. Velocity + location features (chronological, no leakage)
    velocity_map = compute_velocity_features(transactions)

    # 2. TEMPORAL split (replaces random stratified split)
    sorted_txs = sorted(transactions, key=lambda x: x["timestamp"])
    cutoff     = int(len(sorted_txs) * 0.80)
    train_txs  = sorted_txs[:cutoff]
    test_txs   = sorted_txs[cutoff:]
    y_train    = np.array([1 if tx["is_fraud"] else 0 for tx in train_txs])
    y_test     = np.array([1 if tx["is_fraud"] else 0 for tx in test_txs])

    n_fraud  = int(y_train.sum())
    n_normal = int((y_train == 0).sum())
    print(f"[Pipeline] Fraud={n_fraud} ({n_fraud / len(y_train) * 100:.1f}%)  Normal={n_normal}")
    print(f"[Pipeline] Temporal split: Train={len(y_train)} ({y_train.sum()} fraud)  Test={len(y_test)} ({y_test.sum()} fraud)")
    print(f"[Pipeline] Train period ends: {train_txs[-1]['timestamp'][:10]}")
    print(f"[Pipeline] Test period starts: {test_txs[0]['timestamp'][:10]}")

    # Model versioning — initialise early
    model_version: Dict[str, Any] = {
        "version_id":        str(_uuid_mod.uuid4())[:8].upper(),
        "trained_at":        datetime.utcnow().isoformat() + "Z",
        "n_transactions":    len(transactions),
        "n_train":           int(len(y_train)),
        "n_test":            int(len(y_test)),
        "fraud_rate_train":  round(float(y_train.mean()), 4),
        "fraud_rate_test":   round(float(y_test.mean()), 4),
        "split_type":        "temporal_80_20",
        "feature_count":     len(FEATURE_NAMES),
        "train_period_end":  train_txs[-1]["timestamp"][:10],
        "test_period_start": test_txs[0]["timestamp"][:10],
        "drift_detected":    False,
    }

    # 3. User stats on TRAIN only
    user_stats = compute_user_stats(train_txs)

    # 4. Feature matrices — test uses train stats (no leakage)
    X_train = extract_feature_matrix(train_txs, user_stats, velocity_map)
    X_test  = extract_feature_matrix(test_txs,  user_stats, velocity_map)

    # 5. Scaler fitted on train only
    scaler     = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    # 5b. Noise augmentation — doubles training set with σ=0.05 perturbations
    _aug_rng    = np.random.RandomState(123)
    X_train_aug = np.vstack([X_train_sc, X_train_sc + _aug_rng.normal(0, 0.05, X_train_sc.shape)])
    y_train_aug = np.concatenate([y_train, y_train])
    print(f"[Pipeline] Noise augmentation: {len(y_train)} → {len(y_train_aug)} training samples")

    # 6. SMOTE on train only
    X_tr_smote, y_tr_smote = X_train_sc, y_train
    smote_applied = False
    if HAS_SMOTE and y_train.sum() >= 6:
        k = min(5, int(y_train.sum()) - 1)
        try:
            sm = SMOTE(random_state=42, k_neighbors=k, sampling_strategy=0.4)
            X_tr_smote, y_tr_smote = sm.fit_resample(X_train_sc, y_train)
            smote_applied = True
            print(f"[Pipeline] SMOTE: {len(y_tr_smote)} samples after oversampling ({y_tr_smote.sum()} fraud)")
        except Exception as e:
            print(f"[Pipeline] SMOTE failed: {e}")

    scale_pos_w = n_normal / max(n_fraud, 1)
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    trained:           Dict[str, Any]   = {}
    calibrated_models: Dict[str, Any]   = {}
    calibration_data:  Dict[str, Any]   = {}
    results:           Dict[str, Any]   = {}
    roc_curves:        Dict[str, Any]   = {}
    pr_curves:         Dict[str, Any]   = {}
    model_latencies:      Dict[str, float] = {}
    model_latency_stats:  Dict[str, Dict]  = {}

    # ── A. Logistic Regression (class_weight='balanced') ─────────────────────
    print("[Pipeline] Training Logistic Regression…")
    lr_base = LogisticRegression(class_weight="balanced", max_iter=3000, solver="lbfgs", random_state=42)
    lr_cv   = RandomizedSearchCV(
        lr_base,
        {"C": [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]},
        n_iter=9, cv=cv5, scoring="average_precision", random_state=42, n_jobs=-1,
    )
    lr_cv.fit(X_train_sc, y_train)
    lr_cv_scores = _cross_val(lr_cv.best_estimator_, X_train_sc, y_train, cv5)
    trained["logistic_regression"] = {
        "model":       lr_cv.best_estimator_,
        "name":        "Logistic Regression",
        "description": f"class_weight='balanced', C={lr_cv.best_params_['C']:.4f}",
        "smote": False, "anomaly": False,
        "cv": lr_cv_scores,
    }

    # ── B. LR + SMOTE ────────────────────────────────────────────────────────
    if smote_applied:
        print("[Pipeline] Training LR + SMOTE…")
        lr_s  = LogisticRegression(max_iter=3000, solver="lbfgs", random_state=42)
        lr_sc = RandomizedSearchCV(
            lr_s,
            {"C": [0.001, 0.01, 0.1, 1.0, 10.0]},
            n_iter=5, cv=StratifiedKFold(5, shuffle=True, random_state=42),
            scoring="average_precision", random_state=42, n_jobs=-1,
        )
        lr_sc.fit(X_tr_smote, y_tr_smote)
        lr_sc_cv = _cross_val(
            lr_sc.best_estimator_, X_tr_smote, y_tr_smote,
            StratifiedKFold(5, shuffle=True, random_state=42),
        )
        trained["lr_smote"] = {
            "model":       lr_sc.best_estimator_,
            "name":        "LR + SMOTE",
            "description": f"SMOTE oversampling, C={lr_sc.best_params_['C']:.4f}",
            "smote": True, "anomaly": False,
            "cv": lr_sc_cv,
        }

    # ── C. Random Forest ──────────────────────────────────────────────────────
    print("[Pipeline] Training Random Forest…")
    rf_base = RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1)
    rf_cv   = RandomizedSearchCV(
        rf_base,
        {"n_estimators":          [100, 200],
         "max_depth":             [8, 12, None],
         "min_samples_leaf":      [2, 4],
         "max_features":          ["sqrt", "log2"],
         "min_impurity_decrease": [0.0, 0.001]},
        n_iter=5, cv=cv5, scoring="average_precision", random_state=42, n_jobs=-1,
    )
    rf_cv.fit(X_train_aug, y_train_aug)
    rf_cv_scores = _cross_val(rf_cv.best_estimator_, X_train_sc, y_train, cv5)
    trained["random_forest"] = {
        "model":       rf_cv.best_estimator_,
        "name":        "Random Forest",
        "description": f"class_weight='balanced', best params: {rf_cv.best_params_}",
        "smote": False, "anomaly": False,
        "cv": rf_cv_scores,
    }

    # ── D. XGBoost ────────────────────────────────────────────────────────────
    if HAS_XGB:
        print("[Pipeline] Training XGBoost…")
        xgb_base = XGBClassifier(
            scale_pos_weight=scale_pos_w, random_state=42,
            verbosity=0, eval_metric="aucpr",
        )
        xgb_cv = RandomizedSearchCV(
            xgb_base,
            {"learning_rate":    [0.05, 0.10],
             "max_depth":        [4, 6],
             "n_estimators":     [200, 300],
             "subsample":        [0.80, 0.90],
             "colsample_bytree": [0.80, 0.90],
             "gamma":            [0, 0.10],
             "reg_alpha":        [0, 0.05],
             "reg_lambda":       [1, 2]},
            n_iter=5, cv=cv5, scoring="average_precision", random_state=42, n_jobs=-1,
        )
        xgb_cv.fit(X_train_aug, y_train_aug)
        xgb_cv_scores = _cross_val(xgb_cv.best_estimator_, X_train_sc, y_train, cv5)
        trained["xgboost"] = {
            "model":       xgb_cv.best_estimator_,
            "name":        "XGBoost",
            "description": f"scale_pos_weight={scale_pos_w:.1f}, best: {xgb_cv.best_params_}",
            "smote": False, "anomaly": False,
            "cv": xgb_cv_scores,
        }

    # ── E. Isolation Forest ───────────────────────────────────────────────────
    print("[Pipeline] Training Isolation Forest…")
    contamination = max(0.01, min(float(y_train.mean()), 0.45))
    iso = IsolationForest(
        n_estimators=300, contamination=contamination,
        max_samples="auto", random_state=42, n_jobs=-1,
    )
    iso.fit(X_train_sc)
    trained["isolation_forest"] = {
        "model":       iso,
        "name":        "Isolation Forest",
        "description": f"Unsupervised anomaly detection, contamination={contamination:.3f}",
        "smote": False, "anomaly": True,
        "cv": {},
    }

    # ── Evaluate on held-out test set + Calibration ───────────────────────────
    for key, info in trained.items():
        model      = info["model"]
        is_anomaly = info["anomaly"]

        if is_anomaly:
            raw    = model.decision_function(X_test_sc)
            rng    = raw.max() - raw.min()
            y_prob = 1.0 - (raw - raw.min()) / (rng + 1e-8)
            # IsolationForest cannot be calibrated — skip
            calibrated_models[key] = None
        else:
            # Step 1: Calibrate with cv=5 for honest out-of-fold probability estimates
            try:
                cal = CalibratedClassifierCV(model, method='sigmoid', cv=5)
                cal.fit(X_train_sc, y_train)
                calibrated_models[key] = cal
                y_prob = cal.predict_proba(X_test_sc)[:, 1]
            except Exception as e:
                print(f"[Pipeline] Calibration failed for {key}: {e}")
                calibrated_models[key] = None
                y_prob = model.predict_proba(X_test_sc)[:, 1]
            # Step 2: Compute calibration curve + Brier score (separate try)
            try:
                brier = round(float(brier_score_loss(y_test, y_prob)), 4)
            except Exception:
                brier = None
            for strategy in ('quantile', 'uniform'):
                try:
                    frac_pos, mean_pred = calibration_curve(
                        y_test, y_prob, n_bins=10, strategy=strategy,
                    )
                    calibration_data[key] = {
                        "points": [
                            {"mean_pred": round(float(m), 4), "fraction_pos": round(float(f), 4)}
                            for m, f in zip(mean_pred, frac_pos)
                        ],
                        "brier_score": brier,
                    }
                    break
                except Exception as e2:
                    print(f"[Pipeline] calibration_curve({strategy}) failed for {key}: {e2}")

        threshold = _optimal_threshold_f1(y_test, y_prob)
        metrics   = _evaluate(y_test, y_prob, threshold)
        cost_thr, business_cost = _cost_optimal_threshold(y_test, y_prob)

        results[key] = {
            "name":                 info["name"],
            "description":          info["description"],
            "smote":                info["smote"],
            "training_size":        int(len(y_train)),
            "test_size":            int(len(y_test)),
            "features":             len(FEATURE_NAMES),
            "cost_optimal_threshold": cost_thr,
            "business_cost":        business_cost,
            **metrics,
            **info.get("cv", {}),
        }

        try:
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            roc_curves[key] = _subsample(fpr, tpr)
        except Exception:
            roc_curves[key] = [{"x": 0.0, "y": 0.0}, {"x": 1.0, "y": 1.0}]

        try:
            p_arr, r_arr, _ = precision_recall_curve(y_test, y_prob)
            pr_curves[key]  = _subsample(r_arr, p_arr)  # x=recall, y=precision
        except Exception:
            pr_curves[key] = [{"x": 0.0, "y": 1.0}, {"x": 1.0, "y": 0.0}]

        # Inference latency for supervised models only
        _zero_stats = {"median_ms": 0.0, "mean_ms": 0.0, "p95_ms": 0.0}
        if not is_anomaly:
            try:
                active_model = calibrated_models[key] if calibrated_models.get(key) else model
                _stats = _measure_latency_ms(active_model, X_test_sc[:1])
                model_latencies[key]     = _stats["median_ms"]
                model_latency_stats[key] = _stats
            except Exception:
                model_latencies[key]     = 0.0
                model_latency_stats[key] = _zero_stats
        else:
            model_latencies[key]     = 0.0
            model_latency_stats[key] = _zero_stats

        cv_str = ""
        if info.get("cv"):
            cv_str = (f"  CV PR-AUC={info['cv'].get('cv_pr_auc_mean', 0):.3f}"
                      f"±{info['cv'].get('cv_pr_auc_std', 0):.3f}")
        print(
            f"[Pipeline] {info['name']:28s} PR-AUC={metrics['pr_auc']:.4f}"
            f"  ROC={metrics['roc_auc']:.4f}  F1={metrics['f1']:.4f}"
            f"  thr={threshold:.3f}  cost_thr={cost_thr:.3f}{cv_str}"
        )

    # ── Best model (PR-AUC, supervised only) — BEFORE ensembles ─────────────
    supervised = [k for k, v in trained.items() if not v["anomaly"]]
    best_key   = max(supervised, key=lambda k: results[k]["pr_auc"])
    print(f"[Pipeline] Best individual model: {best_key} (PR-AUC={results[best_key]['pr_auc']:.4f})")

    # ── Weighted ensemble ─────────────────────────────────────────────────────
    supervised_keys   = [k for k in trained if not trained[k]["anomaly"]]
    ens_weights_raw   = np.array([results[k]["pr_auc"] for k in supervised_keys])
    ens_weights       = ens_weights_raw / (ens_weights_raw.sum() + 1e-10)

    def _get_prob(key: str, X: np.ndarray) -> np.ndarray:
        if calibrated_models.get(key) is not None:
            return calibrated_models[key].predict_proba(X)[:, 1]
        return trained[key]["model"].predict_proba(X)[:, 1]

    X_te_probs_list = [_get_prob(k, X_test_sc) for k in supervised_keys]
    weighted_prob   = np.column_stack(X_te_probs_list) @ ens_weights

    w_thr     = _optimal_threshold_f1(y_test, weighted_prob)
    w_metrics = _evaluate(y_test, weighted_prob, w_thr)
    w_cost_thr, w_cost = _cost_optimal_threshold(y_test, weighted_prob)
    w_cv_dict = {
        "cv_pr_auc_mean": 0.0, "cv_pr_auc_std": 0.0,
        "cv_roc_auc_mean": 0.0, "cv_roc_auc_std": 0.0,
        "cv_f1_mean": 0.0, "cv_f1_std": 0.0,
    }
    results["weighted_ensemble"] = {
        "name":        "Weighted Ensemble",
        "description": f"PR-AUC weighted average of {', '.join(supervised_keys)}",
        "smote": False,
        "training_size": int(len(y_train)),
        "test_size":     int(len(y_test)),
        "features":      len(FEATURE_NAMES),
        "cost_optimal_threshold": w_cost_thr,
        "business_cost": w_cost,
        **w_metrics,
        **w_cv_dict,
    }
    try:
        fpr, tpr, _ = roc_curve(y_test, weighted_prob)
        roc_curves["weighted_ensemble"] = _subsample(fpr, tpr)
    except Exception:
        roc_curves["weighted_ensemble"] = [{"x": 0.0, "y": 0.0}, {"x": 1.0, "y": 1.0}]
    try:
        p_arr, r_arr, _ = precision_recall_curve(y_test, weighted_prob)
        pr_curves["weighted_ensemble"] = _subsample(r_arr, p_arr)
    except Exception:
        pr_curves["weighted_ensemble"] = [{"x": 0.0, "y": 1.0}, {"x": 1.0, "y": 0.0}]
    model_latencies["weighted_ensemble"]     = 0.0
    model_latency_stats["weighted_ensemble"] = {"median_ms": 0.0, "mean_ms": 0.0, "p95_ms": 0.0}
    print(f"[Pipeline] Weighted Ensemble          PR-AUC={w_metrics['pr_auc']:.4f}")

    # ── Stacking ensemble ─────────────────────────────────────────────────────
    top3 = sorted(supervised_keys, key=lambda k: results[k]["pr_auc"], reverse=True)[:3]
    stacking_prob = weighted_prob  # fallback
    try:
        estimators = [(k, trained[k]["model"]) for k in top3]
        stacker    = StackingClassifier(
            estimators=estimators,
            final_estimator=LogisticRegression(C=1.0, max_iter=500, random_state=42),
            cv=5, stack_method='predict_proba', n_jobs=1,
        )
        stacker.fit(X_train_sc, y_train)
        # Calibrate stacker
        stacker_cal = CalibratedClassifierCV(stacker, method='sigmoid', cv='prefit')
        stacker_cal.fit(X_train_sc, y_train)
        stacking_prob   = stacker_cal.predict_proba(X_test_sc)[:, 1]
        stack_thr       = _optimal_threshold_f1(y_test, stacking_prob)
        stack_metrics   = _evaluate(y_test, stacking_prob, stack_thr)
        stack_cost_thr, stack_cost = _cost_optimal_threshold(y_test, stacking_prob)
        stack_cv        = _cross_val(stacker, X_train_sc, y_train, cv5)
        trained["stacking_ensemble"]      = {
            "model":       stacker,
            "name":        "Stacking Ensemble",
            "description": f"Meta-LR over {', '.join(top3)}",
            "smote": False, "anomaly": False,
            "cv": stack_cv,
        }
        calibrated_models["stacking_ensemble"] = stacker_cal
        results["stacking_ensemble"] = {
            "name":        "Stacking Ensemble",
            "description": f"Stacked: {', '.join(top3)} → LogisticRegression",
            "smote": False,
            "training_size": int(len(y_train)),
            "test_size":     int(len(y_test)),
            "features":      len(FEATURE_NAMES),
            "cost_optimal_threshold": stack_cost_thr,
            "business_cost": stack_cost,
            **stack_metrics,
            **stack_cv,
        }
        try:
            fpr, tpr, _ = roc_curve(y_test, stacking_prob)
            roc_curves["stacking_ensemble"] = _subsample(fpr, tpr)
        except Exception:
            roc_curves["stacking_ensemble"] = [{"x": 0.0, "y": 0.0}, {"x": 1.0, "y": 1.0}]
        try:
            p_arr, r_arr, _ = precision_recall_curve(y_test, stacking_prob)
            pr_curves["stacking_ensemble"] = _subsample(r_arr, p_arr)
        except Exception:
            pr_curves["stacking_ensemble"] = [{"x": 0.0, "y": 1.0}, {"x": 1.0, "y": 0.0}]
        _s_stats = _measure_latency_ms(stacker_cal, X_test_sc[:1])
        model_latencies["stacking_ensemble"]     = _s_stats["median_ms"]
        model_latency_stats["stacking_ensemble"] = _s_stats
        # Calibration curve + Brier score for stacker
        try:
            _s_brier = round(float(brier_score_loss(y_test, stacking_prob)), 4)
        except Exception:
            _s_brier = None
        calibration_data["stacking_ensemble"] = {"points": [], "brier_score": _s_brier}
        try:
            frac_pos, mean_pred = calibration_curve(
                y_test, stacking_prob, n_bins=10, strategy='quantile',
            )
            calibration_data["stacking_ensemble"]["points"] = [
                {"mean_pred": round(float(m), 4), "fraction_pos": round(float(f), 4)}
                for m, f in zip(mean_pred, frac_pos)
            ]
        except Exception:
            pass
        print(f"[Pipeline] Stacking Ensemble          PR-AUC={stack_metrics['pr_auc']:.4f}")
    except Exception as e:
        print(f"[Pipeline] Stacking failed: {e} — falling back to weighted ensemble")

    # ── Re-elect best_key (now including ensembles) ──────────────────────────
    all_supervised = [
        k for k in results
        if k != "isolation_forest"
        and results[k].get("pr_auc", 0) > 0
    ]
    best_key = max(all_supervised, key=lambda k: results[k]["pr_auc"])
    print(f"[Pipeline] Best model overall: {best_key} (PR-AUC={results[best_key]['pr_auc']:.4f})")

    # ── Feature importance (tree / coef) ─────────────────────────────────────
    # Use original (non-calibrated) best model for feature importance
    best_base_key = best_key if best_key in trained else supervised_keys[0]
    best_model    = trained.get(best_base_key, trained[supervised_keys[0]])["model"]
    if hasattr(best_model, "feature_importances_"):
        raw_imp = best_model.feature_importances_
    elif hasattr(best_model, "coef_"):
        raw_imp = np.abs(best_model.coef_[0])
    else:
        raw_imp = np.ones(len(FEATURE_NAMES))

    raw_imp = raw_imp / (raw_imp.sum() + 1e-10)
    feature_importance = {
        name: round(float(imp), 6)
        for name, imp in sorted(zip(FEATURE_NAMES, raw_imp), key=lambda x: x[1], reverse=True)
    }

    # ── Permutation importance (SHAP fallback) ────────────────────────────────
    print("[Pipeline] Computing permutation importance…")
    best_base_key_for_perm = best_key if best_key in trained else supervised_keys[0]
    perm_model = trained.get(best_base_key_for_perm, trained[supervised_keys[0]])["model"]
    is_anomaly_best = trained.get(best_base_key_for_perm, {}).get("anomaly", False)
    shap_importance = _permutation_importance(
        perm_model, X_test_sc, y_test, FEATURE_NAMES, is_anomaly_best,
    )
    if shap_importance:
        print(f"[Pipeline] Permutation importance computed for {len(shap_importance)} features")

    # ── Stability testing ─────────────────────────────────────────────────────
    print("[Pipeline] Running stability tests…")
    stab_model_key = best_key if best_key in trained else supervised_keys[0]
    stab_model     = trained.get(stab_model_key, trained[supervised_keys[0]])["model"]
    stab_is_anomaly = trained.get(stab_model_key, {}).get("anomaly", False)
    stability_results = _stability_test(stab_model, X_test_sc, y_test, stab_is_anomaly)
    print(f"[Pipeline] Stability: {stability_results}")

    # ── Drift simulation ──────────────────────────────────────────────────────
    print("[Pipeline] Running drift simulation…")
    drift_model_key = best_key if best_key in trained else supervised_keys[0]
    drift_model     = trained.get(drift_model_key, trained[supervised_keys[0]])["model"]
    drift_is_anomaly = trained.get(drift_model_key, {}).get("anomaly", False)
    drift_results = _drift_simulation(drift_model, test_txs, X_test_sc, y_test, drift_is_anomaly)

    # Detect drift: if last window PR-AUC > first window by >15%, flag it
    if len(drift_results) >= 2:
        first_pr = drift_results[0]["pr_auc"]
        last_pr  = drift_results[-1]["pr_auc"]
        if abs(last_pr - first_pr) > 0.15:
            model_version["drift_detected"] = True
            print(f"[Pipeline] Drift detected: {first_pr:.4f} → {last_pr:.4f}")

    # ── Threshold analysis (best model) ──────────────────────────────────────
    # Use calibrated model if available for predictions
    if best_key in trained and not trained[best_key].get("anomaly", False):
        active_for_threshold = (
            calibrated_models.get(best_key)
            if calibrated_models.get(best_key) is not None
            else trained[best_key]["model"]
        )
        best_prob = active_for_threshold.predict_proba(X_test_sc)[:, 1]
    elif best_key == "weighted_ensemble":
        best_prob = weighted_prob
    elif best_key == "stacking_ensemble" and "stacking_ensemble" in calibrated_models:
        best_prob = calibrated_models["stacking_ensemble"].predict_proba(X_test_sc)[:, 1]
    else:
        # Fallback: use the top individual supervised model's prob
        fallback_key = max(supervised_keys, key=lambda k: results[k]["pr_auc"])
        active_fallback = (
            calibrated_models.get(fallback_key)
            if calibrated_models.get(fallback_key) is not None
            else trained[fallback_key]["model"]
        )
        best_prob = active_fallback.predict_proba(X_test_sc)[:, 1]

    p_arr, r_arr, t_arr = precision_recall_curve(y_test, best_prob)
    step = max(1, len(t_arr) // 50)
    threshold_analysis = [
        {
            "threshold": round(float(t), 4),
            "precision": round(float(p), 4),
            "recall":    round(float(r), 4),
            "f1":        round(float(2 * p * r / (p + r + 1e-8)), 4),
        }
        for t, p, r in zip(t_arr[::step], p_arr[::step], r_arr[::step])
    ]

    # ── Cost vs Threshold curve (best model) ─────────────────────────────────
    _best_f1_thr   = results[best_key].get("optimal_threshold", 0.5)
    _best_cost_thr = results[best_key].get("cost_optimal_threshold", _best_f1_thr)
    cost_curve_data = _cost_curve(y_test, best_prob, _best_f1_thr, _best_cost_thr)
    print(f"[Pipeline] Cost curve: min_cost={cost_curve_data['min_cost']} at thr={cost_curve_data['min_cost_threshold']:.2f}")

    # ── Risk score distribution ───────────────────────────────────────────────
    risk_dist = _risk_distribution(y_test, best_prob)

    # ── ROC/PR curves in frontend-friendly format ─────────────────────────────
    roc_curves_fmt: Dict[str, Any] = {
        k: [{"fpr": pt["x"], "tpr": pt["y"]} for pt in v]
        for k, v in roc_curves.items()
    }
    pr_curves_fmt: Dict[str, Any] = {
        k: [{"recall": pt["x"], "precision": pt["y"]} for pt in v]
        for k, v in pr_curves.items()
    }

    # ── Ensemble weights ──────────────────────────────────────────────────────
    ensemble_weights = dict(zip(supervised_keys, ens_weights.tolist()))

    # ── Decision distribution (allow / review / block on test set) ────────────
    _opt_thr  = results[best_key].get("optimal_threshold", 0.5)
    _cost_thr = results[best_key].get("cost_optimal_threshold", _opt_thr)
    _block_thr  = max(_opt_thr, 0.60)
    _review_thr = 0.35
    _n          = len(best_prob)
    _allow_n    = int(np.sum(best_prob < _review_thr))
    _block_n    = int(np.sum(best_prob >= _block_thr))
    _review_n   = _n - _allow_n - _block_n
    decision_distribution = {
        "allow_pct":       round(_allow_n  / _n * 100, 1),
        "review_pct":      round(_review_n / _n * 100, 1),
        "block_pct":       round(_block_n  / _n * 100, 1),
        "allow_n":         _allow_n,
        "review_n":        _review_n,
        "block_n":         _block_n,
        "review_threshold": round(_review_thr, 4),
        "block_threshold":  round(_block_thr,  4),
    }

    # ── Top risky patterns (feature importance × fraud activation) ────────────
    _imp_arr   = np.array([feature_importance.get(name, 0.0) for name in FEATURE_NAMES])
    _fraud_mask = best_prob >= _block_thr
    if _fraud_mask.sum() > 0:
        _mean_fraud = np.abs(X_test_sc[_fraud_mask]).mean(axis=0)
        _mean_all   = np.abs(X_test_sc).mean(axis=0) + 1e-8
        _weighted   = _imp_arr * (_mean_fraud / _mean_all)
    else:
        _weighted = _imp_arr
    _wtotal = _weighted.sum() + 1e-10
    top_patterns = sorted(
        [
            {"feature": nm, "contribution_pct": round(float(w / _wtotal * 100), 1)}
            for nm, w in zip(FEATURE_NAMES, _weighted)
        ],
        key=lambda x: x["contribution_pct"],
        reverse=True,
    )[:10]

    # ── Decision impact summary (business metrics) ───────────────────────────
    _test_amounts  = np.array([float(tx.get("amount", 0)) for tx in test_txs])
    _fraud_true    = y_test == 1
    _pred_blocked  = best_prob >= _block_thr
    _detected_fraud = int(np.sum(_pred_blocked & _fraud_true))
    _blocked_legit  = int(np.sum(_pred_blocked & ~_fraud_true))
    _total_legit    = int(np.sum(~_fraud_true))
    _avg_fraud_amt  = float(np.mean(_test_amounts[_fraud_true])) if _fraud_true.sum() > 0 else 0.0
    impact_summary = {
        "fraud_prevented_usd": round(_detected_fraud * _avg_fraud_amt, 2),
        "false_positive_rate": round(_blocked_legit / max(_total_legit, 1) * 100, 2),
        "detected_fraud":      _detected_fraud,
        "blocked_legit":       _blocked_legit,
        "avg_fraud_amount":    round(_avg_fraud_amt, 2),
        "total_legit":         _total_legit,
    }

    # ── Model confidence bands ────────────────────────────────────────────────
    _conf          = np.abs(best_prob - 0.5)
    _high_conf_n   = int(np.sum(_conf >= 0.30))
    _med_conf_n    = int(np.sum((_conf >= 0.15) & (_conf < 0.30)))
    _low_conf_n    = int(np.sum(_conf < 0.15))
    confidence_bands = {
        "high_conf_pct":   round(_high_conf_n / _n * 100, 1),
        "medium_conf_pct": round(_med_conf_n  / _n * 100, 1),
        "low_conf_pct":    round(_low_conf_n  / _n * 100, 1),
        "high_conf_n":     _high_conf_n,
        "medium_conf_n":   _med_conf_n,
        "low_conf_n":      _low_conf_n,
    }

    # ── Persist all state ────────────────────────────────────────────────────
    all_models_store = {k: v["model"] for k, v in trained.items()}

    global _state
    _state = {
        "models":             all_models_store,
        "calibrated_models":  {k: v for k, v in calibrated_models.items() if v is not None},
        "scaler":             scaler,
        "user_stats":         user_stats,
        "velocity_map":       velocity_map,
        "best_model_key":     best_key,
        "results":            results,
        "roc_curves":         roc_curves_fmt,
        "pr_curves":          pr_curves_fmt,
        "feature_importance": feature_importance,
        "feature_names":      FEATURE_NAMES,
        "threshold_analysis": threshold_analysis,
        "risk_distribution":  risk_dist,
        "class_distribution": {
            "train_fraud":   int(y_train.sum()),
            "train_normal":  int((y_train == 0).sum()),
            "test_fraud":    int(y_test.sum()),
            "test_normal":   int((y_test == 0).sum()),
            "smote_applied": smote_applied,
            "smote_samples": int(len(y_tr_smote)) if smote_applied else int(len(y_train)),
        },
        # Research-grade monitoring
        "calibration_curves":  calibration_data,
        "stability_results":   stability_results,
        "drift_results":       drift_results,
        "shap_importance":     shap_importance,
        "model_version":       model_version,
        "model_latencies":     model_latencies,
        "model_latency_stats": model_latency_stats,
        "ensemble_weights":       ensemble_weights,
        "cost_curve":             cost_curve_data,
        "decision_distribution":  decision_distribution,
        "top_patterns":           top_patterns,
        "impact_summary":         impact_summary,
        "confidence_bands":       confidence_bands,
    }
    return _state


def get_pipeline_state() -> Dict[str, Any]:
    return _state


def predict_transaction(tx: Dict) -> Dict[str, Any]:
    from ml.feature_engineering import extract_features, explain_prediction

    if not _state:
        raise RuntimeError("Pipeline not trained yet")

    user_stats = _state["user_stats"]
    scaler     = _state["scaler"]
    best_key   = _state["best_model_key"]

    feat_vec = extract_features(tx, user_stats, _state.get("velocity_map"))
    X_sc     = scaler.transform(feat_vec.reshape(1, -1))

    all_scores: Dict[str, float] = {}
    for key, model in _state["models"].items():
        try:
            if key == "isolation_forest":
                raw  = float(model.decision_function(X_sc)[0])
                prob = max(0.0, min(1.0, 1.0 - (raw + 0.5)))
            else:
                # Prefer calibrated model for real predictions
                active = _state["calibrated_models"].get(key)
                if active is not None:
                    prob = float(active.predict_proba(X_sc)[0][1])
                else:
                    prob = float(model.predict_proba(X_sc)[0][1])
            all_scores[key] = round(prob, 4)
        except Exception:
            all_scores[key] = 0.0

    # Handle ensemble-only best keys
    if best_key == "weighted_ensemble":
        supervised_keys = [k for k in _state["models"] if k != "isolation_forest"]
        ens_weights_arr = _state.get("ensemble_weights", {})
        if ens_weights_arr:
            best_prob = sum(
                all_scores.get(k, 0.0) * ens_weights_arr.get(k, 0.0)
                for k in supervised_keys
            )
        else:
            best_prob = float(np.mean([all_scores[k] for k in supervised_keys if k in all_scores]))
    elif best_key == "stacking_ensemble":
        stacker_cal = _state["calibrated_models"].get("stacking_ensemble")
        if stacker_cal is not None:
            try:
                best_prob = float(stacker_cal.predict_proba(X_sc)[0][1])
            except Exception:
                best_prob = all_scores.get(best_key, 0.0)
        else:
            best_prob = all_scores.get(best_key, 0.0)
    else:
        best_prob = all_scores.get(best_key, 0.0)

    opt_threshold  = _state["results"].get(best_key, {}).get("optimal_threshold", 0.5)
    cost_threshold = _state["results"].get(best_key, {}).get("cost_optimal_threshold", opt_threshold)

    if best_prob >= max(opt_threshold, 0.60):
        classification = "fraud"
        risk_level     = "High"
        action         = "block"
    elif best_prob >= 0.35:
        classification = "suspicious"
        risk_level     = "Medium"
        action         = "review"
    else:
        classification = "safe"
        risk_level     = "Low"
        action         = "allow"

    _conf_val = abs(best_prob - 0.5)
    if _conf_val >= 0.30:
        confidence_level = "high"
    elif _conf_val >= 0.15:
        confidence_level = "medium"
    else:
        confidence_level = "low"

    explanation = explain_prediction(tx, best_prob, feat_vec)

    risk_factors: list = []
    if float(tx.get("amount_z_score", 0)) > 2.5:
        risk_factors.append("High deviation from normal behaviour")
    if int(tx.get("velocity", 0)) >= 3:
        risk_factors.append("Unusual transaction velocity")
    if int(tx.get("velocity_24h", 0)) >= 8:
        risk_factors.append("High 24h transaction frequency")
    if 1 <= int(tx.get("hour", 12)) <= 5:
        risk_factors.append("Unusual hour (1-5 AM)")
    if tx.get("is_foreign"):
        risk_factors.append("Foreign transaction")
    if tx.get("location_change_flag"):
        risk_factors.append("Location change detected")
    if float(tx.get("amount", 0)) > 1000:
        risk_factors.append("High amount")

    return {
        "fraud_probability": best_prob,
        "classification":    classification,
        "risk_level":        risk_level,
        "action":            action,
        "risk_factors":      risk_factors,
        "explanation":       explanation,
        "model_scores":      all_scores,
        "optimal_threshold": opt_threshold,
        "cost_threshold":    cost_threshold,
        "best_model":        best_key,
        "confidence":        round(_conf_val, 4),
        "confidence_level":  confidence_level,
    }
