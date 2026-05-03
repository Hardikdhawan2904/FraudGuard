from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional, List
from ml.metrics import get_cached_metrics
from ml.train_pipeline import predict_transaction

router = APIRouter(prefix="/api/models", tags=["models"])


class PredictRequest(BaseModel):
    amount: float
    merchant_category: str
    hour: int
    is_foreign: bool
    is_weekend: Optional[bool] = False
    velocity: Optional[int] = 1


class BatchPredictRequest(BaseModel):
    transactions: List[PredictRequest]


def _require_metrics():
    m = get_cached_metrics()
    if not m:
        raise HTTPException(status_code=503, detail="Models not trained yet")
    return m


def _tx_from_req(req: PredictRequest) -> dict:
    return {
        "amount":            req.amount,
        "merchant_category": req.merchant_category,
        "hour":              req.hour,
        "is_foreign":        req.is_foreign,
        "is_weekend":        req.is_weekend,
        "velocity":          req.velocity,
        "user_id":           "USR_00001",
        "id":                "predict-temp",
        "timestamp":         "",
        "amount_z_score":    0.0,
    }


# ── Existing endpoints ─────────────────────────────────────────────────────────

@router.get("/comparison")
async def get_model_comparison():
    return _require_metrics()["comparison"]


@router.get("/roc-curves")
async def get_roc_curves():
    return _require_metrics()["roc_curves"]


@router.get("/pr-curves")
async def get_pr_curves():
    return _require_metrics()["pr_curves"]


@router.get("/feature-importance")
async def get_feature_importance():
    m = _require_metrics()
    return {
        "importance": m["feature_importance"],
        "best_model": m["best_model_key"],
    }


@router.get("/threshold-analysis")
async def get_threshold_analysis():
    return _require_metrics()["threshold_analysis"]


@router.get("/class-distribution")
async def get_class_distribution():
    return _require_metrics()["class_distribution"]


@router.get("/risk-distribution")
async def get_risk_distribution():
    return _require_metrics()["risk_distribution"]


# ── New research-grade endpoints ───────────────────────────────────────────────

@router.get("/calibration")
async def get_calibration():
    return _require_metrics()["calibration_curves"]


@router.get("/stability")
async def get_stability():
    return _require_metrics()["stability_results"]


@router.get("/drift")
async def get_drift():
    return _require_metrics()["drift_results"]


@router.get("/shap")
async def get_shap():
    return _require_metrics()["shap_importance"]


@router.get("/version")
async def get_model_version():
    return _require_metrics()["model_version"]


@router.get("/latency")
async def get_model_latencies():
    return _require_metrics()["model_latencies"]


@router.get("/latency-stats")
async def get_model_latency_stats():
    return _require_metrics()["model_latency_stats"]


@router.get("/cost-curve")
async def get_cost_curve():
    return _require_metrics()["cost_curve"]


@router.get("/ensemble-weights")
async def get_ensemble_weights():
    return _require_metrics()["ensemble_weights"]


@router.get("/metrics-explanation")
async def get_metrics_explanation():
    return {"explanation": _require_metrics()["metrics_explanation"]}


@router.get("/decision-distribution")
async def get_decision_distribution():
    return _require_metrics()["decision_distribution"]


@router.get("/top-patterns")
async def get_top_patterns():
    return _require_metrics()["top_patterns"]


@router.get("/impact")
async def get_impact_summary():
    return _require_metrics()["impact_summary"]


@router.get("/confidence")
async def get_confidence_bands():
    return _require_metrics()["confidence_bands"]


# ── Prediction endpoints ───────────────────────────────────────────────────────

@router.post("/predict")
async def predict_single(req: PredictRequest):
    try:
        return predict_transaction(_tx_from_req(req))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


@router.post("/batch-predict")
async def batch_predict(req: BatchPredictRequest):
    results = []
    for tx_req in req.transactions:
        try:
            results.append(predict_transaction(_tx_from_req(tx_req)))
        except RuntimeError as e:
            raise HTTPException(status_code=503, detail=str(e))
    return results
