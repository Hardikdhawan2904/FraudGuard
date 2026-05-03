"""Delegates to train_pipeline state — kept for backward compatibility."""
from ml.train_pipeline import get_pipeline_state

_cached_metrics = {}


def compute_all_metrics(transactions, lr_model, rf_model, iso_model, scaler):
    """No-op: metrics are computed inside train_pipeline.train_full_pipeline."""
    pass


def get_cached_metrics():
    state = get_pipeline_state()
    if not state:
        return {}
    return {
        "comparison":         state.get("results", {}),
        "roc_curves":         state.get("roc_curves", {}),
        "pr_curves":          state.get("pr_curves", {}),
        "feature_importance": state.get("feature_importance", {}),
        "threshold_analysis": state.get("threshold_analysis", []),
        "class_distribution": state.get("class_distribution", {}),
        "best_model_key":     state.get("best_model_key", ""),
        "risk_distribution":  state.get("risk_distribution", []),
        # Research-grade additions
        "calibration_curves":  state.get("calibration_curves", {}),
        "stability_results":   state.get("stability_results", []),
        "drift_results":       state.get("drift_results", []),
        "shap_importance":     state.get("shap_importance", {}),
        "model_version":       state.get("model_version", {}),
        "model_latencies":     state.get("model_latencies", {}),
        "model_latency_stats": state.get("model_latency_stats", {}),
        "ensemble_weights":      state.get("ensemble_weights", {}),
        "cost_curve":            state.get("cost_curve", {}),
        "decision_distribution": state.get("decision_distribution", {}),
        "top_patterns":          state.get("top_patterns", []),
        "impact_summary":        state.get("impact_summary", {}),
        "confidence_bands":      state.get("confidence_bands", {}),
        "metrics_explanation": (
            "PR-AUC is used as the primary metric because fraud detection is highly imbalanced. "
            "ROC-AUC can appear high even for weak models, while PR-AUC better reflects the "
            "ability to detect fraud by focusing on precision and recall across all thresholds."
        ),
    }
