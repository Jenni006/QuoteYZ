import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from app.schemas.job import PreQuoteFeatureSet
from app.services.cost_engine.deterministic import deterministic_cost

MODEL_PATH = Path(__file__).parent / "artifacts" / "cost_residual_model.joblib"

# z-score for an 80% interval (P10-P90), assuming ~normal residuals
Z_80 = 1.2816

_artifact = None


def _load_artifact():
    global _artifact
    if _artifact is None:
        _artifact = joblib.load(MODEL_PATH)
    return _artifact


def _build_single_feature_row(f: PreQuoteFeatureSet, defaults: dict, feature_columns: list) -> pd.DataFrame:
    """Mirrors build_feature_matrix() in train_cost_model.py but for one job."""
    numeric_fields = [
        "setup_hours", "runtime_hours", "labour_hours", "material_cost",
        "labour_rate", "machine_rate", "tooling_cost", "overhead",
        "expected_scrap_rate", "expected_rework_rate",
    ]
    categorical_fields = ["material", "machine_group", "product"]

    det_cost = deterministic_cost(f, defaults)

    feat = {
        "quantity": f.quantity,
        "delivery_days": f.delivery_days,
        "deterministic_cost": det_cost,
        "source_confidence": f.source_confidence,
    }

    for field in numeric_fields:
        val = getattr(f, field)
        feat[f"{field}_missing"] = 1 if val is None else 0
        feat[field] = defaults[field] if val is None else val

    for field in categorical_fields:
        feat[field] = getattr(f, field)

    row = pd.DataFrame([feat])
    row = pd.get_dummies(row, columns=categorical_fields, dummy_na=False)

    # Align to training columns (fill missing dummy columns with 0)
    row = row.reindex(columns=feature_columns, fill_value=0)

    return row, det_cost


def predict_cost(f: PreQuoteFeatureSet, residual_std: float = None) -> dict:
    """
    Returns {p10, p50, p90, data_confidence, model_version}.
    residual_std: pass a precomputed global or bucketed std (from calibration
    step). If None, falls back to a stored default computed at training time.
    """
    artifact = _load_artifact()
    model = artifact["model"]
    defaults = artifact["defaults"]
    feature_columns = artifact["feature_columns"]
    version = artifact["version"]

    row, det_cost = _build_single_feature_row(f, defaults, feature_columns)

    resid_pred = model.predict(row)[0]
    p50 = det_cost + resid_pred

    std = residual_std if residual_std is not None else artifact.get("residual_std", p50 * 0.15)

    p10 = max(p50 - Z_80 * std, 0)
    p90 = p50 + Z_80 * std

    return {
        "p10": float(p10),
        "p50": float(p50),
        "p90": float(p90),
        "data_confidence": float(f.source_confidence) if f.source_confidence is not None else None,
        "model_version": version,
    }