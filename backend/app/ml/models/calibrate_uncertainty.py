"""
Computes residual std from the test set, stores it in the model artifact,
and checks calibration: what % of actual costs fall inside P10-P90?
"""
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split

from app.ml.models.train_cost_model import row_to_prequote, build_feature_matrix
from app.services.cost_engine.deterministic import compute_field_medians

MODEL_PATH = "app/ml/models/artifacts/cost_residual_model.joblib"
Z_80 = 1.2816


def main():
    df = pd.read_csv("data/processed/jobs.csv")
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    defaults = artifact["defaults"]
    feature_columns = artifact["feature_columns"]

    X_train = build_feature_matrix(train_df, defaults).reindex(columns=feature_columns, fill_value=0)
    X_test = build_feature_matrix(test_df, defaults).reindex(columns=feature_columns, fill_value=0)

    det_cost_train = X_train["deterministic_cost"].values
    det_cost_test = X_test["deterministic_cost"].values

    y_train_actual = train_df["post_actual_cost"].values
    y_test_actual = test_df["post_actual_cost"].values

    # Fit residual std on TRAIN predictions (not test — avoid double-dipping)
    train_resid_pred = model.predict(X_train)
    train_p50 = det_cost_train + train_resid_pred
    train_errors = y_train_actual - train_p50
    residual_std = float(np.std(train_errors))

    print(f"Residual std (from train): {residual_std:.2f}")

    # Apply to test set, check calibration
    test_resid_pred = model.predict(X_test)
    test_p50 = det_cost_test + test_resid_pred
    test_p10 = np.maximum(test_p50 - Z_80 * residual_std, 0)
    test_p90 = test_p50 + Z_80 * residual_std

    inside_band = (y_test_actual >= test_p10) & (y_test_actual <= test_p90)
    coverage = inside_band.mean() * 100

    print(f"Target coverage: 80% (P10-P90 band)")
    print(f"Actual coverage: {coverage:.2f}%")

    if coverage < 70:
        print("WARNING: band too narrow — consider increasing residual_std multiplier.")
    elif coverage > 90:
        print("NOTE: band wider than necessary — could tighten for sharper predictions.")
    else:
        print("Calibration looks reasonable.")

    # Save residual_std into the artifact for predict_cost.py to use
    artifact["residual_std"] = residual_std
    joblib.dump(artifact, MODEL_PATH)
    print(f"\nSaved residual_std={residual_std:.2f} into {MODEL_PATH}")


if __name__ == "__main__":
    main()