import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

from app.schemas.job import PreQuoteFeatureSet
from app.services.cost_engine.deterministic import deterministic_cost, compute_field_medians


NUMERIC_FIELDS = [
    "setup_hours", "runtime_hours", "labour_hours", "material_cost",
    "labour_rate", "machine_rate", "tooling_cost", "overhead",
    "expected_scrap_rate", "expected_rework_rate",
]
CATEGORICAL_FIELDS = ["material", "machine_group", "product"]


def mape(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100


def row_to_prequote(row) -> PreQuoteFeatureSet:
    return PreQuoteFeatureSet(
        id=row["pre_id"],
        product=row["pre_product"],
        material=row["pre_material"],
        quantity=row["pre_quantity"],
        machine_group=row["pre_machine_group"],
        setup_hours=row["pre_setup_hours"] if pd.notna(row["pre_setup_hours"]) else None,
        runtime_hours=row["pre_runtime_hours"] if pd.notna(row["pre_runtime_hours"]) else None,
        labour_hours=row["pre_labour_hours"] if pd.notna(row["pre_labour_hours"]) else None,
        material_cost=row["pre_material_cost"] if pd.notna(row["pre_material_cost"]) else None,
        labour_rate=row["pre_labour_rate"] if pd.notna(row["pre_labour_rate"]) else None,
        machine_rate=row["pre_machine_rate"] if pd.notna(row["pre_machine_rate"]) else None,
        tooling_cost=row["pre_tooling_cost"] if pd.notna(row["pre_tooling_cost"]) else None,
        overhead=row["pre_overhead"] if pd.notna(row["pre_overhead"]) else None,
        expected_scrap_rate=row["pre_expected_scrap_rate"] if pd.notna(row["pre_expected_scrap_rate"]) else None,
        expected_rework_rate=row["pre_expected_rework_rate"] if pd.notna(row["pre_expected_rework_rate"]) else None,
        delivery_days=row["pre_delivery_days"],
        quoted_price=row["pre_quoted_price"] if pd.notna(row["pre_quoted_price"]) else None,
        source_confidence=row["pre_source_confidence"],
    )


def build_feature_matrix(df: pd.DataFrame, defaults: dict) -> pd.DataFrame:
    """
    Build ML features:
    - numeric fields, median-filled, WITH a missing-indicator flag per field
      (so the model can learn 'this was estimated, not observed')
    - deterministic_cost as a feature (lets ML focus on the residual pattern)
    - categorical fields one-hot encoded
    - quantity, delivery_days as-is
    """
    rows = []
    for _, row in df.iterrows():
        pq = row_to_prequote(row)
        det_cost = deterministic_cost(pq, defaults)

        feat = {"quantity": pq.quantity, "delivery_days": pq.delivery_days,
                "deterministic_cost": det_cost, "source_confidence": pq.source_confidence}

        for field in NUMERIC_FIELDS:
            val = getattr(pq, field)
            feat[f"{field}_missing"] = 1 if val is None else 0
            feat[field] = defaults[field] if val is None else val

        for field in CATEGORICAL_FIELDS:
            feat[field] = getattr(pq, field)

        rows.append(feat)

    X = pd.DataFrame(rows)
    X = pd.get_dummies(X, columns=CATEGORICAL_FIELDS, dummy_na=False)
    return X


def main():
    df = pd.read_csv("data/processed/jobs.csv")
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    defaults = compute_field_medians(train_df)

    X_train = build_feature_matrix(train_df, defaults)
    X_test = build_feature_matrix(test_df, defaults)

    # Align columns (in case a category is missing from one split)
    X_train, X_test = X_train.align(X_test, join="left", axis=1, fill_value=0)

    det_cost_train = X_train["deterministic_cost"].values
    det_cost_test = X_test["deterministic_cost"].values

    y_train_actual = train_df["post_actual_cost"].values
    y_test_actual = test_df["post_actual_cost"].values

    # Residual target
    y_train_resid = y_train_actual - det_cost_train
    y_test_resid = y_test_actual - det_cost_test

    models = {
        "Random Forest": RandomForestRegressor(n_estimators=300, max_depth=8, random_state=42, n_jobs=-1),
        # quick check — not required, just curiosity/robustness
        "XGBoost": XGBRegressor(n_estimators=500, max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, random_state=42),
    }
    print(f"{'Model':<25}{'MAE':>12}{'RMSE':>12}{'MAPE %':>12}")

    # Print baselines again for direct comparison
    naive_pred = np.full_like(y_test_actual, train_df["post_actual_cost"].mean())
    print(f"{'Naive (mean)':<25}{mean_absolute_error(y_test_actual, naive_pred):>12.2f}"
          f"{np.sqrt(mean_squared_error(y_test_actual, naive_pred)):>12.2f}{mape(y_test_actual, naive_pred):>12.2f}")

    formula_pred = det_cost_test
    print(f"{'Deterministic formula':<25}{mean_absolute_error(y_test_actual, formula_pred):>12.2f}"
          f"{np.sqrt(mean_squared_error(y_test_actual, formula_pred)):>12.2f}{mape(y_test_actual, formula_pred):>12.2f}")

    best_model, best_mape = None, float("inf")

    for name, model in models.items():
        model.fit(X_train, y_train_resid)
        resid_pred = model.predict(X_test)
        full_pred = det_cost_test + resid_pred  # reconstruct full cost prediction

        mae = mean_absolute_error(y_test_actual, full_pred)
        rmse = np.sqrt(mean_squared_error(y_test_actual, full_pred))
        m = mape(y_test_actual, full_pred)
        print(f"{name:<25}{mae:>12.2f}{rmse:>12.2f}{m:>12.2f}")

        if m < best_mape:
            best_mape = m
            best_model = (name, model)

    # Save the winning model + feature columns + defaults
    Path("app/ml/models/artifacts").mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": best_model[1],
        "model_name": best_model[0],
        "feature_columns": list(X_train.columns),
        "defaults": defaults,
        "version": "cost-model-v0.1",
    }, "app/ml/models/artifacts/cost_residual_model.joblib")

    print(f"\nBest model: {best_model[0]} (MAPE {best_mape:.2f}%) saved to app/ml/models/artifacts/cost_residual_model.joblib")


if __name__ == "__main__":
    main()