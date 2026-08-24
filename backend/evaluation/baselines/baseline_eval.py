import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

from app.schemas.job import PreQuoteFeatureSet
from app.services.cost_engine.deterministic import deterministic_cost, compute_field_medians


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


def main():
    df = pd.read_csv("data/processed/jobs.csv")

    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    defaults = compute_field_medians(train_df)
    y_true = test_df["post_actual_cost"].values

    # Baseline 1: naive mean
    mean_cost = train_df["post_actual_cost"].mean()
    y_pred_naive = np.full_like(y_true, mean_cost)

    # Baseline 2: deterministic formula
    y_pred_formula = np.array([
        deterministic_cost(row_to_prequote(row), defaults)
        for _, row in test_df.iterrows()
    ])

    results = {
        "Naive (mean)": y_pred_naive,
        "Deterministic formula": y_pred_formula,
    }

    print(f"{'Model':<25}{'MAE':>12}{'RMSE':>12}{'MAPE %':>12}")
    for name, y_pred in results.items():
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        m = mape(y_true, y_pred)
        print(f"{name:<25}{mae:>12.2f}{rmse:>12.2f}{m:>12.2f}")


if __name__ == "__main__":
    main()