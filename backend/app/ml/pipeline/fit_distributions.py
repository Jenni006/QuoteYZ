from pathlib import Path

import json
import numpy as np
import pandas as pd


# Paths

PROJECT_ROOT = Path(__file__).resolve().parents[4]

QUALITY_DATA = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "manufacturing_quality"
    / "manufacturing_quality_decisions_10000.csv"
)

SCALE_DATA = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "economies_of_scale"
    / "EconomiesOfScale.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "metadata"
    / "fitted_distributions.json"
)


# Helpers

def machine_age_bucket(age: float) -> str:
    """Convert machine age into a stable categorical bucket."""
    if age < 2:
        return "0-2"
    elif age < 5:
        return "2-5"
    elif age < 10:
        return "5-10"
    else:
        return "10+"


def safe_float(value):
    """Convert NumPy values into JSON-safe Python floats."""
    if pd.isna(value):
        return None
    return float(value)


# Quality / Rework distributions

def fit_quality_distributions() -> dict:
    df = pd.read_csv(QUALITY_DATA)

    # Convert machine age into buckets.
    df["machine_age_bucket"] = df["machine_age_yrs"].apply(
        machine_age_bucket
    )

    grouped = (
        df.groupby(["material_grade", "machine_age_bucket"])
        .agg(
            scrap_rate_mean=("scrap", "mean"),
            rework_rate_mean=("decision_rework", "mean"),
            cycle_time_mean=("total_cycle_time_min", "mean"),
            cycle_time_std=("total_cycle_time_min", "std"),
            cycle_time_p10=("total_cycle_time_min", lambda x: x.quantile(0.10)),
            cycle_time_p50=("total_cycle_time_min", lambda x: x.quantile(0.50)),
            cycle_time_p90=("total_cycle_time_min", lambda x: x.quantile(0.90)),
            sample_count=("event_id", "count"),
        )
        .reset_index()
    )

    distributions = {}

    for _, row in grouped.iterrows():
        material = str(row["material_grade"])
        age_bucket = str(row["machine_age_bucket"])

        key = f"{material}|{age_bucket}"

        distributions[key] = {
            "material_grade": material,
            "machine_age_bucket": age_bucket,
            "sample_count": int(row["sample_count"]),
            "scrap_rate": {
                "mean": safe_float(row["scrap_rate_mean"])
            },
            "rework_rate": {
                "mean": safe_float(row["rework_rate_mean"])
            },
            "cycle_time_min": {
                "mean": safe_float(row["cycle_time_mean"]),
                "std": safe_float(row["cycle_time_std"]),
                "p10": safe_float(row["cycle_time_p10"]),
                "p50": safe_float(row["cycle_time_p50"]),
                "p90": safe_float(row["cycle_time_p90"])
            }
        }

    return distributions

# Economies of Scale

def fit_scale_curve() -> dict:
    df = pd.read_csv(SCALE_DATA)

    quantity_col = "Number of Units"
    cost_col = "Manufacturing Cost"

    df = df[[quantity_col, cost_col]].dropna()

    # Remove invalid values.
    df = df[
        (df[quantity_col] > 0)
        & (df[cost_col] > 0)
    ].copy()

    # Model:
    #
    # cost_per_unit = a + b / quantity
    #
    # Rearranged:
    #
    # cost_per_unit = a * 1 + b * (1 / quantity)
    #
    df["cost_per_unit"] = (
        df[cost_col] / df[quantity_col]
    )

    x = 1 / df[quantity_col].to_numpy()
    y = df["cost_per_unit"].to_numpy()

    # Linear least-squares fit.
    X = np.column_stack([
        np.ones(len(x)),
        x
    ])

    coefficients, _, _, _ = np.linalg.lstsq(
        X,
        y,
        rcond=None
    )

    a = coefficients[0]
    b = coefficients[1]

    predictions = X @ coefficients

    ss_res = np.sum((y - predictions) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)

    r_squared = (
        1 - (ss_res / ss_tot)
        if ss_tot > 0
        else 0.0
    )

    return {
        "model": "cost_per_unit = a + b / quantity",
        "a": safe_float(a),
        "b": safe_float(b),
        "r_squared": safe_float(r_squared),
        "sample_count": int(len(df)),
        "quantity_min": int(df[quantity_col].min()),
        "quantity_max": int(df[quantity_col].max())
    }

# Main

def main():
    print("Loading manufacturing quality dataset...")
    quality_distributions = fit_quality_distributions()

    print(
        f"Fitted {len(quality_distributions)} "
        "material × machine-age distributions."
    )

    print("Fitting economies-of-scale curve...")
    scale_curve = fit_scale_curve()

    output = {
        "generator_calibration_version": "v1.0",
        "quality_distributions": quality_distributions,
        "economies_of_scale": scale_curve
    }

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            output,
            f,
            indent=2
        )

    print(f"\nSaved fitted distributions to:")
    print(OUTPUT_FILE)

    print("\nEconomies-of-scale fit:")
    print(
        f"  a = {scale_curve['a']:.4f}"
    )
    print(
        f"  b = {scale_curve['b']:.4f}"
    )
    print(
        f"  R² = {scale_curve['r_squared']:.4f}"
    )


if __name__ == "__main__":
    main()