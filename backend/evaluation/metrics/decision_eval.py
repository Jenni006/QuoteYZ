"""
Runs the decision engine on the full held-out test set and reports:
- precision/recall/F1 for catching loss-making jobs
- false acceptance rate (headline risk metric)
"""
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score

from app.ml.models.train_cost_model import row_to_prequote, build_feature_matrix
from app.services.decision_engine.decision import make_decision

MODEL_PATH = "app/ml/models/artifacts/cost_residual_model.joblib"
Z_80 = 1.2816


def main():
    df = pd.read_csv("data/processed/jobs.csv")
    df = df.dropna(subset=["pre_quoted_price"])

    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    defaults = artifact["defaults"]
    feature_columns = artifact["feature_columns"]
    residual_std = artifact["residual_std"]

    X_test = build_feature_matrix(test_df, defaults).reindex(columns=feature_columns, fill_value=0)
    det_cost_test = X_test["deterministic_cost"].values

    # Batch predict — one call for the whole test set, not per-row
    resid_pred = model.predict(X_test)
    p50 = det_cost_test + resid_pred
    p10 = np.maximum(p50 - Z_80 * residual_std, 0)
    p90 = p50 + Z_80 * residual_std

    offer_prices = test_df["pre_quoted_price"].values
    actual_margins = test_df["post_actual_margin"].values
    confidences = test_df["pre_source_confidence"].values

    results = []
    for i in range(len(test_df)):
        decision_result = make_decision(
            offer_price=offer_prices[i],
            p10=p10[i],
            p50=p50[i],
            p90=p90[i],
            data_confidence=confidences[i],
        )
        results.append({
            "actually_lost_money": actual_margins[i] < 0,
            "recommended_accept": decision_result["decision"] == "ACCEPT",
            "flagged_as_bad": decision_result["decision"] in ("REPRICE", "REJECT"),
            "decision": decision_result["decision"],
        })

    res_df = pd.DataFrame(results)

    y_true = res_df["actually_lost_money"].astype(int)
    y_pred_flag = res_df["flagged_as_bad"].astype(int)

    precision = precision_score(y_true, y_pred_flag, zero_division=0)
    recall = recall_score(y_true, y_pred_flag, zero_division=0)
    f1 = f1_score(y_true, y_pred_flag, zero_division=0)

    accepted = res_df[res_df["recommended_accept"]]
    false_acceptance_rate = (
        accepted["actually_lost_money"].mean() * 100 if len(accepted) > 0 else 0.0
    )

    print(f"Test set size: {len(res_df)}")
    print(f"Actually loss-making jobs: {y_true.sum()} ({y_true.mean()*100:.2f}%)")
    print()
    print("--- Loss-job detection (flagged as REPRICE/REJECT) ---")
    print(f"Precision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")
    print(f"F1:        {f1:.3f}")
    print()
    print("--- Headline risk metric ---")
    print(f"Jobs recommended ACCEPT: {len(accepted)}")
    print(f"False acceptance rate (accepted jobs that actually lost money): {false_acceptance_rate:.2f}%")
    print()
    print("--- Decision breakdown ---")
    print(res_df["decision"].value_counts())


if __name__ == "__main__":
    main()