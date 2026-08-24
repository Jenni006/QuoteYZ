from app.schemas.job import PreQuoteFeatureSet
from app.ml.models.predict_cost import predict_cost
from app.services.decision_engine.decision import make_decision


def rescale_for_quantity(f: PreQuoteFeatureSet, new_quantity: int) -> PreQuoteFeatureSet:
    """
    Rescales quantity-dependent fields when simulating a different order size.
    Fixed costs (setup_hours, tooling_cost, overhead) stay constant.
    Variable costs (material_cost, runtime_hours) scale linearly.
    labour_hours is partially fixed (setup portion) + partially scaling (runtime portion).
    """
    if f.quantity <= 0:
        raise ValueError("Original quantity must be > 0 to rescale")

    scale = new_quantity / f.quantity

    new_material_cost = f.material_cost * scale if f.material_cost is not None else None
    new_runtime_hours = f.runtime_hours * scale if f.runtime_hours is not None else None

    # labour_hours = setup_portion (fixed) + runtime_portion (scales)
    # We don't know the original split precisely from PreQuoteFeatureSet alone,
    # so approximate: assume ~40% of labour_hours is setup-linked (fixed),
    # 60% is runtime-linked (scales). This matches the generator's
    # setup_hours*0.8 + runtime_hours*[0.08-0.20] ratio roughly.
    new_labour_hours = None
    if f.labour_hours is not None:
        fixed_portion = f.labour_hours * 0.4
        scaling_portion = f.labour_hours * 0.6 * scale
        new_labour_hours = fixed_portion + scaling_portion

    return f.model_copy(update={
        "quantity": new_quantity,
        "material_cost": new_material_cost,
        "runtime_hours": new_runtime_hours,
        "labour_hours": new_labour_hours,
        # setup_hours, tooling_cost, overhead stay the same (fixed costs)
    })

def find_viable_deal(
    f: PreQuoteFeatureSet,
    current_offer_price: float,
    quantity_multipliers: list[float] = [1.0, 1.25, 1.5, 2.0],
    price_multipliers: list[float] = [1.0, 1.05, 1.10, 1.15],
) -> dict:
    """
    Grid search over quantity x price combinations. Returns top viable
    options (ACCEPT decisions), sorted by smallest change from original.
    """
    base_quantity = f.quantity
    base_price_per_unit = current_offer_price / base_quantity

    candidates = []

    for qty_mult in quantity_multipliers:
        new_quantity = max(1, int(base_quantity * qty_mult))
        rescaled_features = rescale_for_quantity(f, new_quantity)

        prediction = predict_cost(rescaled_features)

        for price_mult in price_multipliers:
            new_price_per_unit = base_price_per_unit * price_mult
            new_offer_price = new_price_per_unit * new_quantity

            decision_result = make_decision(
                offer_price=new_offer_price,
                p10=prediction["p10"],
                p50=prediction["p50"],
                p90=prediction["p90"],
                data_confidence=prediction["data_confidence"],
            )

            if decision_result["decision"] in ("ACCEPT", "NEGOTIATE"):
                change_score = abs(qty_mult - 1.0) + abs(price_mult - 1.0)
                candidates.append({
                    "quantity": new_quantity,
                    "price_per_unit": round(new_price_per_unit, 2),
                    "total_price": round(new_offer_price, 2),
                    "expected_margin": decision_result["expected_margin"],
                    "downside_margin": decision_result["downside_margin"],
                    "decision": decision_result["decision"],
                    "change_score": change_score,
                })

    candidates.sort(key=lambda c: c["change_score"])
    return {
        "current_quantity": base_quantity,
        "current_price": current_offer_price,
        "viable_options": candidates[:3],
        "found_viable_deal": len(candidates) > 0,
    }