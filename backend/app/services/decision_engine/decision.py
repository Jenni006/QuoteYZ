from app.services.decision_engine.policy import DECISION_POLICY


def make_decision(offer_price: float, p10: float, p50: float, p90: float,
                   data_confidence: float | None) -> dict:
    """
    Returns decision + supporting numbers. Pure function — same inputs
    always give same output (needed for reproducibility/audit later).
    """
    policy = DECISION_POLICY
    confidence = data_confidence if data_confidence is not None else 0.5

    expected_margin = (offer_price - p50) / offer_price
    downside_margin = (offer_price - p90) / offer_price

    min_price = p50 / (1 - policy["target_margin"])
    target_price = p50 / (1 - policy["target_margin"] - 0.05)  # small buffer

    if (expected_margin >= policy["target_margin"]
            and downside_margin >= policy["downside_margin_floor"]
            and confidence >= policy["min_confidence_for_accept"]):
        decision = "ACCEPT"
    elif (expected_margin >= policy["target_margin"]
            and downside_margin >= policy["downside_margin_floor"]
            and confidence < policy["min_confidence_for_accept"]):
        decision = "NEGOTIATE"  # economics look good but data too thin to trust fully
    elif (expected_margin >= policy["target_margin"]
            and downside_margin < policy["downside_margin_floor"]):
        decision = "NEGOTIATE"  # viable but risky — reduce risk via terms/qty
    elif expected_margin < policy["target_margin"] and expected_margin > 0:
        decision = "REPRICE"
    else:
        decision = "REJECT"

    return {
        "decision": decision,
        "expected_margin": expected_margin,
        "downside_margin": downside_margin,
        "min_price": min_price,
        "target_price": target_price,
        "policy_version": policy["version"],
        "data_confidence": confidence,
    }