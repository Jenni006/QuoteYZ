DECISION_POLICY = {
    "version": "decision-policy-v0.1",
    "target_margin": 0.15,           # minimum acceptable expected margin
    "downside_margin_floor": 0.05,   # P90-cost-based margin must stay above this
    "min_confidence_for_accept": 0.70,  # data_confidence threshold to allow auto-ACCEPT
}