from app.schemas.job import PreQuoteFeatureSet


def deterministic_cost(f: PreQuoteFeatureSet, defaults: dict) -> float:
    """
    Layer A: deterministic cost formula.
    Missing fields are filled with dataset-median defaults (passed in),
    computed once from training data — see compute_field_medians().
    """

    material_cost = f.material_cost if f.material_cost is not None else defaults["material_cost"]
    labour_hours = f.labour_hours if f.labour_hours is not None else defaults["labour_hours"]
    labour_rate = f.labour_rate if f.labour_rate is not None else defaults["labour_rate"]
    runtime_hours = f.runtime_hours if f.runtime_hours is not None else defaults["runtime_hours"]
    machine_rate = f.machine_rate if f.machine_rate is not None else defaults["machine_rate"]
    setup_hours = f.setup_hours if f.setup_hours is not None else defaults["setup_hours"]
    tooling_cost = f.tooling_cost if f.tooling_cost is not None else defaults["tooling_cost"]
    overhead = f.overhead if f.overhead is not None else defaults["overhead"]
    expected_scrap_rate = f.expected_scrap_rate if f.expected_scrap_rate is not None else defaults["expected_scrap_rate"]
    expected_rework_rate = f.expected_rework_rate if f.expected_rework_rate is not None else defaults["expected_rework_rate"]

    base_cost = (
        material_cost
        + labour_hours * labour_rate
        + runtime_hours * machine_rate
        + setup_hours * machine_rate
        + tooling_cost
        + overhead
    )

    base_cost *= (1 + expected_scrap_rate + expected_rework_rate)

    return base_cost


def compute_field_medians(df) -> dict:
    """
    Run once on the training split of jobs.csv (pre_* columns) to get
    fallback values for missing fields. Store the result — don't
    recompute per-request in production.
    """
    fields = [
        "material_cost", "labour_hours", "labour_rate", "runtime_hours",
        "machine_rate", "setup_hours", "tooling_cost", "overhead",
        "expected_scrap_rate", "expected_rework_rate",
    ]
    return {field: df[f"pre_{field}"].median() for field in fields}