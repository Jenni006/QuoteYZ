from __future__ import annotations

import json
import random
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from app.schemas.job import PreQuoteFeatureSet, PostJobOutcomeSet, Job


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[4]

DISTRIBUTIONS_FILE = (
    PROJECT_ROOT
    / "data"
    / "metadata"
    / "fitted_distributions.json"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "jobs.csv"
)


# ============================================================
# Hidden ground-truth state
# ============================================================
#
# IMPORTANT:
# This class is NEVER exposed to the prediction model.
#
# It represents what is actually true about the job before
# quoting and before execution.
# ============================================================

@dataclass
class TrueJobState:
    job_id: str

    product: str
    material: str
    quantity: int
    machine_group: str

    setup_hours: float
    runtime_hours: float
    labour_hours: float

    material_cost: float
    labour_rate: float
    machine_rate: float
    tooling_cost: float
    overhead: float

    true_scrap_rate: float
    true_rework_rate: float

    delivery_days: int

    # Customer/shop's underlying expected values before
    # estimation noise is introduced.
    expected_scrap_rate: float
    expected_rework_rate: float


# ============================================================
# Load calibration data
# ============================================================

def load_distributions() -> dict:
    with open(
        DISTRIBUTIONS_FILE,
        "r",
        encoding="utf-8"
    ) as f:
        return json.load(f)


# ============================================================
# Utility functions
# ============================================================

def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(value, maximum))


def positive_normal(
    rng: np.random.Generator,
    mean: float,
    std: float,
    minimum: float = 0.01
) -> float:
    value = rng.normal(mean, std)

    return max(minimum, float(value))


def choose_material_and_age(
    rng: np.random.Generator,
    distributions: dict
) -> tuple[str, str]:

    keys = list(distributions.keys())

    selected = rng.choice(keys)

    material, age_bucket = selected.split("|")

    return material, age_bucket


# ============================================================
# True Job State
# ============================================================

def generate_true_job_state(
    seed: int,
    distributions: dict
) -> TrueJobState:

    rng = np.random.default_rng(seed)

    material, age_bucket = choose_material_and_age(
        rng,
        distributions["quality_distributions"]
    )

    calibration = distributions["quality_distributions"][
        f"{material}|{age_bucket}"
    ]

    # --------------------------------------------------------
    # Quantity
    # --------------------------------------------------------

    quantity = int(
        rng.lognormal(
            mean=np.log(250),
            sigma=0.9
        )
    )

    quantity = int(
        clamp(quantity, 10, 5000)
    )

    # --------------------------------------------------------
    # Machine
    # --------------------------------------------------------

    machine_group = f"AGE_{age_bucket}"

    # --------------------------------------------------------
    # Cycle-time behavior
    # --------------------------------------------------------

    cycle_mean = calibration["cycle_time_min"]["mean"]
    cycle_std = calibration["cycle_time_min"]["std"]

    if cycle_std is None or cycle_std <= 0:
        cycle_std = max(cycle_mean * 0.15, 1.0)

    cycle_time_per_unit = positive_normal(
        rng,
        cycle_mean,
        cycle_std,
        minimum=1.0
    )

    # Convert process cycle behavior into hours.
    runtime_hours = (
        quantity * cycle_time_per_unit / 60
    )

    # --------------------------------------------------------
    # Setup
    # --------------------------------------------------------

    setup_hours = positive_normal(
        rng,
        mean=2.5,
        std=0.8,
        minimum=0.5
    )

    # --------------------------------------------------------
    # Labour
    # --------------------------------------------------------

    labour_hours = (
        setup_hours * 0.8
        + runtime_hours * rng.uniform(0.08, 0.20)
    )

    # --------------------------------------------------------
    # Rates
    # --------------------------------------------------------

    labour_rate = float(
        rng.uniform(18, 45)
    )

    machine_rate = float(
        rng.uniform(35, 110)
    )

    # --------------------------------------------------------
    # Material cost
    # --------------------------------------------------------

    material_cost_per_unit = float(
        rng.uniform(4, 35)
    )

    material_cost = (
        quantity * material_cost_per_unit
    )

    # --------------------------------------------------------
    # Tooling
    # --------------------------------------------------------

    tooling_cost = float(
        rng.uniform(50, 800)
    )

    # --------------------------------------------------------
    # Overhead
    # --------------------------------------------------------

    overhead = float(
        rng.uniform(100, 1500)
    )

    # --------------------------------------------------------
    # Scrap / rework
    # --------------------------------------------------------

    expected_scrap_rate = calibration[
        "scrap_rate"
    ]["mean"]

    expected_rework_rate = calibration[
        "rework_rate"
    ]["mean"]

    # The shop's expectation is itself imperfect.
    expected_scrap_rate = clamp(
        rng.normal(
            expected_scrap_rate,
            max(expected_scrap_rate * 0.20, 0.005)
        ),
        0.0,
        0.30
    )

    expected_rework_rate = clamp(
        rng.normal(
            expected_rework_rate,
            max(expected_rework_rate * 0.20, 0.005)
        ),
        0.0,
        0.40
    )

    # --------------------------------------------------------
    # TRUE execution behavior
    #
    # This is intentionally NOT identical to expectations.
    # --------------------------------------------------------

    true_scrap_rate = clamp(
        rng.normal(
            expected_scrap_rate,
            max(expected_scrap_rate * 0.35, 0.01)
        ),
        0.0,
        0.50
    )

    true_rework_rate = clamp(
        rng.normal(
            expected_rework_rate,
            max(expected_rework_rate * 0.35, 0.01)
        ),
        0.0,
        0.60
    )

    # --------------------------------------------------------
    # Delivery
    # --------------------------------------------------------

    delivery_days = int(
        clamp(
            np.ceil(
                setup_hours / 8
                + runtime_hours / 16
                + rng.normal(2.0, 1.0)
            ),
            1,
            90
        )
    )

    return TrueJobState(
        job_id=str(uuid.uuid4()),
        product=f"Product-{rng.integers(1, 8)}",
        material=material,
        quantity=quantity,
        machine_group=machine_group,
        setup_hours=setup_hours,
        runtime_hours=runtime_hours,
        labour_hours=labour_hours,
        material_cost=material_cost,
        labour_rate=labour_rate,
        machine_rate=machine_rate,
        tooling_cost=tooling_cost,
        overhead=overhead,
        true_scrap_rate=true_scrap_rate,
        true_rework_rate=true_rework_rate,
        delivery_days=delivery_days,
        expected_scrap_rate=expected_scrap_rate,
        expected_rework_rate=expected_rework_rate
    )


# ============================================================
# 2.3A — Pre-Quote Generation
# ============================================================

def generate_prequote_features(
    seed: int,
    true_state: TrueJobState | None = None
) -> tuple[PreQuoteFeatureSet, float]:

    distributions = load_distributions()

    if true_state is None:
        true_state = generate_true_job_state(
            seed,
            distributions
        )

    # Separate RNG from the true-state generation.
    rng = np.random.default_rng(seed + 10_000)

    # --------------------------------------------------------
    # Estimation noise
    # --------------------------------------------------------

    setup_hours = max(
        0.1,
        rng.normal(
            true_state.setup_hours,
            max(true_state.setup_hours * 0.15, 0.1)
        )
    )

    runtime_hours = max(
        0.1,
        rng.normal(
            true_state.runtime_hours,
            max(true_state.runtime_hours * 0.08, 0.1)
        )
    )

    labour_hours = max(
        0.1,
        rng.normal(
            true_state.labour_hours,
            max(true_state.labour_hours * 0.10, 0.1)
        )
    )

    material_cost = max(
        0.0,
        rng.normal(
            true_state.material_cost,
            max(true_state.material_cost * 0.05, 1.0)
        )
    )

    labour_rate = max(
        1.0,
        rng.normal(
            true_state.labour_rate,
            true_state.labour_rate * 0.05
        )
    )

    machine_rate = max(
        1.0,
        rng.normal(
            true_state.machine_rate,
            true_state.machine_rate * 0.05
        )
    )

    tooling_cost = max(
        0.0,
        rng.normal(
            true_state.tooling_cost,
            max(true_state.tooling_cost * 0.08, 5)
        )
    )

    overhead = max(
        0.0,
        rng.normal(
            true_state.overhead,
            max(true_state.overhead * 0.10, 10)
        )
    )

    expected_scrap_rate = clamp(
        rng.normal(
            true_state.expected_scrap_rate,
            0.01
        ),
        0.0,
        0.50
    )

    expected_rework_rate = clamp(
        rng.normal(
            true_state.expected_rework_rate,
            0.015
        ),
        0.0,
        0.60
    )

    # --------------------------------------------------------
    # Quote price
    #
    # This is generated from the shop's imperfect estimate,
    # not from actual outcome.
    # --------------------------------------------------------

    estimated_cost = (
        material_cost
        + labour_hours * labour_rate
        + runtime_hours * machine_rate
        + setup_hours * machine_rate
        + tooling_cost
        + overhead
    )

    estimated_cost *= (
        1
        + expected_scrap_rate
        + expected_rework_rate
    )

    optimism_bias = rng.normal(1.0, 0.25)
    estimated_cost *= max(optimism_bias, 0.5)

    quote_margin = rng.uniform(
        0.05,
        0.30
    )

    quoted_price = (
        estimated_cost
        / max(1 - quote_margin, 0.10)
    )

    # --------------------------------------------------------
    # Missing fields
    #
    # 10-30% of optional numeric fields are hidden.
    # --------------------------------------------------------

    optional_fields = [
        "setup_hours",
        "runtime_hours",
        "labour_hours",
        "material_cost",
        "labour_rate",
        "machine_rate",
        "tooling_cost",
        "overhead",
        "expected_scrap_rate",
        "expected_rework_rate",
        "quoted_price"
    ]

    missing_probability = rng.uniform(
        0.10,
        0.30
    )

    values = {
        "setup_hours": setup_hours,
        "runtime_hours": runtime_hours,
        "labour_hours": labour_hours,
        "material_cost": material_cost,
        "labour_rate": labour_rate,
        "machine_rate": machine_rate,
        "tooling_cost": tooling_cost,
        "overhead": overhead,
        "expected_scrap_rate": expected_scrap_rate,
        "expected_rework_rate": expected_rework_rate,
        "quoted_price": quoted_price
    }

    for field in optional_fields:
        if rng.random() < missing_probability:
            values[field] = None

    # --------------------------------------------------------
    # Confidence
    # --------------------------------------------------------

    observed = sum(
        value is not None
        for value in values.values()
    )

    source_confidence = observed / len(values)

    return PreQuoteFeatureSet(
        id=true_state.job_id,
        product=true_state.product,
        material=true_state.material,
        quantity=true_state.quantity,
        machine_group=true_state.machine_group,
        setup_hours=values["setup_hours"],
        runtime_hours=values["runtime_hours"],
        labour_hours=values["labour_hours"],
        material_cost=values["material_cost"],
        labour_rate=values["labour_rate"],
        machine_rate=values["machine_rate"],
        tooling_cost=values["tooling_cost"],
        overhead=values["overhead"],
        expected_scrap_rate=values["expected_scrap_rate"],
        expected_rework_rate=values["expected_rework_rate"],
        delivery_days=true_state.delivery_days,
        quoted_price=values["quoted_price"],
        source_confidence=source_confidence
    ), quoted_price


# ============================================================
# 2.3B — Actual Outcome Generation
# ============================================================

def generate_actual_outcome(
    true_state: TrueJobState,
    seed: int,
    quoted_price: float
) -> PostJobOutcomeSet:

    # IMPORTANT:
    # This RNG is deliberately independent from the
    # pre-quote estimation RNG.
    rng = np.random.default_rng(
        seed + 20_000
    )

    # --------------------------------------------------------
    # Execution noise
    # --------------------------------------------------------

    setup_overrun = rng.lognormal(
        mean=0.0,
        sigma=0.12
    )

    runtime_overrun = rng.lognormal(
        mean=0.0,
        sigma=0.08
    )

    actual_setup_hours = (
        true_state.setup_hours
        * setup_overrun
    )

    actual_runtime_hours = (
        true_state.runtime_hours
        * runtime_overrun
    )

    actual_labour_hours = (
        true_state.labour_hours
        * rng.lognormal(
            mean=0.0,
            sigma=0.10
        )
    )

    # --------------------------------------------------------
    # Independent scrap / rework variation
    # --------------------------------------------------------

    final_scrap_rate = clamp(
        rng.normal(
            true_state.true_scrap_rate,
            max(
                true_state.true_scrap_rate * 0.25,
                0.005
            )
        ),
        0.0,
        0.70
    )

    final_rework_rate = clamp(
        rng.normal(
            true_state.true_rework_rate,
            max(
                true_state.true_rework_rate * 0.25,
                0.005
            )
        ),
        0.0,
        0.80
    )

    # --------------------------------------------------------
    # Actual cost
    # --------------------------------------------------------

    material_cost = true_state.material_cost * (
        1 + final_scrap_rate
    )

    labour_cost = (
        actual_labour_hours
        * true_state.labour_rate
    )

    machine_cost = (
        (
            actual_setup_hours
            + actual_runtime_hours
        )
        * true_state.machine_rate
    )

    rework_cost = (
        (
            labour_cost
            + machine_cost
        )
        * final_rework_rate
    )

    actual_cost = (
        material_cost
        + labour_cost
        + machine_cost
        + true_state.tooling_cost
        + true_state.overhead
        + rework_cost
    )


    surprise = rng.random()
    if surprise < 0.15:
        shock_multiplier = rng.lognormal(mean=0.35, sigma=0.30)
        actual_cost *= shock_multiplier


    # --------------------------------------------------------
    # Delivery
    # --------------------------------------------------------

    actual_delivery_days = int(
        clamp(
            np.ceil(
                true_state.delivery_days
                * rng.lognormal(
                    mean=0.0,
                    sigma=0.10
                )
            ),
            1,
            120
        )
    )

    actual_margin = (
        quoted_price - actual_cost
    ) / quoted_price

    return PostJobOutcomeSet(
        job_id=true_state.job_id,
        actual_cost=float(actual_cost),
        actual_margin=float(actual_margin),
        final_scrap_rate=float(final_scrap_rate),
        final_rework_rate=float(final_rework_rate),
        actual_delivery_days=actual_delivery_days
    )


# ============================================================
# Dataset generation
# ============================================================

def generate_dataset(
    n_jobs: int = 5000,
    seed: int = 42
) -> pd.DataFrame:

    distributions = load_distributions()

    jobs = []

    for i in range(n_jobs):

        job_seed = seed + i

        # ----------------------------------------------------
        # 1. Hidden truth
        # ----------------------------------------------------

        true_state = generate_true_job_state(
            job_seed,
            distributions
        )

        # ----------------------------------------------------
        # 2. Pre-quote view
        # ----------------------------------------------------

        prequote, true_quoted_price = generate_prequote_features(
            job_seed,
            true_state
        )

        # ----------------------------------------------------
        # 3. Actual outcome
        # ----------------------------------------------------

        outcome = generate_actual_outcome(
            true_state,
            job_seed,
            quoted_price=true_quoted_price
        )

        # ----------------------------------------------------
        # Store only the public Job representation.
        #
        # TrueJobState is NEVER stored.
        # ----------------------------------------------------

        job = Job(
            pre_quote=prequote,
            post_job=outcome,
            source_type="synthetic_calibrated",
            generator_version="v1.0"
        )

        row = {
            **{
                f"pre_{key}": value
                for key, value in prequote.model_dump().items()
            },
            **{
                f"post_{key}": value
                for key, value in outcome.model_dump().items()
                if key != "job_id"
            },
            "source_type": job.source_type,
            "generator_version": job.generator_version
        }

        jobs.append(row)

    return pd.DataFrame(jobs)


# ============================================================
# Main
# ============================================================

def main():

    print("Generating QuoteYZ synthetic jobs...")

    df = generate_dataset(
        n_jobs=5000,
        seed=42
    )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(
        f"Generated {len(df):,} synthetic jobs."
    )

    print(
        f"Saved to:\n{OUTPUT_FILE}"
    )

    print("\nDataset shape:")
    print(df.shape)

    print("\nMissing pre-quote values:")
    print(
        df.filter(
            regex="^pre_"
        ).isna().mean().sort_values(ascending=False).head(10)
    )

    print("\nActual cost summary:")
    print(
        df["post_actual_cost"].describe()
    )

    print("\nActual margin summary:")
    print(
        df["post_actual_margin"].describe()
    )


if __name__ == "__main__":
    main()