from pydantic import BaseModel


class PreQuoteFeatureSet(BaseModel):
      id: str
      product: str
      material: str
      quantity: int
      machine_group: str
      setup_hours: float | None
      runtime_hours: float | None
      labour_hours: float | None
      material_cost: float | None
      labour_rate: float | None
      machine_rate: float | None
      tooling_cost: float | None
      overhead: float | None
      expected_scrap_rate: float | None
      expected_rework_rate: float | None
      delivery_days: int
      quoted_price: float | None
      source_confidence: float | None

class PostJobOutcomeSet(BaseModel):
      job_id: str
      actual_cost: float
      actual_margin: float
      final_scrap_rate: float
      final_rework_rate: float
      actual_delivery_days: int

class Job(BaseModel):
      pre_quote: PreQuoteFeatureSet
      post_job: PostJobOutcomeSet | None = None  # None until job is executed
      source_type: str   # "public_dataset" | "synthetic_calibrated"
      generator_version: str | None = None