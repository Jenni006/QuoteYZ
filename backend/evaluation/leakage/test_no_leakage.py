from app.schemas.job import PreQuoteFeatureSet


def test_prequote_has_no_outcome_fields():
      prequote_fields = set(PreQuoteFeatureSet.model_fields.keys())
      forbidden = {"actual_cost", "actual_margin", "final_scrap_rate", "final_rework_rate"}
      assert prequote_fields.isdisjoint(forbidden)