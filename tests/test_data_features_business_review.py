"""Synthetic-only fixtures for the proposed Data & Features handoff."""

import unittest

import numpy as np
import pandas as pd

from src.config import EvaluationConfig, RankingConfig, load_config
from src.data.kbp.data_features_review import (
    confirmed_volume_from_recalc,
    map_sectors,
    peer_deviation_by_sector,
    quality_gate,
    sector_snapshot,
)


class BusinessReviewTests(unittest.TestCase):
    def test_config(self):
        for path in ("configs/default.toml", "configs/kbp.toml"):
            cfg = load_config(path).ranking
            self.assertEqual(cfg.k, 60)
            # Решение команды: цена из business_case.md как помеченное предположение.
            self.assertEqual(cfg.gas_price_tenge_per_m3, 77.87)
        self.assertIsNone(RankingConfig().gas_price_tenge_per_m3)  # в коде по умолчанию не задана
        self.assertEqual(RankingConfig(gas_price_tenge_per_m3=77.87).gas_price_tenge_per_m3, 77.87)
        for invalid in (0, -3, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                RankingConfig(gas_price_tenge_per_m3=invalid)

    def test_archived_benchmark_cutoff_is_distinct_from_budget(self):
        from src.models.predictor import load_trained
        from src.models.training import evaluate_injected, load_pipeline_data

        cfg = load_config("configs/default.toml")
        self.assertEqual(cfg.ranking.k, 60)
        self.assertEqual(cfg.evaluation.injected_pattern_k, 100)
        self.assertIsNone(load_config("configs/kbp.toml").evaluation.injected_pattern_k)
        self.assertRaises(ValueError, EvaluationConfig, injected_pattern_k=0)
        artifact = load_trained(cfg, "baseline")
        self.assertIsNotNone(artifact)
        result = evaluate_injected(artifact.model, load_pipeline_data(cfg))
        self.assertEqual(result["recall_by_pattern_k"], 100)
        self.assertEqual(result["recall_by_pattern"], artifact.injected["recall_by_pattern"])

    def test_mapping(self):
        d = {" Bakery ": "food_hospitality", "Metalworks": "manufacturing"}
        series = pd.Series(["bakery", "METALWORKS", "unmapped", None])
        self.assertEqual(
            map_sectors(series, d).tolist(),
            ["food_hospitality", "manufacturing", "unknown", "unknown"],
        )
        with self.assertRaises(ValueError):
            map_sectors(series, {"bakery": "manufacturing", " Bakery ": "food_hospitality"})

    def test_temporal_snapshot(self):
        rows = pd.DataFrame(
            {
                "subscriber_id": ["A", "A", "B", "B"],
                "period": ["2026-01-01", "2026-03-01", "2026-02-01", "2026-02-01"],
                "activity_type": ["bakery", "metal", "bakery", "metal"],
            }
        )
        sectors = sector_snapshot(
            rows,
            {"bakery": "food_hospitality", "metal": "manufacturing"},
            pd.Timestamp("2026-03-01"),
        )
        self.assertEqual(sectors.to_dict(), {"A": "food_hospitality", "B": "unknown"})

    def test_region_and_sector(self):
        values = pd.Series([10.0, 30.0, 1000.0, 20.0, 100.0])
        regions = pd.Series(["R1", "R1", "R2", "R1", "R1"])
        sectors = pd.Series(
            ["retail_wholesale", "retail_wholesale", "retail_wholesale", "manufacturing", "unknown"]
        )
        result = peer_deviation_by_sector(values, regions, sectors, min_group=2)
        np.testing.assert_allclose(result.iloc[:2], [-0.5, 0.5])
        self.assertTrue(result.iloc[2:].isna().all())

    def test_quality_gate(self):
        cohort = pd.DataFrame({"subscriber_id": list("ABCDEFG"), "region": ["R1"] * 6 + ["R2"]})
        data = pd.DataFrame(
            {
                "subscriber_id": list("ABCCDEG"),
                "region": ["R1"] * 6 + ["R2"],
                "period": ["2026-02-01"] * 7,
                "consumption_m3": [0, -2, 4, 4, np.nan, "bad", 20],
            }
        )
        files = pd.DataFrame({"region": ["R1"], "period": ["2026-02-01"]})
        errors, eligible = quality_gate(data, cohort, files, pd.Timestamp("2026-03-01"))
        self.assertEqual(eligible.tolist(), ["A"])
        reasons = errors.groupby("subscriber_id")["reason"].apply(set).to_dict()
        self.assertIn("negative_consumption", reasons["B"])
        self.assertIn("duplicate_month", reasons["C"])
        self.assertIn("invalid_consumption", reasons["D"])
        self.assertIn("invalid_consumption", reasons["E"])
        self.assertIn("missing_subscriber_month", reasons["F"])
        self.assertIn("missing_accepted_310", reasons["G"])
        self.assertNotIn("risk_score", errors)

    def test_nullable_and_future(self):
        cohort = pd.DataFrame({"subscriber_id": ["A", "B"], "region": ["R1", "R1"]})
        data = pd.DataFrame(
            {
                "subscriber_id": ["A", "A", "B"],
                "region": ["R1"] * 3,
                "period": ["2026-02-01", "2026-03-01", "2026-02-01"],
                "consumption_m3": pd.Series([3, -1, pd.NA], dtype="Int64"),
            }
        )
        files = pd.DataFrame({"region": ["R1"], "period": ["2026-02-01"]})
        errors, eligible = quality_gate(data, cohort, files, pd.Timestamp("2026-03-01"))
        self.assertEqual(eligible.tolist(), ["A"])
        self.assertEqual(errors["reason"].tolist(), ["invalid_consumption"])

    def test_recalc_not_confirmed(self):
        self.assertTrue(
            confirmed_volume_from_recalc(pd.Series([2.0, -4.0, 0.0, np.nan])).isna().all()
        )


if __name__ == "__main__":
    unittest.main()
