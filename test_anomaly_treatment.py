import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from anomaly_detection import (
    apply_anomaly_treatment,
    classify_numeric_columns,
    detect_iqr_outliers,
    detect_zscore_outliers,
    get_numeric_columns,
)


class AnomalyTreatmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dataset_path = Path(__file__).parent / "data" / "house-train.csv"
        cls.house = pd.read_csv(dataset_path) if dataset_path.exists() else None

    def test_numeric_profile_excludes_ids_and_numeric_codes_by_default(self):
        if self.house is None:
            self.skipTest("Optional house-train.csv fixture is not present.")
        profile = classify_numeric_columns(self.house)

        self.assertIn("Id", profile["identifiers"])
        self.assertIn("MSSubClass", profile["categorical_or_ordinal"])
        self.assertIn("OverallQual", profile["categorical_or_ordinal"])
        self.assertIn("SalePrice", profile["continuous"])
        self.assertNotIn("Id", get_numeric_columns(self.house))

        detected = detect_iqr_outliers(self.house)
        self.assertNotIn("Id", detected["analyzed_columns"])
        self.assertNotIn("MSSubClass", detected["analyzed_columns"])
        explicit_id = detect_iqr_outliers(self.house, columns=["Id"])
        self.assertNotIn("Id", explicit_id["analyzed_columns"])

    def test_iqr_and_zscore_emit_skew_warnings_and_validate_thresholds(self):
        if self.house is None:
            self.skipTest("Optional house-train.csv fixture is not present.")
        iqr = detect_iqr_outliers(self.house, columns=["SalePrice"], multiplier=1.5)
        zscore = detect_zscore_outliers(self.house, columns=["SalePrice"], threshold=3.0)

        self.assertGreater(iqr["column_summaries"][0]["skewness"], 1.0)
        self.assertIn("Highly right-skewed", iqr["column_summaries"][0]["distribution_warning"])
        self.assertIsNotNone(zscore["column_summaries"][0]["warning"])
        with self.assertRaises(ValueError):
            detect_iqr_outliers(self.house, columns=["SalePrice"], multiplier=0)
        with self.assertRaises(ValueError):
            detect_zscore_outliers(self.house, columns=["SalePrice"], threshold=0)

    def test_four_treatments_preserve_source_and_recalculate_statistics(self):
        if self.house is None:
            self.skipTest("Optional house-train.csv fixture is not present.")
        original = self.house.copy(deep=True)
        detected = detect_iqr_outliers(self.house, columns=["SalePrice"])
        self.assertGreater(detected["total_anomalies"], 0)

        kept, keep_summary = apply_anomaly_treatment(
            self.house, detected, ["SalePrice"], "keep"
        )
        self.assertTrue(kept.equals(self.house))
        self.assertIsNot(kept, self.house)
        self.assertEqual(keep_summary["modified_values"], 0)
        self.assertEqual(keep_summary["anomalies_before"], keep_summary["anomalies_after"])

        removed, remove_summary = apply_anomaly_treatment(
            self.house, detected, ["SalePrice"], "remove"
        )
        self.assertLess(len(removed), len(self.house))
        self.assertEqual(remove_summary["removed_rows"], remove_summary["affected_records"])
        self.assertTrue(removed.columns.equals(self.house.columns))
        self.assertTrue(removed.index.isin(self.house.index).all())

        capped, cap_summary = apply_anomaly_treatment(
            self.house, detected, ["SalePrice"], "winsorize"
        )
        self.assertEqual(capped.shape, self.house.shape)
        self.assertGreater(cap_summary["modified_values"], 0)
        self.assertEqual(cap_summary["anomalies_after"], cap_summary["after_detection"]["total_anomalies"])

        lot_area_detection = detect_iqr_outliers(self.house, columns=["LotArea"])
        logged, log_summary = apply_anomaly_treatment(
            self.house, lot_area_detection, ["LotArea"], "log1p"
        )
        self.assertEqual(logged.shape, self.house.shape)
        self.assertTrue(np.allclose(logged["LotArea"], np.log1p(self.house["LotArea"])))
        self.assertGreater(log_summary["modified_values"], 0)
        self.assertEqual(log_summary["anomalies_after"], log_summary["after_detection"]["total_anomalies"])
        pd.testing.assert_frame_equal(self.house, original)

    def test_log1p_rejects_unsuitable_features_and_remove_guards_all_rows(self):
        unsuitable = pd.DataFrame({"value": [-2.0, -1.0, 0.0, 1.0, 2.0]})
        detection = detect_iqr_outliers(unsuitable, columns=["value"])
        with self.assertRaisesRegex(ValueError, "non-negative"):
            apply_anomaly_treatment(unsuitable, detection, ["value"], "log1p")

        all_anomalous = pd.DataFrame({"value": [1.0] * 8 + [1000.0]})
        all_anomalous_detection = detect_iqr_outliers(
            all_anomalous, columns=["value"], multiplier=0.1
        )
        all_anomalous_detection["anomalies"] = [
            {"row_index": index, "column": "value", "value": value}
            for index, value in enumerate(all_anomalous["value"])
        ]
        with self.assertRaisesRegex(ValueError, "every row"):
            apply_anomaly_treatment(
                all_anomalous, all_anomalous_detection, ["value"], "remove"
            )


if __name__ == "__main__":
    unittest.main()
