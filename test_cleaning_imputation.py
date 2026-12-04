import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import load_dataset_file
from data_quality import clean_dataset


class CleaningImputationTests(unittest.TestCase):
    def test_house_dataset_mean_and_median_preserve_shape(self):
        dataset_path = Path(__file__).parent / "data" / "house-train.csv"
        if not dataset_path.exists():
            self.skipTest("Optional house-train.csv fixture is not present.")
        original, _ = load_dataset_file(str(dataset_path))
        numeric_columns = [
            col for col in original.select_dtypes(include="number").columns
            if not pd.api.types.is_bool_dtype(original[col])
        ]
        categorical_columns = original.select_dtypes(
            include=["object", "string", "category", "bool"]
        ).columns.tolist()

        for strategy in ("mean", "median"):
            with self.subTest(strategy=strategy):
                cleaned, summary = clean_dataset(original, {
                    "impute_numerical": {col: strategy for col in numeric_columns},
                    "impute_categorical": {col: "mode" for col in categorical_columns},
                })
                self.assertEqual(cleaned.shape, (1460, 81))
                self.assertTrue(cleaned.columns.equals(original.columns))
                self.assertTrue(cleaned.index.equals(original.index))
                self.assertEqual(summary["initial_rows"], summary["final_rows"])
                self.assertEqual(summary["initial_columns"], summary["final_columns"])
                self.assertEqual(summary["missing_values_after"], 0)

    def test_imputation_skips_row_removal_and_handles_infinite_and_all_missing_values(self):
        original = pd.DataFrame({
            "number": [1.0, np.inf, 3.0, np.nan],
            "all_missing": [np.nan, np.nan, np.nan, np.nan],
            "category": ["x", " ", None, "x"],
            "mixed": ["1", None, "not numeric", "2"],
        }, index=[4, 7, 9, 12])

        cleaned, summary = clean_dataset(original, {
            "drop_missing_rows": True,
            "remove_duplicates": True,
            "impute_numerical": {"number": "mean", "all_missing": "median", "mixed": "mean"},
            "impute_categorical": {"category": "mode"},
        })

        self.assertEqual(cleaned.shape, original.shape)
        self.assertTrue(cleaned.index.equals(original.index))
        self.assertEqual(cleaned["number"].tolist(), [1.0, 2.0, 3.0, 2.0])
        self.assertEqual(cleaned["all_missing"].tolist(), [0.0] * 4)
        self.assertEqual(cleaned["category"].tolist(), ["x"] * 4)
        self.assertEqual(cleaned["mixed"].tolist(), original["mixed"].tolist())
        self.assertEqual(summary["rows_removed"], 0)
        self.assertTrue(any(
            item["operation"] == "drop_missing_rows_skipped"
            for item in summary["changes_log"]
        ))

    def test_constant_imputation_handles_all_missing_categorical_column(self):
        original = pd.DataFrame({
            "category": pd.Series([None, None], dtype="string"),
            "numeric": [1, 2],
        })

        cleaned, summary = clean_dataset(original, {
            "impute_categorical": "constant",
            "categorical_fill_value": "Missing",
        })

        self.assertEqual(cleaned["category"].tolist(), ["Missing", "Missing"])
        self.assertEqual(cleaned.shape, original.shape)
        self.assertEqual(summary["missing_values_after"], 0)

    def test_all_rows_cannot_be_dropped_and_returned_as_success(self):
        original = pd.DataFrame({"value": [None, None]})

        with self.assertRaisesRegex(ValueError, "empty dataset"):
            clean_dataset(original, {"drop_missing_rows": True})


if __name__ == "__main__":
    unittest.main()
