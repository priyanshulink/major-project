import subprocess
import sys
import tempfile
import unittest
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from ml_modeling import generate_ml_model


class MLModelingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset_path = Path(__file__).parent / "data" / "house-train.csv"
        cls.house = pd.read_csv(cls.dataset_path) if cls.dataset_path.exists() else None

    def test_house_price_regression_metrics_code_zip_and_standalone_run(self):
        if self.house is None:
            self.skipTest("Optional house-train.csv fixture is not present.")
        original = self.house.copy(deep=True)
        result = generate_ml_model(
            "Build a machine learning model to predict SalePrice using my housing dataset.",
            self.house,
            dataset_filename="house-train.csv",
        )

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["task_type"], "regression")
        self.assertEqual(result["target_column"], "SalePrice")
        self.assertEqual(result["input_shape"], (1460, 81))
        self.assertIn("Id", result["identifier_columns_excluded"])
        self.assertNotIn("Id", result["feature_columns"])
        self.assertEqual(result["test_rows"], 292)
        self.assertEqual(result["training_rows"], 1168)
        self.assertGreater(result["missing_values"], 0)
        self.assertEqual(
            set(result["metrics"][0]).difference({"algorithm"}),
            {"mae", "mse", "rmse", "r2"},
        )
        self.assertTrue(np.isfinite(result["metrics"][0]["rmse"]))
        self.assertIn("ColumnTransformer", result["source_code"])
        self.assertIn("train_test_split", result["source_code"])
        with zipfile.ZipFile(BytesIO(result["project_zip"])) as project:
            self.assertEqual(
                set(project.namelist()),
                {"train.py", "requirements.txt", "README.md"},
            )
            self.assertEqual(project.read("train.py").decode("utf-8"), result["source_code"])

        with tempfile.TemporaryDirectory() as temp_dir:
            script_path = Path(temp_dir) / "train.py"
            script_path.write_text(result["source_code"], encoding="utf-8")
            completed = subprocess.run(
                [
                    sys.executable,
                    str(script_path),
                    "--data",
                    str(self.dataset_path),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertIn('"rmse"', completed.stdout)
        pd.testing.assert_frame_equal(self.house, original)

    def test_classification_comparison_handles_mixed_categories_and_excludes_ids(self):
        frame = pd.DataFrame({
            "CustomerId": range(60),
            "age": [20 + index % 35 for index in range(60)],
            "mixed": [index if index % 2 else f"group-{index % 4}" for index in range(60)],
            "segment": [None if index % 9 == 0 else f"s{index % 3}" for index in range(60)],
            "Churn": ["yes" if index % 3 == 0 else "no" for index in range(60)],
            "all_missing": [np.nan] * 60,
            "all_infinite": [np.inf] * 60,
        })
        result = generate_ml_model(
            "Compare Logistic Regression, Decision Tree and Random Forest to classify Churn.",
            frame,
            dataset_filename="customers.csv",
        )

        self.assertEqual(result["task_type"], "classification")
        self.assertEqual(result["target_column"], "Churn")
        self.assertEqual(
            [metric["algorithm"] for metric in result["metrics"]],
            ["Logistic Regression", "Decision Tree", "Random Forest"],
        )
        self.assertIn("CustomerId", result["identifier_columns_excluded"])
        self.assertIn("all_missing", result["all_missing_columns_excluded"])
        self.assertIn("all_infinite", result["all_missing_columns_excluded"])
        self.assertTrue(all("confusion_matrix" in metric for metric in result["metrics"]))

    def test_clustering_and_unclear_target_behavior(self):
        frame = pd.DataFrame({
            "Id": range(30),
            "x": np.arange(30, dtype=float),
            "group": ["A"] * 10 + ["B"] * 10 + ["C"] * 10,
        })
        clustering = generate_ml_model(
            "Cluster these records with K-Means.", frame
        )
        needs_target = generate_ml_model(
            "Build a model using this dataset.", frame
        )

        self.assertEqual(clustering["task_type"], "clustering")
        self.assertEqual(clustering["metrics"][0]["algorithm"], "K-Means")
        self.assertEqual(clustering["identifier_columns_excluded"], ["Id"])
        self.assertIn("silhouette_score", clustering["metrics"][0])
        self.assertEqual(needs_target["status"], "needs_target")
        self.assertIn("group", needs_target["target_options"])


if __name__ == "__main__":
    unittest.main()
