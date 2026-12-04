"""Safe, local machine-learning workflows for the active dataset."""

import io
import json
import math
import re
import zipfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.cluster import DBSCAN, KMeans

from anomaly_detection import is_identifier_column


MAX_ROWS = 50_000
MAX_COLUMNS = 500
MAX_DBSCAN_ROWS = 10_000
PROJECT_REQUIREMENTS = """pandas
numpy
scikit-learn>=1.2,<2.0
openpyxl
"""

_CLASSIFICATION_ALGORITHMS = {
    "logistic_regression": ("Logistic Regression", LogisticRegression, True),
    "decision_tree_classifier": ("Decision Tree", DecisionTreeClassifier, False),
    "random_forest_classifier": ("Random Forest", RandomForestClassifier, False),
    "knn": ("K-Nearest Neighbors", KNeighborsClassifier, True),
    "svm": ("Support Vector Machine", SVC, True),
}
_REGRESSION_ALGORITHMS = {
    "linear_regression": ("Linear Regression", LinearRegression, True),
    "decision_tree_regressor": ("Decision Tree Regressor", DecisionTreeRegressor, False),
    "random_forest_regressor": ("Random Forest Regressor", RandomForestRegressor, False),
    "gradient_boosting_regressor": (
        "Gradient Boosting Regressor",
        GradientBoostingRegressor,
        False,
    ),
}
_CLUSTERING_ALGORITHMS = {
    "kmeans": ("K-Means", KMeans, True),
    "dbscan": ("DBSCAN", DBSCAN, True),
}


def _column_mentioned(prompt: str, column: Any) -> bool:
    prompt_words = re.sub(r"[^a-z0-9]+", " ", prompt.casefold()).strip()
    column_words = re.sub(r"[^a-z0-9]+", " ", str(column).casefold()).strip()
    if not column_words:
        return False
    return re.search(
        r"(?<![a-z0-9])" + re.escape(column_words) + r"(?![a-z0-9])",
        prompt_words,
    ) is not None


def _infer_target(prompt: str, columns: pd.Index) -> Optional[Any]:
    matches = [
        column for column in columns
        if _column_mentioned(prompt, column)
    ]
    return max(matches, key=lambda value: len(str(value))) if matches else None


def _target_type(prompt: str, series: pd.Series) -> str:
    normalized_prompt = prompt.casefold()
    regression_prompt = re.sub(r"\blogistic regression\b", "", normalized_prompt)
    asks_classification = bool(
        re.search(r"\b(classif(?:y|ication)|churn|fraud|category|categorical)\b", normalized_prompt)
        or re.search(r"\b(logistic regression|knn|k-nearest|support vector|svm)\b", normalized_prompt)
    )
    asks_regression = bool(
        re.search(r"\b(regress(?:ion|or)?|forecast|price|sales)\b", regression_prompt)
    )
    if asks_classification and asks_regression:
        raise ValueError("The request asks for both classification and regression; specify one task.")
    if asks_classification:
        return "classification"
    if asks_regression:
        return "regression"

    if pd.api.types.is_numeric_dtype(series.dtype):
        finite = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        unique_values = finite.nunique()
        integer_like = (
            not finite.empty
            and bool(np.isclose(finite % 1, 0).all())
        )
        if integer_like and unique_values <= min(20, max(2, math.ceil(math.sqrt(len(finite))))):
            return "classification"
        return "regression"
    return "classification"


def _feature_profile(
    frame: pd.DataFrame,
    target_column: Optional[Any],
) -> Tuple[List[Any], List[Any], List[Any], List[Any]]:
    identifiers: List[Any] = []
    numeric_columns: List[Any] = []
    categorical_columns: List[Any] = []
    all_missing_columns: List[Any] = []
    low_cardinality_limit = min(30, max(10, math.ceil(math.sqrt(max(len(frame), 1))))
    )

    for column in frame.columns:
        if column == target_column:
            continue
        series = frame[column]
        if series.isna().all():
            all_missing_columns.append(column)
            continue
        if is_identifier_column(column):
            identifiers.append(column)
            continue
        if pd.api.types.is_numeric_dtype(series.dtype) and not pd.api.types.is_bool_dtype(series.dtype):
            values = pd.to_numeric(series, errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            ).dropna()
            if values.empty:
                all_missing_columns.append(column)
                continue
            integer_like = not values.empty and bool(np.isclose(values % 1, 0).all())
            low_cardinality = (
                integer_like
                and values.nunique() <= low_cardinality_limit
                and values.nunique() / max(len(values), 1) <= 0.05
            )
            (categorical_columns if low_cardinality else numeric_columns).append(column)
        else:
            categorical_columns.append(column)

    features = numeric_columns + categorical_columns
    return features, numeric_columns, categorical_columns, identifiers + all_missing_columns


def _selected_algorithms(prompt: str, task_type: str) -> List[Tuple[str, str]]:
    prompt_lower = prompt.casefold()
    if task_type == "classification":
        catalog = _CLASSIFICATION_ALGORITHMS
        requested = [
            ("logistic_regression", r"\blogistic regression\b"),
            ("decision_tree_classifier", r"\bdecision tree\b"),
            ("random_forest_classifier", r"\brandom forest\b"),
            ("knn", r"\b(knn|k-nearest neighbors?)\b"),
            ("svm", r"\b(svm|support vector machine)\b"),
        ]
    elif task_type == "regression":
        catalog = _REGRESSION_ALGORITHMS
        requested = [
            ("linear_regression", r"\blinear regression\b"),
            ("decision_tree_regressor", r"\bdecision tree(?: regressor)?\b"),
            ("random_forest_regressor", r"\brandom forest(?: regressor)?\b"),
            ("gradient_boosting_regressor", r"\bgradient boosting(?: regressor)?\b"),
        ]
    else:
        catalog = _CLUSTERING_ALGORITHMS
        requested = [
            ("kmeans", r"\b(k-means|kmeans)\b"),
            ("dbscan", r"\bdbscan\b"),
        ]

    selected = [
        (algorithm_id, catalog[algorithm_id][0])
        for algorithm_id, pattern in requested
        if re.search(pattern, prompt_lower)
    ]
    if selected:
        return selected
    default_id = "kmeans" if task_type == "clustering" else (
        "random_forest_classifier"
        if task_type == "classification"
        else "random_forest_regressor"
    )
    return [(default_id, catalog[default_id][0])]


def _create_model(algorithm_id: str) -> Any:
    if algorithm_id == "logistic_regression":
        return LogisticRegression(max_iter=1000, random_state=42)
    if algorithm_id == "decision_tree_classifier":
        return DecisionTreeClassifier(max_depth=12, random_state=42)
    if algorithm_id == "random_forest_classifier":
        return RandomForestClassifier(
            n_estimators=100, max_depth=12, n_jobs=1, random_state=42
        )
    if algorithm_id == "knn":
        return KNeighborsClassifier(n_neighbors=5, n_jobs=1)
    if algorithm_id == "svm":
        return SVC()
    if algorithm_id == "linear_regression":
        return LinearRegression(n_jobs=1)
    if algorithm_id == "decision_tree_regressor":
        return DecisionTreeRegressor(max_depth=12, random_state=42)
    if algorithm_id == "random_forest_regressor":
        return RandomForestRegressor(
            n_estimators=100, max_depth=12, n_jobs=1, random_state=42
        )
    if algorithm_id == "gradient_boosting_regressor":
        return GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=42)
    if algorithm_id == "kmeans":
        return KMeans(n_clusters=3, n_init=10, random_state=42)
    if algorithm_id == "dbscan":
        return DBSCAN(eps=0.5, min_samples=5, n_jobs=1)
    raise ValueError(f"Unsupported model selection: {algorithm_id}")


def _build_pipeline(
    algorithm_id: str,
    numeric_columns: List[Any],
    categorical_columns: List[Any],
    task_type: str,
) -> Pipeline:
    catalog = {
        "classification": _CLASSIFICATION_ALGORITHMS,
        "regression": _REGRESSION_ALGORITHMS,
        "clustering": _CLUSTERING_ALGORITHMS,
    }[task_type]
    scale_features = catalog[algorithm_id][2]
    transformers = []
    if numeric_columns:
        numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale_features:
            numeric_steps.append(("scaler", StandardScaler()))
        transformers.append(
            ("numeric", Pipeline(numeric_steps), numeric_columns)
        )
    if categorical_columns:
        categorical_steps = [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
        transformers.append(
            ("categorical", Pipeline(categorical_steps), categorical_columns)
        )
    preprocessor = ColumnTransformer(transformers, remainder="drop")
    return Pipeline(
        [("preprocessor", preprocessor), ("model", _create_model(algorithm_id))]
    )


def _python_literal(value: Any) -> str:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return repr(value)
    raise ValueError(
        f"Cannot generate portable Python code for column label {value!r}."
    )


def _source_code(
    task_type: str,
    target_column: Optional[Any],
    feature_columns: List[Any],
    numeric_columns: List[Any],
    categorical_columns: List[Any],
    algorithms: List[Tuple[str, str]],
) -> str:
    target_literal = _python_literal(target_column) if target_column is not None else "None"
    feature_literals = ", ".join(_python_literal(value) for value in feature_columns)
    numeric_literals = ", ".join(_python_literal(value) for value in numeric_columns)
    categorical_literals = ", ".join(
        _python_literal(value) for value in categorical_columns
    )
    config_literals = ", ".join(
        "{'id': " + repr(algorithm_id) + ", 'name': " + repr(name) + "}"
        for algorithm_id, name in algorithms
    )
    return f'''"""Standalone training script generated from a validated AutoDS model configuration."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
    mean_squared_error, precision_score, r2_score, recall_score, silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


TASK_TYPE = {task_type!r}
TARGET_COLUMN = {target_literal}
FEATURE_COLUMNS = [{feature_literals}]
NUMERIC_COLUMNS = [{numeric_literals}]
CATEGORICAL_COLUMNS = [{categorical_literals}]
MODEL_CONFIGS = [{config_literals}]
MAX_ROWS = {MAX_ROWS}


def make_model(algorithm_id):
    models = {{
        "logistic_regression": lambda: LogisticRegression(max_iter=1000, random_state=42),
        "decision_tree_classifier": lambda: DecisionTreeClassifier(max_depth=12, random_state=42),
        "random_forest_classifier": lambda: RandomForestClassifier(
            n_estimators=100, max_depth=12, n_jobs=1, random_state=42
        ),
        "knn": lambda: KNeighborsClassifier(n_neighbors=5, n_jobs=1),
        "svm": lambda: SVC(),
        "linear_regression": lambda: LinearRegression(n_jobs=1),
        "decision_tree_regressor": lambda: DecisionTreeRegressor(max_depth=12, random_state=42),
        "random_forest_regressor": lambda: RandomForestRegressor(
            n_estimators=100, max_depth=12, n_jobs=1, random_state=42
        ),
        "gradient_boosting_regressor": lambda: GradientBoostingRegressor(
            n_estimators=100, max_depth=3, random_state=42
        ),
        "kmeans": lambda: KMeans(n_clusters=3, n_init=10, random_state=42),
        "dbscan": lambda: DBSCAN(eps=0.5, min_samples=5, n_jobs=1),
    }}
    return models[algorithm_id]()


def make_pipeline(model, scale_features):
    transformers = []
    if NUMERIC_COLUMNS:
        steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale_features:
            steps.append(("scaler", StandardScaler()))
        transformers.append(("numeric", Pipeline(steps), NUMERIC_COLUMNS))
    if CATEGORICAL_COLUMNS:
        steps = [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
        transformers.append(("categorical", Pipeline(steps), CATEGORICAL_COLUMNS))
    preprocessor = ColumnTransformer(transformers, remainder="drop")
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def main():
    parser = argparse.ArgumentParser(description="Train the generated AutoDS model.")
    parser.add_argument("--data", required=True, help="Path to the source CSV or Excel file.")
    args = parser.parse_args()
    path = Path(args.data)
    if path.suffix.casefold() in {{".xlsx", ".xls"}}:
        frame = pd.read_excel(path)
    else:
        frame = pd.read_csv(path)
    if frame.empty or frame.shape[1] == 0:
        raise ValueError("The supplied dataset has no rows or columns.")
    if len(frame) > MAX_ROWS:
        raise ValueError(f"Dataset exceeds the {{MAX_ROWS}}-row safety limit.")
    if any(config["id"] == "dbscan" for config in MODEL_CONFIGS) and len(frame) > {MAX_DBSCAN_ROWS}:
        raise ValueError(f"DBSCAN is limited to {MAX_DBSCAN_ROWS:,} rows to control memory usage.")
    required = FEATURE_COLUMNS + ([TARGET_COLUMN] if TARGET_COLUMN is not None else [])
    missing_columns = [column for column in required if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"Required columns are missing: {{missing_columns}}")

    if TASK_TYPE == "clustering":
        working = frame
    else:
        working = frame.loc[frame[TARGET_COLUMN].notna()].copy()
    X = working.loc[:, FEATURE_COLUMNS].copy()
    X = X.replace([np.inf, -np.inf], np.nan)
    for column in CATEGORICAL_COLUMNS:
        X[column] = X[column].map(
            lambda value: str(value) if pd.notna(value) else np.nan
        )

    if TASK_TYPE == "clustering":
        for config in MODEL_CONFIGS:
            model = make_model(config["id"])
            pipeline = make_pipeline(model, scale_features=True)
            pipeline.fit(X)
            labels = pipeline.named_steps["model"].labels_
            non_noise = labels != -1 if config["id"] == "dbscan" else np.ones(len(labels), dtype=bool)
            valid_labels = labels[non_noise]
            cluster_count = len(set(valid_labels))
            score = None
            if cluster_count >= 2 and cluster_count < len(valid_labels):
                transformed = pipeline.named_steps["preprocessor"].transform(X)
                score = float(silhouette_score(transformed[non_noise], valid_labels))
            print(json.dumps({{
                "algorithm": config["name"],
                "clusters": int(cluster_count),
                "noise_points": int(np.count_nonzero(labels == -1)) if config["id"] == "dbscan" else 0,
                "silhouette_score": score,
            }}))
        return

    y = working[TARGET_COLUMN]
    if TASK_TYPE == "regression":
        y = pd.to_numeric(y, errors="coerce")
        valid = y.notna() & np.isfinite(y)
        X, y = X.loc[valid], y.loc[valid]
    elif not pd.api.types.is_numeric_dtype(y.dtype):
        y = y.astype(str)
    stratify = None
    if TASK_TYPE == "classification":
        counts = y.value_counts()
        if len(counts) >= 2 and counts.min() >= 2 and math.ceil(0.2 * len(y)) >= len(counts):
            stratify = y
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )
    for config in MODEL_CONFIGS:
        algorithm_id = config["id"]
        scale_features = algorithm_id in {{
            "logistic_regression", "knn", "svm", "linear_regression"
        }}
        pipeline = make_pipeline(make_model(algorithm_id), scale_features)
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        if TASK_TYPE == "classification":
            metrics = {{
                "accuracy": float(accuracy_score(y_test, predictions)),
                "precision_weighted": float(precision_score(y_test, predictions, average="weighted", zero_division=0)),
                "recall_weighted": float(recall_score(y_test, predictions, average="weighted", zero_division=0)),
                "f1_weighted": float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
                "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
            }}
        else:
            mse = mean_squared_error(y_test, predictions)
            metrics = {{
                "mae": float(mean_absolute_error(y_test, predictions)),
                "mse": float(mse),
                "rmse": float(np.sqrt(mse)),
                "r2": float(r2_score(y_test, predictions)),
            }}
        print(json.dumps({{"algorithm": config["name"], "metrics": metrics}}))


if __name__ == "__main__":
    import math
    main()
'''


def _safe_display_name(filename: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", filename.rsplit(".", 1)[0]).strip("._")
    return stem or "dataset"


def _build_project_zip(source: str, filename_stem: str) -> bytes:
    readme = f"""# Generated AutoDS ML project

This project trains the configured model using the dataset you provide.

## Run

1. Install dependencies: `python -m pip install -r requirements.txt`
2. Train and evaluate: `python train.py --data path/to/your_dataset.csv`

The script also accepts Excel workbooks (`.xlsx` or `.xls`). It uses a fixed
scikit-learn pipeline with preprocessing fitted only on the training data.
"""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("train.py", source)
        archive.writestr("requirements.txt", PROJECT_REQUIREMENTS)
        archive.writestr("README.md", readme)
    return buffer.getvalue()


def generate_ml_model(
    prompt: str,
    dataframe: pd.DataFrame,
    target_column: Optional[Any] = None,
    dataset_filename: str = "dataset.csv",
) -> Dict[str, Any]:
    """Train whitelisted scikit-learn pipelines and create reproducible downloads."""
    if not isinstance(dataframe, pd.DataFrame) or dataframe.empty or dataframe.shape[1] == 0:
        raise ValueError("Upload a dataset containing at least one row and one column.")
    if not dataframe.columns.is_unique:
        raise ValueError("Duplicate column names must be resolved before model generation.")
    if len(dataframe) > MAX_ROWS or dataframe.shape[1] > MAX_COLUMNS:
        raise ValueError(
            f"Dataset exceeds the safe training limit of {MAX_ROWS:,} rows or "
            f"{MAX_COLUMNS:,} columns."
        )
    request = str(prompt or "").strip()
    if not request:
        raise ValueError("Enter a natural-language request for the model.")

    clustering_requested = bool(
        re.search(r"\b(cluster(?:ing)?|segment(?:ation)?)\b", request.casefold())
    )
    if clustering_requested:
        task_type = "clustering"
        target_column = None
    else:
        if target_column is None:
            target_column = _infer_target(request, dataframe.columns)
        if target_column is None:
            return {
                "status": "needs_target",
                "target_options": list(dataframe.columns),
            }
        if target_column not in dataframe.columns:
            raise ValueError(f"Target column {target_column!r} is not in the dataset.")
        task_type = _target_type(request, dataframe[target_column])

    if task_type != "clustering":
        target = dataframe[target_column]
        if task_type == "classification" and target.dropna().nunique() < 2:
            raise ValueError("Classification requires at least two target classes.")
        if task_type == "regression" and not pd.api.types.is_numeric_dtype(target.dtype):
            raise ValueError("Regression requires a numeric target column.")

    profile_frame = dataframe.drop(columns=[target_column]) if target_column is not None else dataframe
    feature_columns, numeric_columns, categorical_columns, excluded_columns = (
        _feature_profile(profile_frame, None)
    )
    if not feature_columns:
        raise ValueError("No usable feature columns remain after excluding identifiers and empty columns.")
    if task_type == "clustering" and len(dataframe) < 3:
        raise ValueError("Clustering requires at least three dataset rows.")
    algorithms = _selected_algorithms(request, task_type)
    if task_type == "clustering" and any(
        algorithm_id == "dbscan" for algorithm_id, _ in algorithms
    ) and len(dataframe) > MAX_DBSCAN_ROWS:
        raise ValueError(
            f"DBSCAN is limited to {MAX_DBSCAN_ROWS:,} rows to control memory usage."
        )

    X = dataframe.loc[:, feature_columns].copy()
    X = X.replace([np.inf, -np.inf], np.nan)
    for column in categorical_columns:
        X[column] = X[column].map(
            lambda value: str(value) if pd.notna(value) else np.nan
        )
    for column in numeric_columns:
        X[column] = pd.to_numeric(X[column], errors="coerce")

    warnings: List[str] = []
    if excluded_columns:
        identifiers = [
            column for column in excluded_columns
            if is_identifier_column(column)
        ]
        empty_columns = [
            column for column in excluded_columns if column not in identifiers
        ]
        if identifiers:
            warnings.append(
                "Identifier columns excluded: " + ", ".join(map(str, identifiers))
            )
        if empty_columns:
            warnings.append(
                "All-missing feature columns excluded: "
                + ", ".join(map(str, empty_columns))
            )

    leakage_terms = {"target", "label", "outcome", "future", "post", "after"}
    possible_leakage = []
    target_name = re.sub(r"[^a-z0-9]+", "", str(target_column).casefold())
    for column in feature_columns:
        normalized = re.sub(r"[^a-z0-9]+", "", str(column).casefold())
        tokens = set(re.findall(r"[a-z0-9]+", str(column).casefold()))
        if (target_name and normalized != target_name and normalized.startswith(target_name)) or tokens.intersection(leakage_terms):
            possible_leakage.append(column)
    if possible_leakage:
        warnings.append(
            "Review possible target-leakage features before relying on results: "
            + ", ".join(map(str, possible_leakage))
        )

    metrics: List[Dict[str, Any]] = []
    training_rows = len(dataframe)
    test_rows = 0
    dropped_target_rows = 0

    if task_type == "clustering":
        for algorithm_id, display_name in algorithms:
            model = _build_pipeline(
                algorithm_id, numeric_columns, categorical_columns, task_type
            )
            model.fit(X)
            labels = model.named_steps["model"].labels_
            non_noise = labels != -1 if algorithm_id == "dbscan" else np.ones(len(labels), dtype=bool)
            valid_labels = labels[non_noise]
            cluster_count = len(set(valid_labels))
            score = None
            if cluster_count >= 2 and cluster_count < len(valid_labels):
                transformed = model.named_steps["preprocessor"].transform(X)
                score = float(silhouette_score(transformed[non_noise], valid_labels))
            metrics.append({
                "algorithm": display_name,
                "clusters": int(cluster_count),
                "noise_points": int(np.count_nonzero(labels == -1)) if algorithm_id == "dbscan" else 0,
                "silhouette_score": score,
            })
    else:
        target_values = dataframe[target_column].copy()
        valid_target = target_values.notna()
        if task_type == "regression":
            target_values = pd.to_numeric(target_values, errors="coerce")
            valid_target &= np.isfinite(target_values)
        dropped_target_rows = int((~valid_target).sum())
        X_valid = X.loc[valid_target]
        y = target_values.loc[valid_target]
        if task_type == "classification" and not pd.api.types.is_numeric_dtype(y.dtype):
            y = y.astype(str)
        if len(y) < 10:
            raise ValueError("At least 10 rows with a valid target are required for a train/test evaluation.")
        if task_type == "classification" and y.nunique() < 2:
            raise ValueError("Classification requires at least two target classes after removing missing targets.")

        stratify = None
        if task_type == "classification":
            class_counts = y.value_counts()
            test_count = math.ceil(0.2 * len(y))
            train_count = len(y) - test_count
            if (
                len(class_counts) >= 2
                and int(class_counts.min()) >= 2
                and test_count >= len(class_counts)
                and train_count >= len(class_counts)
            ):
                stratify = y
        X_train, X_test, y_train, y_test = train_test_split(
            X_valid,
            y,
            test_size=0.2,
            random_state=42,
            stratify=stratify,
        )
        training_rows = len(X_train)
        test_rows = len(X_test)
        for algorithm_id, display_name in algorithms:
            model = _build_pipeline(
                algorithm_id, numeric_columns, categorical_columns, task_type
            )
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
            if task_type == "classification":
                model_metrics = {
                    "accuracy": float(accuracy_score(y_test, predictions)),
                    "precision_weighted": float(
                        precision_score(y_test, predictions, average="weighted", zero_division=0)
                    ),
                    "recall_weighted": float(
                        recall_score(y_test, predictions, average="weighted", zero_division=0)
                    ),
                    "f1_weighted": float(
                        f1_score(y_test, predictions, average="weighted", zero_division=0)
                    ),
                    "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
                }
            else:
                mse = float(mean_squared_error(y_test, predictions))
                model_metrics = {
                    "mae": float(mean_absolute_error(y_test, predictions)),
                    "mse": mse,
                    "rmse": float(math.sqrt(mse)),
                    "r2": float(r2_score(y_test, predictions)),
                }
            metrics.append({"algorithm": display_name, **model_metrics})

    source = _source_code(
        task_type,
        target_column,
        feature_columns,
        numeric_columns,
        categorical_columns,
        algorithms,
    )
    filename_stem = _safe_display_name(dataset_filename)
    project_zip = _build_project_zip(source, filename_stem)
    return {
        "status": "success",
        "task_type": task_type,
        "target_column": target_column,
        "feature_columns": feature_columns,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "identifier_columns_excluded": [
            column for column in excluded_columns if is_identifier_column(column)
        ],
        "all_missing_columns_excluded": [
            column for column in excluded_columns if column not in
            [value for value in excluded_columns if is_identifier_column(value)]
        ],
        "input_shape": dataframe.shape,
        "missing_values": int(dataframe.isna().sum().sum()),
        "dropped_target_rows": dropped_target_rows,
        "training_rows": training_rows,
        "test_rows": test_rows,
        "metrics": metrics,
        "warnings": warnings,
        "source_code": source,
        "python_filename": f"{filename_stem}_ml_model.py",
        "zip_filename": f"{filename_stem}_ml_project.zip",
        "project_zip": project_zip,
    }
