"""Baseline ML experiments with leakage-aware preprocessing and diagnostics."""
import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
    mean_absolute_error, mean_squared_error, r2_score,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    ExtraTreesClassifier, ExtraTreesRegressor,
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.multiclass import type_of_target


_ID_NAME = re.compile(r"(^id$|(^|_)id($|_)|identifier)", re.IGNORECASE)


def detect_identifier_columns(df):
    """Heuristically identify identifier-like features; inspect before overriding."""
    flagged = []
    for col in df.columns:
        s = df[col]
        non_null = s.dropna()
        unique_count = int(non_null.nunique())
        uniqueness = unique_count / len(non_null) if len(non_null) else 0.0
        name_match = bool(_ID_NAME.search(str(col)))
        high_cardinality = (
            not pd.api.types.is_bool_dtype(s)
            and unique_count >= 20
            and uniqueness >= 0.98
            and (
                not pd.api.types.is_numeric_dtype(s)
                or pd.api.types.is_integer_dtype(s)
            )
        )
        if name_match or high_cardinality:
            flagged.append(col)
    return flagged


def _make_one_hot_encoder():
    # sparse_output is used by newer sklearn; sparse supports older versions.
    try:
        return OneHotEncoder(handle_unknown="ignore", min_frequency=2, sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", min_frequency=2, sparse=True)


def run_baselines(
    df: pd.DataFrame,
    target: str,
    test_size=0.2,
    include_identifiers=False,
):
    """Train baseline models and return (metrics_df, fitted_pipelines, task).

    Identifier-like columns are excluded by default. Classification results
    include balanced accuracy and macro/positive-class metrics. Confusion
    matrices and per-class reports are attached to metrics_df.attrs so the
    existing three-value return contract remains compatible.
    """
    if target not in df.columns:
        raise ValueError("Please select a valid target column.")
    if not 0.1 <= float(test_size) <= 0.5:
        raise ValueError("Test set proportion must be between 0.10 and 0.50.")

    data = df.dropna(subset=[target]).copy()
    if len(data) < 30:
        raise ValueError("At least 30 usable rows are recommended for baseline experiments.")

    y = data[target]
    X = data.drop(columns=[target])
    if X.shape[1] == 0:
        raise ValueError("At least one feature column is required.")

    excluded_ids = [] if include_identifiers else detect_identifier_columns(X)
    X = X.drop(columns=excluded_ids, errors="ignore")
    X = X.dropna(axis=1, how="all")
    X = X.loc[:, X.nunique(dropna=True) > 1]
    if X.shape[1] == 0:
        raise ValueError("No informative feature columns remain after identifier and constant-column checks.")

    # Convert datetime values to numeric epoch seconds; missing values remain NaN
    # and are imputed inside the training-only preprocessing pipeline.
    for col in X.select_dtypes(include=["datetime", "datetimetz"]).columns:
        dt = pd.to_datetime(X[col], errors="coerce")
        X[col] = (dt.astype("int64") / 1e9).where(dt.notna(), np.nan)

    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    transformers = []
    if numeric_cols:
        numeric_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("num", numeric_pipe, numeric_cols))
    if categorical_cols:
        categorical_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", _make_one_hot_encoder()),
        ])
        transformers.append(("cat", categorical_pipe, categorical_cols))
    preprocessor = ColumnTransformer(transformers, remainder="drop")

    target_type = type_of_target(y)
    classification = target_type in ("binary", "multiclass")
    if classification:
        if y.nunique() > 30 or y.nunique() / len(y) > 0.5:
            raise ValueError(
                "Target has too many unique values for a safe automatic classification choice. "
                "Confirm the target or use a different column."
            )
        class_counts = y.value_counts()
        n_classes = int(y.nunique())
        n_test = int(np.ceil(len(y) * float(test_size)))
        n_train = len(y) - n_test
        can_stratify = (
            class_counts.min() >= 2
            and n_test >= n_classes
            and n_train >= n_classes
        )
        stratify = y if can_stratify else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=stratify
        )
        models = {
            "Logistic Regression": LogisticRegression(
                max_iter=1000, class_weight="balanced"
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=150, random_state=42, class_weight="balanced"
            ),
            "Extra Trees": ExtraTreesClassifier(
                n_estimators=150, random_state=42, class_weight="balanced"
            ),
            "Decision Tree": DecisionTreeClassifier(
                max_depth=8, random_state=42, class_weight="balanced"
            ),
        }
    elif target_type == "continuous":
        y = pd.to_numeric(y, errors="coerce")
        valid = y.notna()
        X, y = X.loc[valid], y.loc[valid]
        if len(y) < 30:
            raise ValueError("At least 30 usable numeric target values are required.")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        models = {
            "Ridge Regression": Ridge(),
            "Random Forest": RandomForestRegressor(n_estimators=150, random_state=42),
            "Extra Trees": ExtraTreesRegressor(n_estimators=150, random_state=42),
        }
        can_stratify = False
    else:
        raise ValueError(
            f"Unsupported target type '{target_type}'. "
            "Choose a binary, multiclass, or continuous target."
        )

    results, fitted = [], {}
    confusion_matrices, reports = {}, {}
    for name, estimator in models.items():
        pipe = Pipeline([("preprocess", preprocessor), ("model", estimator)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        if classification:
            labels = list(pd.unique(y))
            cm = confusion_matrix(y_test, pred, labels=labels)
            confusion_matrices[name] = pd.DataFrame(
                cm,
                index=[f"actual_{v}" for v in labels],
                columns=[f"predicted_{v}" for v in labels],
            )
            reports[name] = pd.DataFrame(
                classification_report(
                    y_test, pred, labels=labels, output_dict=True, zero_division=0
                )
            ).T

            metrics = {
                "Model": name,
                "Accuracy": accuracy_score(y_test, pred),
                "Balanced Accuracy": balanced_accuracy_score(y_test, pred),
                "Precision (weighted)": precision_score(
                    y_test, pred, average="weighted", zero_division=0
                ),
                "Recall (weighted)": recall_score(
                    y_test, pred, average="weighted", zero_division=0
                ),
                "F1 (weighted)": f1_score(
                    y_test, pred, average="weighted", zero_division=0
                ),
                "F1 (macro)": f1_score(
                    y_test, pred, average="macro", zero_division=0
                ),
            }
            if len(labels) == 2:
                positive_label = 1 if 1 in labels else sorted(labels, key=str)[-1]
                metrics["Positive-class precision"] = precision_score(
                    y_test, pred, pos_label=positive_label, zero_division=0
                )
                metrics["Positive-class recall"] = recall_score(
                    y_test, pred, pos_label=positive_label, zero_division=0
                )
                metrics["Positive-class F1"] = f1_score(
                    y_test, pred, pos_label=positive_label, zero_division=0
                )
        else:
            metrics = {
                "Model": name,
                "MAE": mean_absolute_error(y_test, pred),
                "RMSE": mean_squared_error(y_test, pred) ** 0.5,
                "R2": r2_score(y_test, pred),
            }
        results.append(metrics)
        fitted[name] = pipe

    result_df = pd.DataFrame(results)
    sort_col = "F1 (macro)" if classification else "R2"
    result_df = result_df.sort_values(sort_col, ascending=not classification).reset_index(drop=True)

    result_df.attrs["excluded_identifiers"] = excluded_ids
    result_df.attrs["target_type"] = target_type
    result_df.attrs["stratified_split"] = bool(classification and can_stratify)
    result_df.attrs["test_size"] = float(test_size)
    result_df.attrs["train_rows"] = int(len(X_train))
    result_df.attrs["test_rows"] = int(len(X_test))
    result_df.attrs["class_distribution"] = y.value_counts(normalize=True).to_dict() if classification else {}
    result_df.attrs["confusion_matrices"] = confusion_matrices
    result_df.attrs["classification_reports"] = reports
    result_df.attrs["evaluation_labels"] = list(pd.unique(y)) if classification else []
    return result_df, fitted, ("classification" if classification else "regression")
