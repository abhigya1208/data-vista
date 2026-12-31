"""Relationship analysis utilities for DataSleuth.

Mutual information is an association/dependency measure, not a causal measure.
Identifier-like columns are excluded by default to reduce misleading rankings.
"""
import re

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.multiclass import type_of_target


_ID_NAME = re.compile(r"(^id$|(^|_)id($|_)|identifier)", re.IGNORECASE)


def detect_identifier_columns(df):
    """Return columns that look like row/entity identifiers.

    A column is flagged when its name clearly denotes an ID, or when it is
    non-boolean and has at least 20 distinct non-null values with >=98%
    distinctness. This is a heuristic; inspect flagged columns before use.
    """
    identifiers = []
    n_rows = len(df)
    for col in df.columns:
        series = df[col]
        name_match = bool(_ID_NAME.search(str(col)))
        non_null = series.dropna()
        n_unique = int(non_null.nunique(dropna=True))
        uniqueness = (n_unique / len(non_null)) if len(non_null) else 0.0
        high_cardinality = (
            not pd.api.types.is_bool_dtype(series)
            and n_unique >= 20
            and uniqueness >= 0.98
        )
        if name_match or high_cardinality:
            identifiers.append(col)
    return identifiers


def correlation_matrix(df):
    """Spearman correlation for numeric columns, excluding identifier-like fields."""
    identifiers = set(detect_identifier_columns(df))
    numeric = df.select_dtypes(include=np.number).drop(
        columns=[c for c in df.select_dtypes(include=np.number).columns if c in identifiers],
        errors="ignore",
    )
    if numeric.shape[1] < 2:
        return None
    return numeric.corr(method="spearman")


def mutual_information_scores(df, target, include_identifiers=False):
    """Rank features by mutual information with target.

    Categorical predictors and low-cardinality integer predictors are treated
    as discrete. Binary/multiclass targets use mutual_info_classif; continuous
    targets use mutual_info_regression. Identifier-like columns are excluded
    unless include_identifiers=True.
    """
    if target not in df.columns:
        raise ValueError("Target column not found.")

    data = df.dropna(subset=[target]).copy()
    y = data[target]
    excluded = [] if include_identifiers else detect_identifier_columns(
        data.drop(columns=[target])
    )
    X = data.drop(columns=[target] + excluded).copy()

    if X.empty:
        return pd.DataFrame(columns=["feature", "mutual_information"])

    discrete_mask = []
    for col in X.columns:
        series = X[col]
        if (
            pd.api.types.is_object_dtype(series)
            or isinstance(series.dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(series)
        ):
            values = series.astype("string").fillna("__MISSING__")
            X[col] = pd.factorize(values, sort=True)[0].astype(float)
            discrete_mask.append(True)
        elif pd.api.types.is_numeric_dtype(series):
            median = series.median()
            X[col] = series.fillna(median if pd.notna(median) else 0)
            n_unique = int(series.nunique(dropna=True))
            is_integer_like = pd.api.types.is_integer_dtype(series)
            discrete_mask.append(
                pd.api.types.is_bool_dtype(series)
                or (is_integer_like and n_unique <= max(20, int(np.sqrt(len(X)))))
            )
        else:
            values = series.astype("string").fillna("__MISSING__")
            X[col] = pd.factorize(values, sort=True)[0].astype(float)
            discrete_mask.append(True)

    target_kind = type_of_target(y)
    if target_kind in {"binary", "multiclass"}:
        y_encoded = LabelEncoder().fit_transform(y.astype(str))
        scores = mutual_info_classif(
            X, y_encoded, discrete_features=np.asarray(discrete_mask),
            random_state=42,
        )
    elif target_kind in {"continuous", "continuous-multioutput"}:
        y_numeric = pd.to_numeric(y, errors="coerce")
        valid = y_numeric.notna()
        X = X.loc[valid]
        y_numeric = y_numeric.loc[valid]
        if X.empty:
            return pd.DataFrame(columns=["feature", "mutual_information"])
        scores = mutual_info_regression(
            X, y_numeric, discrete_features=np.asarray(discrete_mask),
            random_state=42,
        )
    else:
        raise ValueError(
            f"Unsupported target type '{target_kind}'. "
            "Choose a binary, multiclass, or continuous target."
        )

    result = pd.DataFrame({
        "feature": X.columns,
        "mutual_information": scores,
    }).sort_values("mutual_information", ascending=False, ignore_index=True)
    # Metadata is available to callers without changing the displayed columns.
    result.attrs["excluded_identifiers"] = excluded
    result.attrs["target_kind"] = target_kind
    return result
