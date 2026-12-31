import numpy as np
import pandas as pd

def profile_dataset(df: pd.DataFrame) -> dict:
    if df is None or df.empty:
        raise ValueError("The uploaded dataset is empty.")
    missing = df.isna().sum()
    duplicate_rows = int(df.duplicated().sum())
    numeric = df.select_dtypes(include=np.number)
    categorical = df.select_dtypes(exclude=np.number)
    total_cells = int(df.shape[0] * df.shape[1])
    missing_cells = int(df.isna().sum().sum())
    missing_pct = (missing_cells / total_cells * 100) if total_cells else 0.0
    duplicate_pct = (duplicate_rows / len(df) * 100) if len(df) else 0.0

    # Transparent heuristic score; it is a summary indicator, not a universal quality standard.
    score = max(0.0, 100.0 - min(missing_pct * 1.5, 45) - min(duplicate_pct, 25))
    column_types = {}
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            column_types[str(col)] = "Numerical"
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            column_types[str(col)] = "Datetime"
        else:
            column_types[str(col)] = "Categorical / Text"

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_cells": missing_cells,
        "missing_pct": round(float(missing_pct), 2),
        "duplicate_rows": duplicate_rows,
        "duplicate_pct": round(float(duplicate_pct), 2),
        "numeric_columns": int(numeric.shape[1]),
        "categorical_columns": int(categorical.shape[1]),
        "quality_score": round(float(score), 1),
        "missing_by_column": missing[missing > 0].sort_values(ascending=False),
        "column_types": column_types,
        "describe": df.describe(include="all").transpose(),
    }

def column_profile(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        s = df[col]
        rows.append({
            "column": str(col),
            "dtype": str(s.dtype),
            "missing": int(s.isna().sum()),
            "missing_%": round(float(s.isna().mean() * 100), 2),
            "unique": int(s.nunique(dropna=True)),
            "unique_%": round(float(s.nunique(dropna=True) / max(len(s), 1) * 100), 2),
        })
    return pd.DataFrame(rows)
