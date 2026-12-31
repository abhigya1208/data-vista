"""Heuristic checks for possible target leakage and identifier columns."""
import re
import pandas as pd

_ID_NAME = re.compile(r"(^id$|(^|_)id($|_)|identifier)", re.IGNORECASE)


def detect_identifier_columns(df: pd.DataFrame):
    """Flag ID-named or near-unique columns; this is a review heuristic."""
    flagged = []
    for col in df.columns:
        series = df[col]
        non_null = series.dropna()
        n_unique = int(non_null.nunique())
        uniqueness = n_unique / len(non_null) if len(non_null) else 0.0
        if (
            _ID_NAME.search(str(col))
            or (
                not pd.api.types.is_bool_dtype(series)
                and n_unique >= 20
                and uniqueness >= 0.98
                and (
                    not pd.api.types.is_numeric_dtype(series)
                    or pd.api.types.is_integer_dtype(series)
                )
            )
        ):
            flagged.append(col)
    return flagged


def basic_leakage_checks(df: pd.DataFrame, target: str):
    findings = []
    if target not in df.columns:
        return findings

    y = df[target]
    for col in df.columns:
        if col == target:
            continue
        name = str(col).lower()

        if any(token in name for token in [
            "target", "label", "outcome", "result", "fraud_flag", "churned"
        ]):
            findings.append({
                "feature": col,
                "risk": "Review",
                "reason": (
                    "Column name resembles an outcome/label field. Verify it is "
                    "available at prediction time."
                ),
            })

        if col in detect_identifier_columns(df[[col]]):
            findings.append({
                "feature": col,
                "risk": "Review",
                "reason": (
                    "Identifier-like or near-unique feature. It is excluded from "
                    "baseline model training by default; verify its meaning."
                ),
            })

        if df[col].equals(y):
            findings.append({
                "feature": col,
                "risk": "High",
                "reason": "Feature is identical to the selected target.",
            })

    # Remove duplicate findings for the same feature/reason pair.
    unique = []
    seen = set()
    for item in findings:
        key = (item["feature"], item["reason"])
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique
