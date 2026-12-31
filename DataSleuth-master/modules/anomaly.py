import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

def detect_anomalies(df: pd.DataFrame, contamination: float = 0.05):
    numeric = df.select_dtypes(include=np.number)
    if numeric.shape[1] == 0 or len(numeric) < 10:
        return None, "Anomaly detection needs at least one numerical column and 10 rows."
    # Drop all-null numeric columns before imputation.
    numeric = numeric.dropna(axis=1, how="all")
    if numeric.shape[1] == 0:
        return None, "No usable numerical columns were found."
    X = SimpleImputer(strategy="median").fit_transform(numeric)
    X = StandardScaler().fit_transform(X)
    model = IsolationForest(
        contamination=float(contamination),
        random_state=42,
        n_estimators=150
    )
    labels = model.fit_predict(X)
    scores = -model.decision_function(X)
    result = df.copy()
    result["anomaly_flag"] = np.where(labels == -1, "Anomaly", "Normal")
    result["anomaly_score"] = scores
    return result.sort_values("anomaly_score", ascending=False), None

def iqr_outlier_summary(df: pd.DataFrame):
    """Summarize IQR outliers for continuous numeric columns only.

    Binary numeric columns (including 0/1 targets such as churn) are excluded:
    the IQR rule is not informative for two-valued variables and can label a
    large share of an otherwise valid class as "outliers".
    """
    rows = []
    numeric = df.select_dtypes(include=np.number)

    for col in numeric.columns:
        s = numeric[col].dropna()

        # Require at least three distinct values so binary indicators/targets
        # are not treated as continuous measurements.
        if len(s) < 4 or s.nunique() <= 2:
            continue

        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        count = int(((s < lower) | (s > upper)).sum())

        rows.append({
            "column": col,
            "outlier_count": count,
            "lower_bound": float(lower),
            "upper_bound": float(upper),
        })

    return pd.DataFrame(
        rows,
        columns=["column", "outlier_count", "lower_bound", "upper_bound"],
    )
