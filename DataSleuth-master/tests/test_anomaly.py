import pandas as pd

from modules.anomaly import detect_anomalies, iqr_outlier_summary


def test_anomaly_detector_returns_result():
    df = pd.DataFrame({"x": list(range(30)), "y": list(range(30))})
    result, error = detect_anomalies(df)
    assert error is None
    assert "anomaly_flag" in result.columns


def test_iqr_summary_excludes_binary_target_and_keeps_continuous_columns():
    df = pd.DataFrame({
        "age": [20, 21, 22, 23, 24, 25, 26, 90],
        "churn": [0, 0, 0, 0, 0, 1, 1, 1],
        "constant": [5] * 8,
    })

    result = iqr_outlier_summary(df)

    assert result["column"].tolist() == ["age"]
    assert int(result.loc[0, "outlier_count"]) == 1


def test_iqr_summary_handles_no_eligible_columns():
    df = pd.DataFrame({"binary": [0, 1, 0, 1], "constant": [3, 3, 3, 3]})

    result = iqr_outlier_summary(df)

    assert result.empty
    assert result.columns.tolist() == [
        "column", "outlier_count", "lower_bound", "upper_bound"
    ]
