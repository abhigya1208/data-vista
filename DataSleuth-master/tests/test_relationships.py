import numpy as np
import pandas as pd
import pytest

from modules.relationships import (
    correlation_matrix,
    detect_identifier_columns,
    mutual_information_scores,
)


def sample_data():
    rng = np.random.default_rng(7)
    n = 120
    contract = rng.choice(["Monthly", "Annual", "Two-year"], n)
    churn = np.where(contract == "Monthly", 1, 0)
    return pd.DataFrame({
        "customer_id": [f"C{i:04d}" for i in range(n)],
        "age": rng.integers(18, 70, n),
        "tenure_months": rng.integers(1, 72, n),
        "contract_type": contract,
        "support_tickets": rng.integers(0, 8, n),
        "churn": churn,
    })


def test_identifier_detected_by_name():
    df = sample_data()
    assert "customer_id" in detect_identifier_columns(df)


def test_identifier_excluded_from_mutual_information_by_default():
    df = sample_data()
    result = mutual_information_scores(df, "churn")
    assert "customer_id" not in result["feature"].tolist()
    assert result.attrs["excluded_identifiers"] == ["customer_id"]


def test_identifier_can_be_included_explicitly():
    df = sample_data()
    result = mutual_information_scores(df, "churn", include_identifiers=True)
    assert "customer_id" in result["feature"].tolist()


def test_categorical_feature_is_supported_and_target_is_classification():
    result = mutual_information_scores(sample_data(), "churn")
    assert "contract_type" in result["feature"].tolist()
    assert result.attrs["target_kind"] == "binary"


def test_correlation_excludes_identifier():
    df = sample_data()
    df["numeric_id"] = np.arange(len(df))
    corr = correlation_matrix(df)
    assert "numeric_id" not in corr.columns
    assert "churn" in corr.columns


def test_missing_target_and_predictor_values_are_handled():
    df = sample_data()
    df.loc[0, "churn"] = np.nan
    df.loc[1, "age"] = np.nan
    result = mutual_information_scores(df, "churn")
    assert not result.empty
    assert np.isfinite(result["mutual_information"]).all()


def test_missing_target_column_raises():
    with pytest.raises(ValueError, match="Target column not found"):
        mutual_information_scores(sample_data(), "not_a_column")
