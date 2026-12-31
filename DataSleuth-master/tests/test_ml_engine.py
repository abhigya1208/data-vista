import numpy as np
import pandas as pd

from modules.ml_engine import run_baselines, detect_identifier_columns
from modules.leakage import basic_leakage_checks


def make_churn_data(n=240):
    rng = np.random.default_rng(42)
    tenure = rng.integers(1, 72, n)
    monthly = rng.normal(70, 15, n).clip(20, 130)
    tickets = rng.poisson(2, n)
    contract = rng.choice(["Monthly", "Annual", "Two-year"], n, p=[.55, .30, .15])
    # Create a moderately imbalanced target with learnable signal.
    logits = -1.0 + (contract == "Monthly") * 1.0 + (tenure < 12) * .8 + (tickets >= 4) * .5
    probs = 1 / (1 + np.exp(-logits))
    churn = (rng.random(n) < probs).astype(int)
    return pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(n)],
        "tenure_months": tenure,
        "monthly_charge": monthly,
        "support_tickets": tickets,
        "contract_type": contract,
        "churn": churn,
    })


def test_customer_id_excluded_from_training_and_reported():
    result, fitted, task = run_baselines(make_churn_data(), "churn")
    assert task == "classification"
    assert result.attrs["excluded_identifiers"] == ["customer_id"]
    assert "customer_id" not in fitted["Random Forest"].feature_names_in_ if hasattr(fitted["Random Forest"], "feature_names_in_") else True


def test_classification_includes_imbalance_aware_metrics_and_confusion_matrices():
    result, _, task = run_baselines(make_churn_data(), "churn")
    assert task == "classification"
    assert "Balanced Accuracy" in result.columns
    assert "F1 (macro)" in result.columns
    assert "Positive-class recall" in result.columns
    assert set(result.attrs["confusion_matrices"]) == set(result["Model"])
    cm = result.attrs["confusion_matrices"][result.iloc[0]["Model"]]
    assert cm.to_numpy().sum() == result.attrs["test_rows"]


def test_split_is_stratified_when_feasible():
    result, _, _ = run_baselines(make_churn_data(), "churn")
    assert result.attrs["stratified_split"] is True


def test_leakage_warning_mentions_id_and_training_exclusion():
    df = make_churn_data()
    findings = basic_leakage_checks(df, "churn")
    id_finding = [x for x in findings if x["feature"] == "customer_id"]
    assert id_finding
    assert "excluded" in id_finding[0]["reason"]


def test_target_identical_feature_is_high_risk():
    df = make_churn_data()
    df["churn_copy"] = df["churn"]
    findings = basic_leakage_checks(df, "churn")
    assert any(x["feature"] == "churn_copy" and x["risk"] == "High" for x in findings)
