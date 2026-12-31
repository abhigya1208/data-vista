def generate_recommendations(profile, anomaly_count=0, leakage_findings=None):
    recommendations = []
    if profile["missing_pct"] > 0:
        recommendations.append({
            "severity": "Medium" if profile["missing_pct"] < 20 else "High",
            "finding": f"{profile['missing_pct']}% of dataset cells are missing.",
            "action": "Inspect missingness by column and row. Choose imputation or removal based on domain context; do not impute blindly."
        })
    if profile["duplicate_rows"] > 0:
        recommendations.append({
            "severity": "Medium",
            "finding": f"{profile['duplicate_rows']} duplicate rows detected.",
            "action": "Verify whether duplicates are genuine repeated events before removing them."
        })
    if anomaly_count:
        recommendations.append({
            "severity": "Review",
            "finding": f"{anomaly_count} records were flagged as potential anomalies.",
            "action": "Review flagged records with domain knowledge. Anomalies are not automatically errors."
        })
    for item in (leakage_findings or []):
        recommendations.append({
            "severity": item["risk"],
            "finding": f"Potential issue in '{item['feature']}': {item['reason']}",
            "action": "Confirm whether this feature would genuinely be available at prediction time."
        })
    if not recommendations:
        recommendations.append({
            "severity": "Low",
            "finding": "No issues were identified by the current checks.",
            "action": "Continue with domain-specific validation and monitor data quality over time."
        })
    return recommendations
