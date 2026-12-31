# DataSleuth

**Automated Dataset Investigation & ML Experimentation Platform**

DataSleuth is a Streamlit-based prototype that profiles structured datasets, flags potential anomalies, explores feature relationships, runs baseline ML experiments and generates an investigation report.

## Features
- CSV, Excel and Parquet upload
- Dataset profiling and quality indicator
- Missing-value and duplicate analysis
- Isolation Forest and IQR outlier screening
- Spearman correlation and mutual information
- Basic target leakage/identifier heuristics
- Baseline classification and regression experiments
- PDF investigation report

## Setup (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Notes
- The quality score is a transparent prototype heuristic, not a recognized certification.
- Anomaly flags are not proof of data errors.
- Leakage checks are heuristic warnings, not definitive detection.
- ML scores are baseline estimates and require validation and domain review.
- Do not upload sensitive or confidential datasets to a public deployment.
