# DataSleuth – Project Report Draft

## Title
DataSleuth: Automated Dataset Investigation and Machine Learning Experimentation Platform

## Abstract
DataSleuth is a web-based prototype designed to assist users in investigating structured datasets before machine learning development. The system provides automated dataset profiling, missing-value and duplicate analysis, anomaly screening, feature relationship exploration, basic leakage heuristics, baseline model experimentation, and report generation. It combines statistical methods and established machine learning algorithms through an accessible Streamlit interface. The platform is intended as a decision-support tool; its automated findings require validation using domain knowledge.

## Problem Statement
Raw datasets often contain missing values, duplicates, unusual observations, inconsistent variables and risks that can undermine downstream machine learning. Manual investigation can be time-consuming and inconsistent. DataSleuth aims to consolidate common diagnostic and baseline experimentation workflows into one accessible application.

## Objectives
1. Build an interactive web application for tabular dataset upload.
2. Automate descriptive profiling and data quality checks.
3. Identify potentially unusual records using anomaly detection.
4. Explore relationships among numerical and target-related features.
5. Run baseline classification and regression models.
6. Generate an evidence-oriented investigation report.

## Methodology
The application accepts CSV, Excel and Parquet files. Pandas performs data loading and profiling. Isolation Forest and IQR-based rules screen for anomalies and outliers. Spearman correlation and mutual information support relationship exploration. Scikit-learn pipelines perform imputation, encoding, scaling, model training and evaluation. ReportLab generates a PDF summary.

## Technology Stack
Python, Streamlit, Pandas, NumPy, Scikit-learn, Plotly and ReportLab.

## Limitations
Automated leakage and anomaly checks are heuristic. The quality indicator is a prototype score, not an industry standard. Model results depend on dataset quality, target selection, sample size and validation strategy. The current prototype is designed for structured tabular datasets.

## Future Scope
Adaptive investigation planning, stronger leakage diagnostics, fairness evaluation, dataset versioning, experiment tracking, multi-user workspaces and a React/FastAPI architecture.

## Evaluation Plan
Evaluate the system on datasets with known injected missingness, duplicates and anomalies. Report detection precision and recall where ground-truth labels are available. For ML experiments, report task-appropriate metrics and document train/test split methodology.
