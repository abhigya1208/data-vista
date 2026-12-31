# DataSleuth Architecture

```text
User
 |
 v
Streamlit Interface
 |
 v
File Validation & Data Loader
 |
 v
Pandas DataFrame
 |
 +--> Dataset Profiler
 |
 +--> Anomaly Investigator (Isolation Forest, IQR)
 |
 +--> Relationship Explorer (Spearman, Mutual Information)
 |
 +--> Leakage Heuristics
 |
 +--> ML Experiment Engine (scikit-learn Pipelines)
 |
 v
Recommendation Generator
 |
 v
Report Generator (PDF)
 |
 v
Downloads and Interactive Visualizations
```

The first release is a modular monolithic application. This reduces deployment and integration overhead for a 48-hour prototype. The modules can later be extracted behind API endpoints if the product is migrated to FastAPI and React.
