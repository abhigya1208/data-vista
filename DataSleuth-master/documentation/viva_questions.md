# DataSleuth – Viva Preparation (Starter)

1. **What is DataSleuth?**
   A web-based dataset investigation platform that profiles data, screens anomalies, explores relationships and runs baseline ML experiments.

2. **Why did you choose this problem?**
   Data quality and exploratory investigation are important before model development. Poor data can produce unreliable models.

3. **Why Streamlit?**
   It enables rapid development of interactive Python data applications without maintaining a separate frontend and backend.

4. **What is Isolation Forest?**
   An unsupervised anomaly detection algorithm that isolates observations using random feature and split selection. Anomalies tend to be isolated with shorter paths.

5. **What is IQR?**
   The interquartile range is Q3 minus Q1. A common screening rule flags values below Q1 - 1.5×IQR or above Q3 + 1.5×IQR.

6. **What is data leakage?**
   Leakage occurs when information unavailable at prediction time improperly enters model training or evaluation, producing overly optimistic results.

7. **What is mutual information?**
   A measure of statistical dependence that can detect nonlinear relationships, unlike correlation which measures specific forms of association.

8. **Why use a Pipeline in scikit-learn?**
   It ensures preprocessing is fitted on training data and applied consistently to test data, helping prevent preprocessing leakage.

9. **Why use train-test split?**
   To estimate generalization on data not used for model fitting.

10. **Is an anomaly always an error?**
    No. It may be a valid rare observation and must be reviewed in context.

11. **What is the quality score?**
    In this prototype it is a transparent heuristic based on missingness and duplicate percentages. It is not a universal standard.

12. **What are the limitations?**
    Heuristic diagnostics can produce false positives/negatives; model scores depend on target selection, sample size and validation quality.

13. **How can the project be improved?**
    Add adaptive investigation planning, fairness metrics, robust leakage detection, experiment tracking, and larger-scale processing.
