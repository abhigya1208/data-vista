import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff

from config.settings import APP_NAME, APP_TAGLINE, MAX_UPLOAD_MB
from modules.data_loader import load_dataset
from modules.profiler import profile_dataset, column_profile
from modules.anomaly import detect_anomalies, iqr_outlier_summary
from modules.relationships import correlation_matrix, mutual_information_scores
from modules.leakage import basic_leakage_checks
from modules.ml_engine import run_baselines
from modules.recommendations import generate_recommendations
from modules.report_generator import create_pdf_report

st.set_page_config(page_title=APP_NAME, page_icon="🔎", layout="wide")
st.markdown("""
<style>
.main {background-color: #0b1220;}
.block-container {padding-top: 1.8rem; max-width: 1500px;}
[data-testid="stMetric"] {background: rgba(255,255,255,0.04); padding: 14px; border-radius: 12px;}
.ds-title {font-size: 2.35rem; font-weight: 800; letter-spacing: -1px;}
.ds-sub {color: #9ca3af; margin-top: -12px;}
</style>
""", unsafe_allow_html=True)

st.sidebar.title("🔎 DataVista")
st.sidebar.caption("Dataset Investigation & ML Experimentation")
page = st.sidebar.radio("Navigate", [
    "Overview", "Dataset Intelligence", "Anomaly Investigator",
    "Relationship Explorer", "Advanced Visual Analytics",
    "ML Experiment Lab", "Investigation Report"
])
st.sidebar.divider()
st.sidebar.caption("Prototype v0.7 · Local-first")

st.markdown(f'<div class="ds-title">🔎 {APP_NAME}</div>', unsafe_allow_html=True)
st.markdown(f'<div class="ds-sub">{APP_TAGLINE}</div>', unsafe_allow_html=True)

uploaded = st.sidebar.file_uploader(
    "Upload dataset",
    type=["csv", "xlsx", "xls", "parquet"],
    help=f"Maximum recommended upload size: {MAX_UPLOAD_MB} MB."
)

if uploaded is not None:
    if uploaded.size > MAX_UPLOAD_MB * 1024 * 1024:
        st.error(f"File exceeds the {MAX_UPLOAD_MB} MB prototype limit.")
        st.stop()
    try:
        df = load_dataset(uploaded)
        if df is None or df.empty:
            st.error("The uploaded dataset is empty.")
            st.stop()
        if df.shape[1] > 200:
            st.warning("This prototype is optimized for datasets with up to 200 columns.")
        st.session_state["dataset"] = df
        st.session_state["dataset_name"] = uploaded.name
    except Exception as exc:
        st.error(f"Could not load dataset: {exc}")
        st.stop()

if "dataset" not in st.session_state:
    st.info("Upload a CSV, Excel or Parquet dataset from the sidebar to begin.")
    st.subheader("What DataVista investigates")
    c1, c2, c3 = st.columns(3)
    c1.markdown("### 🧾 Dataset quality\nMissing values, duplicates, schema and distributions.")
    c2.markdown("### 🕵️ Anomalies\nPotentially unusual observations and outliers.")
    c3.markdown("### 🧠 ML experiments\nBaseline models and feature relationships.")
    st.stop()

df = st.session_state["dataset"]
dataset_name = st.session_state.get("dataset_name", "Uploaded dataset")
profile = profile_dataset(df)

if page == "Overview":
    st.caption(f"Current dataset: **{dataset_name}**")
    st.subheader("Investigation overview")
    a, b, c, d = st.columns(4)
    a.metric("Rows", f"{profile['rows']:,}")
    b.metric("Columns", profile["columns"])
    c.metric("Missing cells", f"{profile['missing_cells']:,}", f"{profile['missing_pct']}% of all cells", delta_color="inverse")
    d.metric("Quality indicator", f"{profile['quality_score']}/100")
    st.caption("Quality indicator is a transparent prototype heuristic based on missingness and duplicate rows, not an industry-standard certification.")
    left, right = st.columns(2)
    with left:
        st.markdown("#### Missing values by column")
        missing = profile["missing_by_column"]
        if len(missing):
            st.plotly_chart(px.bar(x=missing.index, y=missing.values, labels={"x":"Column", "y":"Missing values"}), use_container_width=True)
        else:
            st.success("No missing values detected.")
    with right:
        st.markdown("#### Column types")
        types = pd.Series(profile["column_types"]).value_counts().reset_index()
        types.columns = ["Type", "Count"]
        st.plotly_chart(px.pie(types, names="Type", values="Count", hole=0.55), use_container_width=True)
    st.markdown("#### Dataset preview")
    st.dataframe(df.head(15), use_container_width=True)
    st.download_button("Download original dataset", df.to_csv(index=False).encode("utf-8"), "dataset_copy.csv", "text/csv")

elif page == "Dataset Intelligence":
    st.subheader("Dataset Intelligence")
    st.write("A structured profile of the uploaded dataset.")
    st.dataframe(column_profile(df), use_container_width=True)
    st.markdown("#### Descriptive statistics")
    st.dataframe(profile["describe"], use_container_width=True)
    st.markdown("#### Duplicate records")
    st.metric("Duplicate rows", profile["duplicate_rows"])
    if profile["duplicate_rows"]:
        st.dataframe(df[df.duplicated(keep=False)].head(100), use_container_width=True)
    else:
        st.success("No exact duplicate rows detected.")

elif page == "Anomaly Investigator":
    st.subheader("Anomaly Investigator")
    contamination = st.slider("Expected anomaly proportion (Isolation Forest)", 0.01, 0.20, 0.05, 0.01)
    result, error = detect_anomalies(df, contamination)
    if error:
        st.warning(error)
    else:
        count = int((result["anomaly_flag"] == "Anomaly").sum())
        st.metric("Potential anomalies flagged", count)
        st.caption("Isolation Forest flags unusual multivariate numerical patterns. A flagged row is not necessarily erroneous.")
        st.dataframe(result.head(100), use_container_width=True)
        st.download_button("Download anomaly results", result.to_csv(index=False).encode("utf-8"), "anomaly_results.csv", "text/csv")
    st.markdown("#### IQR outlier summary")
    iqr = iqr_outlier_summary(df)
    if len(iqr):
        st.dataframe(iqr, use_container_width=True)
    else:
        st.info("No suitable numerical columns for IQR analysis.")

elif page == "Relationship Explorer":
    st.subheader("Relationship Explorer")
    corr = correlation_matrix(df)
    if corr is not None:
        fig = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("At least two numerical columns are needed for a correlation heatmap.")
    st.markdown("#### Mutual information")
    target = st.selectbox("Select a target column", list(df.columns), key="mi_target")
    if st.button("Calculate feature relationships"):
        try:
            mi = mutual_information_scores(df, target)
            st.dataframe(mi, use_container_width=True)
            st.plotly_chart(px.bar(mi.head(20), x="mutual_information", y="feature", orientation="h"), use_container_width=True)
        except Exception as exc:
            st.error(f"Could not calculate mutual information: {exc}")

elif page == "Advanced Visual Analytics":
    st.subheader("Advanced Visual Analytics")
    st.caption("Explore distributions, relationships, geographic patterns and multivariate structure.")

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    tab1, tab2, tab3, tab4 = st.tabs([
        "Distribution Analysis", "Relationship Analysis",
        "Geospatial Analysis", "Multivariate Analysis"
    ])

    # Distribution charts
    with tab1:
        st.markdown("### Distribution Explorer")
        if numeric_cols:
            selected_numeric = st.selectbox(
                "Select numerical variable", numeric_cols,
                key="advanced_distribution_column"
            )
            chart_type = st.selectbox(
                "Chart type", ["Histogram", "Box Plot", "Violin Plot"],
                key="advanced_distribution_type"
            )
            if chart_type == "Histogram":
                fig = px.histogram(
                    df, x=selected_numeric, marginal="box",
                    title=f"Distribution of {selected_numeric}",
                    template="plotly_dark"
                )
                st.plotly_chart(fig, use_container_width=True)
            elif chart_type == "Box Plot":
                fig = px.box(
                    df, y=selected_numeric, points="outliers",
                    title=f"Outlier distribution: {selected_numeric}",
                    template="plotly_dark"
                )
                st.plotly_chart(fig, use_container_width=True)
            elif categorical_cols:
                group_col = st.selectbox(
                    "Group by category", categorical_cols,
                    key="advanced_violin_group"
                )
                violin_df = df[[group_col, selected_numeric]].dropna()
                top_groups = violin_df[group_col].value_counts().head(15).index
                violin_df = violin_df[violin_df[group_col].isin(top_groups)]
                if not violin_df.empty:
                    fig = px.violin(
                        violin_df, x=group_col, y=selected_numeric,
                        box=True, points="outliers",
                        title=f"{selected_numeric} by {group_col}",
                        template="plotly_dark"
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    st.caption("The chart displays up to 15 most frequent categories.")
                else:
                    st.info("No usable rows for this selection.")
            else:
                st.info("A categorical column is required for a grouped violin plot.")
        else:
            st.info("No numerical columns are available in this dataset.")

    # Relationship charts
    with tab2:
        st.markdown("### Relationship Explorer")
        if len(numeric_cols) >= 2:
            x_col = st.selectbox("X-axis", numeric_cols, key="advanced_scatter_x")
            y_col = st.selectbox(
                "Y-axis", numeric_cols,
                index=min(1, len(numeric_cols) - 1),
                key="advanced_scatter_y"
            )
            color_options = ["None"] + categorical_cols
            color_col = st.selectbox(
                "Color grouping", color_options, key="advanced_scatter_color"
            )
            scatter_data = df.sample(n=min(len(df), 5000), random_state=42)
            fig = px.scatter(
                scatter_data, x=x_col, y=y_col,
                color=None if color_col == "None" else color_col,
                title=f"{x_col} vs {y_col}", opacity=0.65,
                template="plotly_dark"
            )
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Scatter plots use at most 5,000 sampled records for responsiveness.")

            st.markdown("### Spearman Correlation Heatmap")
            corr_cols = st.multiselect(
                "Choose columns for the heatmap", numeric_cols,
                default=numeric_cols[:min(12, len(numeric_cols))],
                max_selections=20, key="advanced_corr_columns"
            )
            if len(corr_cols) >= 2:
                corr_data = df[corr_cols].corr(method="spearman")
                fig = px.imshow(
                    corr_data, text_auto=".2f", aspect="auto",
                    color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                    title="Spearman Correlation Matrix", template="plotly_dark"
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Select at least two numerical columns.")

            st.markdown("### Scatter Matrix")
            matrix_cols = st.multiselect(
                "Choose up to five variables", numeric_cols,
                default=numeric_cols[:min(4, len(numeric_cols))],
                max_selections=5, key="advanced_matrix_columns"
            )
            if len(matrix_cols) >= 2:
                matrix_data = df[matrix_cols].dropna()
                if not matrix_data.empty:
                    matrix_data = matrix_data.sample(
                        n=min(len(matrix_data), 1000), random_state=42
                    )
                    fig = px.scatter_matrix(
                        matrix_data, dimensions=matrix_cols,
                        title="Pairwise Feature Relationships",
                        template="plotly_dark"
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No complete rows for the selected variables.")
        else:
            st.info("At least two numerical columns are required for relationship charts.")

    # Geographic chart
    with tab3:
        st.markdown("### Geographic Distribution")
        lower_to_original = {str(col).lower(): col for col in df.columns}
        latitude_col = lower_to_original.get("latitude")
        longitude_col = lower_to_original.get("longitude")
        if latitude_col is not None and longitude_col is not None:
            map_data = df.dropna(subset=[latitude_col, longitude_col]).copy()
            map_data[latitude_col] = pd.to_numeric(map_data[latitude_col], errors="coerce")
            map_data[longitude_col] = pd.to_numeric(map_data[longitude_col], errors="coerce")
            map_data = map_data.dropna(subset=[latitude_col, longitude_col])
            map_data = map_data[
                map_data[latitude_col].between(-90, 90)
                & map_data[longitude_col].between(-180, 180)
            ]
            if not map_data.empty:
                map_data = map_data.sample(n=min(len(map_data), 10000), random_state=42)
                preferred_color = next(
                    (c for c in ["room_type", "neighbourhood_group"] if c in map_data.columns),
                    None
                )
                hover_columns = [
                    c for c in ["price", "neighbourhood_group", "room_type", "name"]
                    if c in map_data.columns
                ]
                fig = px.scatter_mapbox(
                    map_data, lat=latitude_col, lon=longitude_col,
                    color=preferred_color, hover_data=hover_columns,
                    zoom=9, height=600,
                    title="Geographic Distribution of Records",
                    mapbox_style="open-street-map", template="plotly_dark"
                )
                st.plotly_chart(fig, use_container_width=True)
                st.caption("Only valid coordinates are plotted; the map is capped at 10,000 points.")
            else:
                st.warning("No valid geographic coordinates were found.")
        else:
            st.info("This dataset has no columns named latitude and longitude. Geographic analysis is unavailable.")

    # Multivariate charts
    with tab4:
        st.markdown("### Parallel Coordinates")
        if len(numeric_cols) >= 2:
            parallel_cols = st.multiselect(
                "Select numerical dimensions", numeric_cols,
                default=numeric_cols[:min(5, len(numeric_cols))],
                max_selections=8, key="advanced_parallel_columns"
            )
            if len(parallel_cols) >= 2:
                parallel_data = df[parallel_cols].replace(
                    [float("inf"), float("-inf")], pd.NA
                ).dropna()
                if not parallel_data.empty:
                    parallel_data = parallel_data.sample(
                        n=min(len(parallel_data), 2000), random_state=42
                    )
                    fig = px.parallel_coordinates(
                        parallel_data, dimensions=parallel_cols,
                        color=parallel_cols[0],
                        title="Parallel Coordinates Plot", template="plotly_dark"
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No complete finite rows for these dimensions.")
            else:
                st.info("Select at least two numerical dimensions.")
        else:
            st.info("At least two numerical columns are required for parallel coordinates.")

        st.markdown("### Treemap / Hierarchical Composition")
        if len(categorical_cols) >= 2:
            hierarchy_cols = st.multiselect(
                "Select two or three categorical levels", categorical_cols,
                default=categorical_cols[:min(3, len(categorical_cols))],
                max_selections=3, key="advanced_treemap_columns"
            )
            if len(hierarchy_cols) >= 2:
                tree_data = df[hierarchy_cols].dropna()
                for col in hierarchy_cols:
                    top_values = tree_data[col].value_counts().head(30).index
                    tree_data = tree_data[tree_data[col].isin(top_values)]
                if not tree_data.empty:
                    fig = px.treemap(
                        tree_data, path=hierarchy_cols,
                        title="Hierarchical Category Composition",
                        template="plotly_dark"
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No rows remain after limiting category cardinality.")
            else:
                st.info("Select at least two categorical columns to create a treemap.")
        else:
            st.info("At least two categorical columns are required for a treemap.")

elif page == "ML Experiment Lab":
    st.subheader("ML Experiment Lab")
    st.warning("Baseline experiments only. Review target selection, leakage risks, class balance and validation design before interpreting results.")
    target = st.selectbox("Choose prediction target", list(df.columns), key="ml_target")
    test_size = st.slider("Test set proportion", 0.1, 0.4, 0.2, 0.05)
    if st.button("Run baseline experiments", type="primary"):
        with st.spinner("Training baseline models..."):
            try:
                leakage = basic_leakage_checks(df, target)
                if leakage:
                    st.warning(f"{len(leakage)} potential leakage/identifier warning(s). Review these before trusting model scores.")
                    st.dataframe(pd.DataFrame(leakage), use_container_width=True)
                results, fitted, task = run_baselines(df, target, test_size)
                st.session_state["ml_results"] = results
                st.session_state["ml_task"] = task
                st.session_state["latest_ml_target"] = target
                st.success(f"Completed {task} baseline experiments.")
                st.dataframe(results, use_container_width=True)
                metric = "F1 (weighted)" if task == "classification" else "R2"
                st.plotly_chart(px.bar(results, x="Model", y=metric, title=f"Model comparison: {metric}"), use_container_width=True)
            except Exception as exc:
                st.error(f"Experiment could not run: {exc}")
    if "ml_results" in st.session_state:
        st.markdown("#### Latest experiment")
        st.dataframe(st.session_state["ml_results"], use_container_width=True)
        st.download_button("Download experiment metrics", st.session_state["ml_results"].to_csv(index=False).encode("utf-8"), "model_comparison.csv", "text/csv")

elif page == "Investigation Report":
    st.subheader("Investigation Report")
    anomaly_result, anomaly_error = detect_anomalies(df, 0.05)
    anomaly_count = 0 if anomaly_error else int((anomaly_result["anomaly_flag"] == "Anomaly").sum())
    selected_target = st.selectbox("Optional target for leakage screening", ["(Not selected)"] + list(df.columns))
    leakage = [] if selected_target == "(Not selected)" else basic_leakage_checks(df, selected_target)
    recommendations = generate_recommendations(profile, anomaly_count, leakage)
    for item in recommendations:
        st.markdown(f"**{item['severity']} — {item['finding']}**")
        st.write(item["action"])
    pdf = create_pdf_report(dataset_name, profile, recommendations, anomaly_count)
    st.download_button("📄 Download PDF investigation report", pdf, "DataSleuth_Investigation_Report.pdf", "application/pdf", type="primary")
    st.download_button("Download recommendations (CSV)", pd.DataFrame(recommendations).to_csv(index=False).encode("utf-8"), "recommendations.csv", "text/csv")

st.sidebar.divider()
st.sidebar.caption("DataSleuth findings are screening signals. Validate decisions with domain knowledge.")
