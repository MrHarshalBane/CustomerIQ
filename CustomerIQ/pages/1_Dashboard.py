"""Module A: Executive Dashboard Overview."""

from __future__ import annotations

import streamlit as st

from utils.analytics import compute_dashboard_kpis
from utils.database import save_model_evaluations, save_predictions, save_segments
from utils.prediction import train_and_evaluate_churn_models
from utils.preprocessing import detect_churn_column, get_clean_numeric_columns
from utils.segmentation import train_segmentation_model
from utils.ui import (
    init_app_state,
    render_dataset_banner,
    render_kpi_card,
    render_page_header,
)
from utils.visualizations import (
    plot_churn_trends,
    plot_customer_distribution,
    plot_revenue_distribution,
)

init_app_state()

theme = st.session_state.get("theme", "light")
df = st.session_state["df"]
segments_df = st.session_state.get("segments_df")
predictions_df = st.session_state.get("predictions_df")
meta = st.session_state.get("dataset_meta", {})

render_page_header(
    "CustomerIQ Executive Dashboard",
    "Unified customer segmentation, churn risk monitoring, and revenue intelligence.",
)
render_dataset_banner()

kpis = compute_dashboard_kpis(df, segments_df, predictions_df)

# Quick one-click ML & Segmentation initialization bar if models haven't been run yet
if segments_df is None or predictions_df is None:
    with st.container():
        st.info(
            "Run the default **Segmentation & Churn Prediction Pipeline** below (or configure each step "
            "individually in the sidebar modules) to populate ML risk scores and segment distributions."
        )
        if st.button("Run Full Analytics Pipeline (K-Means + Churn ML)", type="primary", width="content"):
            with st.spinner("Training K-Means segmentation and comparing Churn ML models..."):
                num_cols = get_clean_numeric_columns(df)
                preferred = [c for c in ["tenure", "MonthlyCharges", "TotalCharges"] if c in num_cols]
                seg_features = preferred if len(preferred) >= 2 else num_cols[:3]
                if len(seg_features) >= 2:
                    seg_res = train_segmentation_model(df, feature_cols=seg_features, n_clusters=4)
                    st.session_state["segmentation_bundle"] = seg_res["bundle"]
                    st.session_state["segments_df"] = seg_res["assignments"]
                    save_segments(seg_res["assignments"])

                if detect_churn_column(df) is not None:
                    pred_res = train_and_evaluate_churn_models(df)
                    st.session_state["churn_bundle"] = pred_res["bundle"]
                    st.session_state["predictions_df"] = pred_res["predictions"]
                    save_predictions(pred_res["predictions"])
                    save_model_evaluations(
                        evaluations=pred_res["bundle"]["evaluations"],
                        best_model_name=pred_res["bundle"]["best_model_name"],
                        selection_metric=pred_res["bundle"]["selection_metric"],
                        dataset_source=str(meta.get("name", "Dataset")),
                    )
            st.rerun()

# Row 1: 6 Core KPI Cards dynamically computed from dataset
col1, col2, col3, col4, col5, col6 = st.columns(6)
with col1:
    render_kpi_card(
        "Total Customers",
        f"{kpis['total_customers']:,}",
        f"MRR: ${kpis['monthly_revenue']:,.0f}",
        accent_color="#2563EB",
    )
with col2:
    render_kpi_card(
        "Churned Customers",
        f"{kpis['total_churned']:,}",
        "Observed target = Yes" if kpis["has_churn_col"] else "No Churn col",
        accent_color="#EF4444",
    )
with col3:
    render_kpi_card(
        "Churn Rate",
        f"{kpis['churn_rate_pct']:.1f}%",
        "Dynamic dataset rate",
        accent_color="#F59E0B",
    )
with col4:
    render_kpi_card(
        "Active Customers",
        f"{kpis['active_customers']:,}",
        "Currently retained base",
        accent_color="#10B981",
    )
with col5:
    render_kpi_card(
        "High-Risk Customers",
        f"{kpis['high_risk_customers']:,}",
        kpis["high_risk_source"],
        accent_color="#DC2626",
    )
with col6:
    seg_display = str(kpis["num_segments"]) if kpis["num_segments"] > 0 else "Not Run"
    render_kpi_card(
        "Customer Segments",
        seg_display,
        "K-Means behavioral cohorts" if kpis["num_segments"] > 0 else "Train in Segmentation",
        accent_color="#1B365D",
    )

st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

# Row 2: Distribution & Churn Trends
chart_left, chart_right = st.columns(2)
with chart_left:
    fig_dist = plot_customer_distribution(df, segments_df, theme=theme)
    st.plotly_chart(fig_dist, width="stretch")

with chart_right:
    fig_trend = plot_churn_trends(df, theme=theme)
    st.plotly_chart(fig_trend, width="stretch")

# Row 3: Revenue Distribution & Quick Summary Table
rev_col, summary_col = st.columns([1.35, 1.0])
with rev_col:
    fig_rev = plot_revenue_distribution(df, theme=theme)
    st.plotly_chart(fig_rev, width="stretch")

with summary_col:
    st.subheader("Portfolio Health Snapshot")
    if "Contract" in df.columns and "MonthlyCharges" in df.columns:
        work = df.copy()
        work["MonthlyCharges"] = work["MonthlyCharges"].astype(float)
        if "Churn" in work.columns:
            work["_churn"] = work["Churn"].astype(str).str.lower().isin(["yes", "1", "true"]).astype(int)
            snap = (
                work.groupby("Contract")
                .agg(
                    Customers=("Contract", "count"),
                    Avg_Monthly=("MonthlyCharges", "mean"),
                    Churn_Rate=("_churn", lambda s: round(float(s.mean()) * 100, 1)),
                )
                .reset_index()
            )
            snap.columns = ["Contract", "Customers", "Avg Charge ($)", "Churn Rate (%)"]
            snap["Avg Charge ($)"] = snap["Avg Charge ($)"].round(2)
        else:
            snap = (
                work.groupby("Contract")
                .agg(Customers=("Contract", "count"), Avg_Monthly=("MonthlyCharges", "mean"))
                .reset_index()
            )
            snap.columns = ["Contract", "Customers", "Avg Charge ($)"]
            snap["Avg Charge ($)"] = snap["Avg Charge ($)"].round(2)
        st.dataframe(snap, width="stretch", hide_index=True)

    churn_bundle = st.session_state.get("churn_bundle")
    if churn_bundle:
        best_name = churn_bundle["best_model_name"]
        best_ev = next((e for e in churn_bundle["evaluations"] if e["model_name"] == best_name), None)
        if best_ev:
            st.success(
                f"**Active Best Classifier:** {best_name} | "
                f"ROC-AUC: **{best_ev['roc_auc']:.3f}** | F1: **{best_ev['f1_score']:.3f}**"
            )
    else:
        st.caption("Train churn classifiers in **Churn Prediction** to display model telemetry here.")
