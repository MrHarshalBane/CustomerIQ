"""Module C: K-Means Customer Segmentation."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from utils.analytics import merge_customer_intelligence
from utils.database import save_segments
from utils.preprocessing import get_clean_numeric_columns
from utils.segmentation import (
    compute_elbow_and_silhouette,
    train_segmentation_model,
)
from utils.ui import (
    init_app_state,
    render_dataset_banner,
    render_kpi_card,
    render_page_header,
)
from utils.visualizations import (
    SEGMENT_COLORS,
    _apply_plotly_theme,
    plot_elbow_silhouette_matplotlib,
    plot_segment_scatter,
)

init_app_state()

theme = st.session_state.get("theme", "light")
df = st.session_state["df"]

render_page_header(
    "Customer Segmentation Studio",
    "Cluster customers with standardized K-Means, inspect cluster profiles, and assign data-driven business segments.",
)
render_dataset_banner()

numeric_cols = get_clean_numeric_columns(df)
if len(numeric_cols) < 2:
    st.error(
        "At least 2 clean numeric columns are required for K-Means clustering. "
        "Please inspect and coerce numeric columns in Data Management."
    )
    st.stop()

default_features = [c for c in ["tenure", "MonthlyCharges", "TotalCharges"] if c in numeric_cols]
if len(default_features) < 2:
    default_features = numeric_cols[: min(3, len(numeric_cols))]

# Configuration panel
with st.container():
    c1, c2, c3 = st.columns([2.0, 1.0, 1.0])
    with c1:
        selected_features = st.multiselect(
            "Select Clustering Features (Standardized Automatically)",
            options=numeric_cols,
            default=default_features,
        )
    with c2:
        n_clusters = st.slider("Number of Clusters (k)", min_value=2, max_value=8, value=4, step=1)
    with c3:
        st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
        train_clicked = st.button("Train Segmentation Model", type="primary", width="stretch")

with st.expander("Optimal Cluster Diagnostics (Elbow & Silhouette Analysis)"):
    if len(selected_features) < 2:
        st.info("Select at least 2 features above to run Elbow & Silhouette diagnostics.")
    else:
        if st.button("Compute Elbow & Silhouette Curve (k = 2..7)"):
            with st.spinner("Evaluating cluster inertia and silhouette scores..."):
                diag_df = compute_elbow_and_silhouette(df, selected_features, k_range=range(2, 8))
                st.session_state["seg_diagnostics"] = diag_df
        if "seg_diagnostics" in st.session_state and not st.session_state["seg_diagnostics"].empty:
            diag_df = st.session_state["seg_diagnostics"]
            fig_diag = plot_elbow_silhouette_matplotlib(diag_df, theme=theme)
            st.pyplot(fig_diag, width="stretch")
            st.dataframe(diag_df, width="stretch", hide_index=True)

if train_clicked:
    if len(selected_features) < 2:
        st.error("Please select at least 2 numerical features for K-Means clustering.")
    else:
        with st.spinner("Standardizing features, fitting K-Means, and profiling segments..."):
            result = train_segmentation_model(df, feature_cols=selected_features, n_clusters=n_clusters)
            st.session_state["segmentation_bundle"] = result["bundle"]
            st.session_state["segments_df"] = result["assignments"]
            save_segments(result["assignments"])
        st.success(f"K-Means segmentation trained ({n_clusters} segments) and persisted via Joblib & SQLite.")
        st.rerun()

bundle = st.session_state.get("segmentation_bundle")
segments_df = st.session_state.get("segments_df")

if bundle is None or segments_df is None or len(segments_df) != len(df):
    st.info("Click **Train Segmentation Model** above to generate customer segments and interactive cluster charts.")
    st.stop()

profiles: pd.DataFrame = bundle["cluster_profiles"]
used_features = bundle["feature_cols"]
exp_var = bundle.get("pca_explained_variance", [0.0, 0.0])

# KPI Row
k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Segments Created", str(bundle["n_clusters"]), "Named by cluster behavior", "#2563EB")
with k2:
    render_kpi_card("Silhouette Score", f"{bundle['silhouette_score']:.3f}", "Cluster separation (-1 to 1)", "#10B981")
with k3:
    render_kpi_card("Inertia (SSE)", f"{bundle['inertia']:,.0f}", "Within-cluster sum of squares", "#1B365D")
with k4:
    largest = profiles.sort_values("customer_count", ascending=False).iloc[0]
    render_kpi_card(
        "Largest Segment",
        f"{largest['share_pct']:.1f}%",
        str(largest["segment_name"]),
        "#3B82F6",
    )

st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

# Interactive Scatter + Segment Distribution
merged_df = merge_customer_intelligence(df, segments_df=segments_df)
merged_df["PCA_1"] = segments_df["pca_x"].values
merged_df["PCA_2"] = segments_df["pca_y"].values

scatter_col, dist_col = st.columns([1.45, 1.0])
with scatter_col:
    axis_choices = ["PCA Projection (2D)"] + used_features
    view_axes = st.selectbox("Scatter Plot Axes", axis_choices, index=0)
    if view_axes == "PCA Projection (2D)":
        x_axis, y_axis = "PCA_1", "PCA_2"
        title = f"Customer Clusters (PCA: {exp_var[0]}% + {exp_var[1]}% variance)"
    else:
        x_axis = view_axes
        remaining = [f for f in used_features if f != x_axis]
        y_axis = remaining[0] if remaining else x_axis
        title = f"Customer Clusters ({x_axis} vs {y_axis})"

    fig_scatter = plot_segment_scatter(merged_df, x_col=x_axis, y_col=y_axis, theme=theme, title=title)
    st.plotly_chart(fig_scatter, width="stretch")

with dist_col:
    seg_counts = segments_df["segment_name"].value_counts().reset_index()
    seg_counts.columns = ["Segment", "Customers"]
    fig_bar = px.bar(
        seg_counts,
        x="Segment",
        y="Customers",
        color="Segment",
        color_discrete_map=SEGMENT_COLORS,
        text_auto=True,
    )
    fig_bar.update_layout(showlegend=False)
    fig_bar = _apply_plotly_theme(fig_bar, theme, "Cluster Size Distribution", height=460)
    st.plotly_chart(fig_bar, width="stretch")

# Cluster Characteristics & Segment Descriptions
st.subheader("Cluster Characteristics & Business Segment Profiles")
display_cols = ["segment_name", "cluster_id", "customer_count", "share_pct"] + used_features
if "churn_rate" in profiles.columns:
    display_cols.append("churn_rate")

st.dataframe(
    profiles[display_cols].rename(
        columns={
            "segment_name": "Business Segment",
            "cluster_id": "Cluster ID",
            "customer_count": "Customers",
            "share_pct": "Share (%)",
            "churn_rate": "Observed Churn (%)",
        }
    ),
    width="stretch",
    hide_index=True,
)

st.subheader("Segment Descriptions & Strategic Focus")
desc_cols = st.columns(2)
for idx, row in profiles.iterrows():
    with desc_cols[idx % 2]:
        churn_text = f" | Observed Churn: **{row['churn_rate']:.1f}%**" if "churn_rate" in row else ""
        st.markdown(
            f"""
            <div class="ciq-insight-card">
                <strong>{row['segment_name']}</strong> (Cluster {int(row['cluster_id'])} — {int(row['customer_count']):,} customers, {row['share_pct']:.1f}%{churn_text})
                <p style="margin: 0.4rem 0 0 0; font-size: 0.88rem; opacity: 0.9;">{row['description']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.divider()
st.subheader("Segmented Customer Records")
st.dataframe(merged_df.head(50), width="stretch", hide_index=True)

seg_csv = merged_df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download Segmented Customer Records (CSV)",
    data=seg_csv,
    file_name="customeriq_segmented_customers.csv",
    mime="text/csv",
)
