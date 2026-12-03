"""Module E: Business Insights & Rule-Based Retention Recommendations."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from utils.analytics import generate_business_insights
from utils.ui import (
    init_app_state,
    render_dataset_banner,
    render_kpi_card,
    render_page_header,
)
from utils.visualizations import (
    BLUE_ACCENT,
    RED_DANGER,
    _apply_plotly_theme,
    plot_contract_churn_bar,
    plot_segment_revenue_and_churn,
)

init_app_state()

theme = st.session_state.get("theme", "light")
df = st.session_state["df"]
segments_df = st.session_state.get("segments_df")
predictions_df = st.session_state.get("predictions_df")

render_page_header(
    "Business Insights & Retention Strategy",
    "Identify revenue exposure, contract and pricing patterns, and transparent rule-based retention actions.",
)
render_dataset_banner()

if segments_df is None or predictions_df is None:
    st.warning(
        "Some insight tables are operating in partial mode because **Customer Segmentation** and/or **Churn Prediction** "
        "have not been run yet. Run both modules (or click the pipeline button on the Dashboard) for complete intelligence."
    )

insights = generate_business_insights(df, segments_df=segments_df, predictions_df=predictions_df)
metrics = insights["metrics"]
seg_summary = insights["segment_summary"]
contract_summary = insights["contract_summary"]
charge_tiers = insights["charge_tier_summary"]
hv_risk = insights["high_value_at_risk"]
low_eng = insights["declining_engagement"]

# Top KPI Cards
k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card(
        "Total Monthly Revenue",
        f"${metrics.get('total_monthly_revenue', 0):,.2f}",
        "Across active & churned records",
        "#2563EB",
    )
with k2:
    render_kpi_card(
        "High-Value at Risk",
        f"{metrics.get('high_value_at_risk_count', 0):,}",
        f"Exposed MRR: ${metrics.get('high_value_at_risk_mrr', 0):,.2f}",
        "#EF4444",
    )
with k3:
    render_kpi_card(
        "Shallow Engagement Cohort",
        f"{metrics.get('low_engagement_count', 0):,}",
        "Active, <=1 add-on, tenure <=18m",
        "#F59E0B",
    )
with k4:
    if not seg_summary.empty and seg_summary["Churn Rate (%)"].notna().any():
        worst_seg = seg_summary.sort_values("Churn Rate (%)", ascending=False).iloc[0]
        render_kpi_card(
            "Highest-Churn Segment",
            f"{worst_seg['Churn Rate (%)']:.1f}%",
            str(worst_seg["Segment"]),
            "#DC2626",
        )
    else:
        render_kpi_card("Highest-Churn Segment", "N/A", "Run Segmentation to populate", "#64748B")

st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

# Transparent Rule-Based Recommendations
st.subheader("Transparent Rule-Based Retention Recommendations")
st.caption(
    "Note: Findings below reflect observed statistical associations and heuristic thresholds in the dataset; "
    "they do not imply proven causal effects without controlled experimentation."
)

for rec in insights["recommendations"]:
    pill_class = {
        "High": "ciq-pill-high",
        "Medium": "ciq-pill-medium",
        "Low": "ciq-pill-low",
        "Info": "ciq-pill-info",
    }.get(rec["priority"], "ciq-pill-info")

    st.markdown(
        f"""
        <div class="ciq-insight-card">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.35rem;">
                <strong>{rec['category']}</strong>
                <span class="ciq-pill {pill_class}">{rec['priority']} Priority</span>
            </div>
            <div style="font-size:0.9rem; margin-bottom:0.35rem;"><strong>Observed Pattern:</strong> {rec['finding']}</div>
            <div style="font-size:0.9rem; opacity:0.92;"><strong>Recommended Action:</strong> {rec['recommendation']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.divider()

# Segment Revenue & Churn + Contract Associations
c_left, c_right = st.columns(2)
with c_left:
    st.subheader("Revenue Contribution & Churn by Segment")
    if not seg_summary.empty:
        st.plotly_chart(plot_segment_revenue_and_churn(seg_summary, theme=theme), width="stretch")
        st.dataframe(seg_summary, width="stretch", hide_index=True)
    else:
        st.info("Train K-Means clustering in **Customer Segmentation** to analyze revenue & churn by segment.")

with c_right:
    st.subheader("Contract Types Associated with Churn")
    if not contract_summary.empty:
        st.plotly_chart(plot_contract_churn_bar(contract_summary, theme=theme), width="stretch")
        st.dataframe(contract_summary, width="stretch", hide_index=True)
    else:
        st.info("No `Contract` column detected in active dataset.")

st.divider()

# Monthly Charge Patterns
st.subheader("Monthly Charge Tier Patterns")
if not charge_tiers.empty:
    mc1, mc2 = st.columns([1.2, 1.0])
    with mc1:
        y_col = "Observed Churn Rate (%)" if charge_tiers["Observed Churn Rate (%)"].notna().any() else "Avg Monthly Charge ($)"
        fig_tier = px.bar(
            charge_tiers,
            x="Monthly Charge Tier",
            y=y_col,
            text_auto=True,
            color_discrete_sequence=[RED_DANGER if "Churn" in y_col else BLUE_ACCENT],
        )
        st.plotly_chart(_apply_plotly_theme(fig_tier, theme, f"{y_col} Across Charge Quartiles", height=340), width="stretch")
    with mc2:
        st.dataframe(charge_tiers, width="stretch", hide_index=True)
else:
    st.info("Monthly charge tier breakdown requires a numeric `MonthlyCharges` column.")

st.divider()

# High-value customers at risk & Declining engagement cohorts
tab_hv, tab_eng = st.tabs(["High-Value Customers at Risk", "Shallow / Declining Engagement Cohort"])

with tab_hv:
    if not hv_risk.empty:
        st.dataframe(hv_risk.head(150), width="stretch", hide_index=True)
        st.download_button(
            "Download High-Value At-Risk List (CSV)",
            data=hv_risk.to_csv(index=False).encode("utf-8"),
            file_name="customeriq_high_value_at_risk.csv",
            mime="text/csv",
        )
    else:
        st.info("No active high-value customers currently flagged as Medium or High risk.")

with tab_eng:
    if not low_eng.empty:
        st.dataframe(low_eng.head(150), width="stretch", hide_index=True)
        st.download_button(
            "Download Low-Engagement Cohort (CSV)",
            data=low_eng.to_csv(index=False).encode("utf-8"),
            file_name="customeriq_low_engagement_cohort.csv",
            mime="text/csv",
        )
    else:
        st.info("No active low-engagement early-tenure cohort rows matched the criteria.")
