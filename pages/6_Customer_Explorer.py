"""Module F: Searchable Customer Explorer & Individual Profile Inspector."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.analytics import merge_customer_intelligence
from utils.preprocessing import detect_churn_column, detect_id_column
from utils.ui import (
    init_app_state,
    render_dataset_banner,
    render_kpi_card,
    render_page_header,
)

init_app_state()

df = st.session_state["df"]
segments_df = st.session_state.get("segments_df")
predictions_df = st.session_state.get("predictions_df")

render_page_header(
    "Customer Explorer & Profile Inspector",
    "Search individual customers, filter by segment, churn status, and risk tier, and inspect full profiles.",
)
render_dataset_banner()

merged = merge_customer_intelligence(df, segments_df=segments_df, predictions_df=predictions_df)
id_col = detect_id_column(merged) or "customerID"
churn_col = detect_churn_column(merged)

# Filters bar
f1, f2, f3, f4 = st.columns([1.4, 1.2, 1.0, 1.0])
with f1:
    search_query = st.text_input("Search by Customer ID", placeholder="Enter full or partial Customer ID...")
with f2:
    if "segment_name" in merged.columns and merged["segment_name"].notna().any():
        seg_options = ["All Segments"] + sorted(merged["segment_name"].dropna().unique().tolist())
        sel_segment = st.selectbox("Filter by Segment", options=seg_options)
    else:
        sel_segment = "All Segments"
        st.selectbox("Filter by Segment", options=["Not Segmented Yet"], disabled=True)
with f3:
    if churn_col is not None:
        churn_options = ["All"] + sorted(merged[churn_col].dropna().astype(str).unique().tolist())
        sel_churn = st.selectbox("Filter by Churn Status", options=churn_options)
    else:
        sel_churn = "All"
        st.selectbox("Filter by Churn Status", options=["N/A"], disabled=True)
with f4:
    if "risk_category" in merged.columns and merged["risk_category"].notna().any():
        risk_options = ["All Risks", "High", "Medium", "Low"]
        sel_risk = st.selectbox("Filter by Risk Category", options=risk_options)
    else:
        sel_risk = "All Risks"
        st.selectbox("Filter by Risk Category", options=["Not Predicted Yet"], disabled=True)

filtered = merged.copy()
if search_query.strip():
    filtered = filtered[filtered[id_col].astype(str).str.contains(search_query.strip(), case=False, na=False)]
if sel_segment != "All Segments" and "segment_name" in filtered.columns:
    filtered = filtered[filtered["segment_name"] == sel_segment]
if sel_churn != "All" and churn_col is not None:
    filtered = filtered[filtered[churn_col].astype(str) == sel_churn]
if sel_risk != "All Risks" and "risk_category" in filtered.columns:
    filtered = filtered[filtered["risk_category"] == sel_risk]

st.caption(f"Showing **{len(filtered):,}** of **{len(merged):,}** total customer records.")

priority_cols = [
    c
    for c in [
        id_col,
        "segment_name",
        "risk_category",
        "churn_probability",
        "predicted_churn",
        churn_col,
        "Contract",
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
    ]
    if c and c in filtered.columns
]
remaining_cols = [c for c in filtered.columns if c not in priority_cols]
ordered_cols = priority_cols + remaining_cols

# Pagination for fast rendering on large tables
page_size = 50
total_pages = max(1, (len(filtered) + page_size - 1) // page_size)
page_num = st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1) if total_pages > 1 else 1
start_idx = (page_num - 1) * page_size
end_idx = start_idx + page_size

st.dataframe(filtered[ordered_cols].iloc[start_idx:end_idx], width="stretch", hide_index=True)

if not filtered.empty:
    st.download_button(
        "Download Filtered Customers (CSV)",
        data=filtered[ordered_cols].to_csv(index=False).encode("utf-8"),
        file_name="customeriq_filtered_customers.csv",
        mime="text/csv",
    )

st.divider()
st.subheader("Individual Customer Profile")

if filtered.empty:
    st.info("No matching customers found for the current filters.")
    st.stop()

candidate_ids = filtered[id_col].astype(str).head(500).tolist()
selected_cid = st.selectbox("Select Customer ID to Inspect", options=candidate_ids)

profile_row = filtered[filtered[id_col].astype(str) == selected_cid].iloc[0]

# Profile Summary Cards
p1, p2, p3, p4 = st.columns(4)
with p1:
    seg_val = str(profile_row.get("segment_name", "Not Segmented")) if pd.notna(profile_row.get("segment_name")) else "Not Segmented"
    render_kpi_card("Customer Segment", seg_val, f"ID: {selected_cid}", "#2563EB")
with p2:
    if pd.notna(profile_row.get("churn_probability")):
        prob_val = f"{float(profile_row['churn_probability']) * 100:.1f}%"
        pred_sub = f"Predicted Churn: {profile_row.get('predicted_churn', 'N/A')}"
    else:
        prob_val = "N/A"
        pred_sub = "Train Churn Model to score"
    render_kpi_card("Predicted Churn Prob.", prob_val, pred_sub, "#EF4444")
with p3:
    risk_val = str(profile_row.get("risk_category", "N/A")) if pd.notna(profile_row.get("risk_category")) else "N/A"
    risk_color = {"High": "#EF4444", "Medium": "#F59E0B", "Low": "#10B981"}.get(risk_val, "#64748B")
    render_kpi_card("Risk Category", risk_val, "ML risk tier", risk_color)
with p4:
    mc = profile_row.get("MonthlyCharges")
    mc_str = f"${float(mc):,.2f}/mo" if pd.notna(mc) else "N/A"
    tenure_v = profile_row.get("tenure")
    tenure_sub = f"Tenure: {int(float(tenure_v))} months" if pd.notna(tenure_v) else ""
    render_kpi_card("Billing & Tenure", mc_str, tenure_sub, "#1B365D")

st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

if pd.notna(profile_row.get("churn_probability")):
    prob_float = float(profile_row["churn_probability"])
    st.progress(min(max(prob_float, 0.0), 1.0), text=f"Predicted Churn Probability: {prob_float * 100:.1f}%")

# Full attributes table
attr_items = [
    {"Attribute": col, "Value": str(profile_row[col]) if pd.notna(profile_row[col]) else "N/A"}
    for col in ordered_cols
]
attr_df = pd.DataFrame(attr_items)
left_attr, right_attr = st.columns(2)
mid = (len(attr_df) + 1) // 2
with left_attr:
    st.dataframe(attr_df.iloc[:mid], width="stretch", hide_index=True)
with right_attr:
    st.dataframe(attr_df.iloc[mid:], width="stretch", hide_index=True)
