"""Module B: Data Upload, Quality Inspection, Cleaning, and Export."""

from __future__ import annotations

import streamlit as st

from utils.database import clear_predictions, clear_segments, save_dataset
from utils.preprocessing import (
    clean_dataset,
    inspect_dataset,
    read_uploaded_file,
)
from utils.sample_data import load_initial_dataset
from utils.ui import (
    init_app_state,
    render_dataset_banner,
    render_kpi_card,
    render_page_header,
)

init_app_state()

render_page_header(
    "Data Management & Quality Studio",
    "Upload CSV or Excel customer datasets, inspect data health, clean anomalies, and persist to SQLite.",
)
render_dataset_banner()

# 1. Upload & Source Controls
upload_col, reset_col = st.columns([2.2, 1.0])

with upload_col:
    uploaded_file = st.file_uploader(
        "Upload Customer Dataset (.csv, .xlsx, .xls)",
        type=["csv", "xlsx", "xls"],
        help="Upload a customer dataset containing customer attributes and optionally a Churn target column.",
    )
    if uploaded_file is not None:
        if st.button("Load Uploaded Dataset", type="primary"):
            parsed_df, err = read_uploaded_file(uploaded_file.name, uploaded_file.getvalue())
            if err:
                st.error(err)
            elif parsed_df is not None:
                meta = {
                    "name": uploaded_file.name,
                    "source_type": "uploaded",
                    "is_synthetic": False,
                    "description": f"User-uploaded dataset: {uploaded_file.name}",
                }
                st.session_state["raw_df"] = parsed_df
                st.session_state["df"] = parsed_df.copy()
                st.session_state["dataset_meta"] = meta
                st.session_state["cleaning_log"] = None
                # Reset downstream segments/predictions when dataset changes
                st.session_state["segments_df"] = None
                st.session_state["predictions_df"] = None
                st.session_state["segmentation_bundle"] = None
                st.session_state["churn_bundle"] = None
                clear_segments()
                clear_predictions()
                save_dataset(parsed_df, meta)
                st.success(f"Loaded '{uploaded_file.name}' ({len(parsed_df):,} rows × {parsed_df.shape[1]} columns).")
                st.rerun()

with reset_col:
    st.markdown("**Sample / Reset Dataset**")
    st.caption("Reload the initial IBM Telco dataset (or synthetic demonstration dataset if local CSV is absent).")
    if st.button("Load / Reset Sample Dataset", width="stretch"):
        raw_df, meta = load_initial_dataset()
        st.session_state["raw_df"] = raw_df
        st.session_state["df"] = raw_df.copy()
        st.session_state["dataset_meta"] = meta
        st.session_state["cleaning_log"] = None
        st.session_state["segments_df"] = None
        st.session_state["predictions_df"] = None
        st.session_state["segmentation_bundle"] = None
        st.session_state["churn_bundle"] = None
        clear_segments()
        clear_predictions()
        cleaned_default, clean_log = clean_dataset(raw_df, missing_strategy="smart")
        st.session_state["df"] = cleaned_default
        st.session_state["cleaning_log"] = clean_log
        save_dataset(cleaned_default, meta)
        st.success("Sample dataset reloaded and saved to SQLite.")
        st.rerun()

st.divider()

# 2. Data Quality Profile (compare Raw vs Active Cleaned)
raw_df = st.session_state.get("raw_df", st.session_state["df"])
active_df = st.session_state["df"]

view_mode = st.radio(
    "Inspect Dataset State",
    ["Active Working Dataset", "Raw Loaded Snapshot (Pre-Cleaning)"],
    horizontal=True,
)
inspect_target = active_df if view_mode == "Active Working Dataset" else raw_df
profile = inspect_dataset(inspect_target)

m1, m2, m3, m4, m5 = st.columns(5)
with m1:
    render_kpi_card("Rows", f"{profile['row_count']:,}", "Total records", "#2563EB")
with m2:
    render_kpi_card("Columns", f"{profile['col_count']}", f"{profile['memory_kb']} KB in memory", "#1B365D")
with m3:
    render_kpi_card(
        "Missing Values",
        f"{profile['total_missing']:,}",
        "Includes blank strings",
        "#EF4444" if profile["total_missing"] > 0 else "#10B981",
    )
with m4:
    render_kpi_card(
        "Duplicate Rows",
        f"{profile['duplicate_rows']:,}",
        f"Dup IDs: {profile['duplicate_ids']:,}",
        "#F59E0B" if profile["duplicate_rows"] > 0 else "#10B981",
    )
with m5:
    suspect_count = len(profile["numeric_like_object_cols"])
    render_kpi_card(
        "Type Anomalies",
        f"{suspect_count}",
        ", ".join(profile["numeric_like_object_cols"]) if suspect_count else "Types clean",
        "#F59E0B" if suspect_count > 0 else "#10B981",
    )

st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

tab_preview, tab_quality, tab_clean = st.tabs(
    ["Dataset Preview", "Missing Values & Schema Audit", "Data Cleaning Pipeline"]
)

with tab_preview:
    preview_rows = st.slider("Rows to preview", min_value=10, max_value=200, value=25, step=5)
    st.dataframe(inspect_target.head(preview_rows), width="stretch")

with tab_quality:
    st.subheader("Column Schema, Missing Values & Cardinality")
    st.dataframe(profile["missing_table"], width="stretch", hide_index=True)

    if profile["numeric_like_object_cols"]:
        st.warning(
            f"Detected numeric values stored as text/object in: **{', '.join(profile['numeric_like_object_cols'])}**. "
            "Use the Data Cleaning Pipeline tab to coerce them to numeric types."
        )
    if profile["total_missing"] == 0 and profile["duplicate_rows"] == 0 and not profile["numeric_like_object_cols"]:
        st.success("No missing values, duplicate rows, or numeric-type anomalies detected in this snapshot.")

with tab_clean:
    st.subheader("Configure & Run Cleaning Pipeline")
    c1, c2 = st.columns(2)
    with c1:
        coerce_num = st.checkbox(
            "Coerce numeric-like text columns (e.g., TotalCharges) to float",
            value=True,
        )
        remove_dups = st.checkbox("Remove exact duplicate rows", value=True)
        dedup_id = st.checkbox("Deduplicate by customerID (keep first)", value=True)
    with c2:
        missing_label = st.selectbox(
            "Missing Value Strategy",
            [
                "Smart Imputation (tenure=0 TotalCharges -> 0, Median/Mode)",
                "Median (Numeric) & Mode (Categorical)",
                "Drop Rows Containing Missing Values",
                "Fill Numeric with 0 & Text with 'Unknown'",
            ],
        )
        strategy_map = {
            "Smart Imputation (tenure=0 TotalCharges -> 0, Median/Mode)": "smart",
            "Median (Numeric) & Mode (Categorical)": "median_mode",
            "Drop Rows Containing Missing Values": "drop_rows",
            "Fill Numeric with 0 & Text with 'Unknown'": "zero_unknown",
        }
        std_churn = st.checkbox("Standardize Churn target values (Yes / No)", value=True)

    if st.button("Apply Cleaning & Save to SQLite", type="primary"):
        cleaned_df, log = clean_dataset(
            raw_df,
            coerce_numeric=coerce_num,
            missing_strategy=strategy_map[missing_label],
            remove_duplicates=remove_dups,
            deduplicate_by_id=dedup_id,
            standardize_churn=std_churn,
        )
        st.session_state["df"] = cleaned_df
        st.session_state["cleaning_log"] = log
        # Clear stale segments/predictions if row count changed
        if len(cleaned_df) != len(active_df):
            st.session_state["segments_df"] = None
            st.session_state["predictions_df"] = None
            clear_segments()
            clear_predictions()
        save_dataset(cleaned_df, st.session_state["dataset_meta"])
        st.success("Dataset cleaned and persisted to SQLite successfully.")
        st.rerun()

    if st.session_state.get("cleaning_log"):
        log = st.session_state["cleaning_log"]
        st.info(
            f"**Last Cleaning Summary:** Initial rows: {log['initial_rows']:,} -> Final rows: {log['final_rows']:,} | "
            f"Coerced columns: {', '.join(log['coerced_columns']) or 'None'} | "
            f"Duplicates removed: {log['duplicates_removed']:,} | "
            f"Missing values: {log['missing_before']:,} -> {log['missing_after']:,}"
        )

st.divider()
csv_bytes = active_df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download Cleaned Dataset (CSV)",
    data=csv_bytes,
    file_name="customeriq_cleaned_dataset.csv",
    mime="text/csv",
)
