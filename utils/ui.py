"""Shared SaaS UI components, theme styling, and session state hydration for CustomerIQ."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import streamlit as st

from utils.database import (
    init_db,
    load_dataset,
    load_model_evaluations,
    load_predictions,
    load_segments,
    save_dataset,
)
from utils.prediction import load_churn_bundle
from utils.preprocessing import clean_dataset
from utils.sample_data import load_initial_dataset
from utils.segmentation import load_segmentation_bundle

ASSETS_LOGO_PATH = Path(__file__).resolve().parent.parent / "assets" / "logo.png"


def init_app_state() -> None:
    """Hydrate session state from SQLite and Joblib models once per session."""
    if "theme" not in st.session_state:
        st.session_state["theme"] = "light"

    if "data_initialized" in st.session_state:
        return

    init_db()
    db_df, db_meta = load_dataset()

    if db_df is not None and db_meta is not None:
        st.session_state["df"] = db_df
        st.session_state["raw_df"] = db_df.copy()
        st.session_state["dataset_meta"] = db_meta
        st.session_state["cleaning_log"] = None
    else:
        raw_df, meta = load_initial_dataset()
        cleaned_df, clean_log = clean_dataset(raw_df, missing_strategy="smart")
        save_dataset(cleaned_df, meta)
        st.session_state["raw_df"] = raw_df
        st.session_state["df"] = cleaned_df
        st.session_state["dataset_meta"] = meta
        st.session_state["cleaning_log"] = clean_log

    # Load persisted segments, predictions, and Joblib bundles if available
    st.session_state["segments_df"] = load_segments()
    st.session_state["predictions_df"] = load_predictions()
    st.session_state["model_evals_df"] = load_model_evaluations()
    st.session_state["segmentation_bundle"] = load_segmentation_bundle()
    st.session_state["churn_bundle"] = load_churn_bundle()

    # Validate persisted segments/predictions length matches current dataset
    active_len = len(st.session_state["df"])
    if st.session_state["segments_df"] is not None and len(st.session_state["segments_df"]) != active_len:
        st.session_state["segments_df"] = None
    if st.session_state["predictions_df"] is not None and len(st.session_state["predictions_df"]) != active_len:
        st.session_state["predictions_df"] = None

    st.session_state["data_initialized"] = True


def apply_custom_css(theme: str = "light") -> None:
    """Inject clean enterprise SaaS styling supporting Light and Dark themes."""
    if theme == "dark":
        vars_css = """
        --bg-app: #0B1220;
        --bg-surface: #111C33;
        --bg-surface-alt: #162442;
        --bg-sidebar: #091122;
        --text-main: #F1F5F9;
        --text-muted: #94A3B8;
        --border-subtle: #1E3256;
        --navy-header: #162A4C;
        --accent-blue: #3B82F6;
        --accent-blue-soft: rgba(59, 130, 246, 0.16);
        --shadow-card: 0 4px 18px rgba(0, 0, 0, 0.30);
        """
    else:
        vars_css = """
        --bg-app: #F4F7FB;
        --bg-surface: #FFFFFF;
        --bg-surface-alt: #F8FAFC;
        --bg-sidebar: #0F2744;
        --text-main: #0F172A;
        --text-muted: #475569;
        --border-subtle: #E2E8F0;
        --navy-header: #0F2744;
        --accent-blue: #2563EB;
        --accent-blue-soft: rgba(37, 99, 235, 0.10);
        --shadow-card: 0 2px 12px rgba(15, 39, 68, 0.06);
        """

    sidebar_text_css = ""
    if theme == "light":
        sidebar_text_css = """
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0F2744 0%, #15345B 100%) !important;
            border-right: 1px solid #1E3A5F;
        }
        [data-testid="stSidebar"] * {
            color: #E2E8F0 !important;
        }
        [data-testid="stSidebar"] .stButton button {
            background-color: rgba(255, 255, 255, 0.10) !important;
            border: 1px solid rgba(255, 255, 255, 0.22) !important;
            color: #FFFFFF !important;
        }
        [data-testid="stSidebar"] .stButton button:hover {
            background-color: #2563EB !important;
            border-color: #3B82F6 !important;
        }
        [data-testid="stSidebar"] a[aria-current="page"] {
            background-color: rgba(37, 99, 235, 0.35) !important;
            border-left: 3px solid #60A5FA !important;
            border-radius: 6px;
        }
        """
    else:
        sidebar_text_css = """
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #070D1A 0%, #0E1A30 100%) !important;
            border-right: 1px solid #1E3256;
        }
        [data-testid="stSidebar"] a[aria-current="page"] {
            background-color: rgba(59, 130, 246, 0.24) !important;
            border-left: 3px solid #3B82F6 !important;
            border-radius: 6px;
        }
        """

    st.markdown(
        f"""
        <style>
        :root {{
            {vars_css}
        }}

        .stApp {{
            background-color: var(--bg-app);
            color: var(--text-main);
            font-family: 'Inter', 'Segoe UI', -apple-system, BlinkMacSystemFont, sans-serif;
        }}

        [data-testid="stHeader"] {{
            background-color: transparent;
        }}

        {sidebar_text_css}

        .ciq-page-header {{
            background: linear-gradient(135deg, #0F2744 0%, #1B365D 65%, #2563EB 100%);
            padding: 1.35rem 1.6rem;
            border-radius: 12px;
            color: #FFFFFF;
            margin-bottom: 1.25rem;
            box-shadow: 0 6px 20px rgba(15, 39, 68, 0.14);
        }}
        .ciq-page-header h1 {{
            margin: 0;
            font-size: 1.65rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #FFFFFF !important;
        }}
        .ciq-page-header p {{
            margin: 0.35rem 0 0 0;
            font-size: 0.94rem;
            color: #DBEAFE !important;
        }}

        .ciq-kpi-card {{
            background-color: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: 12px;
            padding: 1.05rem 1.15rem;
            box-shadow: var(--shadow-card);
            border-top: 3px solid var(--accent-blue);
            height: 100%;
        }}
        .ciq-kpi-label {{
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: var(--text-muted);
            margin-bottom: 0.35rem;
        }}
        .ciq-kpi-value {{
            font-size: 1.65rem;
            font-weight: 700;
            color: var(--text-main);
            line-height: 1.2;
        }}
        .ciq-kpi-sub {{
            font-size: 0.78rem;
            color: var(--text-muted);
            margin-top: 0.35rem;
        }}

        .ciq-banner-demo {{
            background-color: rgba(245, 158, 11, 0.12);
            border: 1px solid rgba(245, 158, 11, 0.45);
            border-left: 4px solid #F59E0B;
            padding: 0.75rem 1rem;
            border-radius: 8px;
            margin-bottom: 1rem;
            font-size: 0.88rem;
            color: var(--text-main);
        }}
        .ciq-banner-info {{
            background-color: var(--accent-blue-soft);
            border: 1px solid rgba(37, 99, 235, 0.32);
            border-left: 4px solid var(--accent-blue);
            padding: 0.75rem 1rem;
            border-radius: 8px;
            margin-bottom: 1rem;
            font-size: 0.88rem;
            color: var(--text-main);
        }}

        .ciq-insight-card {{
            background-color: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: 10px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.75rem;
            box-shadow: var(--shadow-card);
        }}
        .ciq-pill {{
            display: inline-block;
            padding: 0.16rem 0.58rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
        }}
        .ciq-pill-high {{
            background-color: rgba(239, 68, 68, 0.15);
            color: #EF4444;
        }}
        .ciq-pill-medium {{
            background-color: rgba(245, 158, 11, 0.16);
            color: #D97706;
        }}
        .ciq-pill-low {{
            background-color: rgba(16, 185, 129, 0.16);
            color: #10B981;
        }}
        .ciq-pill-info {{
            background-color: rgba(37, 99, 235, 0.15);
            color: #2563EB;
        }}

        div[data-testid="stDataFrame"] {{
            border: 1px solid var(--border-subtle);
            border-radius: 10px;
            overflow: hidden;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_chrome() -> None:
    """Render sidebar brand identity, theme switcher, and pipeline status."""
    with st.sidebar:
        if ASSETS_LOGO_PATH.exists():
            st.image(str(ASSETS_LOGO_PATH), width=185)
        else:
            st.markdown("## CustomerIQ")

        st.caption("Customer Intelligence & Churn Analytics")
        st.divider()

        # Light / Dark Theme toggle
        is_dark = st.toggle(
            "Dark Mode",
            value=(st.session_state.get("theme", "light") == "dark"),
            key="ciq_theme_toggle",
        )
        new_theme = "dark" if is_dark else "light"
        if new_theme != st.session_state.get("theme"):
            st.session_state["theme"] = new_theme
            st.rerun()

        st.divider()
        st.markdown("**Pipeline Status**")

        df = st.session_state.get("df")
        seg_df = st.session_state.get("segments_df")
        pred_df = st.session_state.get("predictions_df")
        meta = st.session_state.get("dataset_meta", {})

        data_ok = df is not None and not df.empty
        seg_ok = seg_df is not None and not seg_df.empty
        pred_ok = pred_df is not None and not pred_df.empty

        st.markdown(f"{'✅' if data_ok else '⚪'} Data Loaded ({len(df):,} rows)" if data_ok else "⚪ No Data Loaded")
        st.markdown(f"{'✅' if seg_ok else '⚪'} Segmentation Ready" if seg_ok else "⚪ Segmentation Pending")
        st.markdown(f"{'✅' if pred_ok else '⚪'} Churn Model Ready" if pred_ok else "⚪ Churn Model Pending")

        if meta:
            st.divider()
            badge = "Synthetic Demo" if meta.get("is_synthetic") else "Active Dataset"
            st.caption(f"**Source:** {badge}")
            st.caption(f"{meta.get('name', 'Dataset')}")


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent enterprise banner header for each module."""
    st.markdown(
        f"""
        <div class="ciq-page-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_dataset_banner() -> None:
    """Display clear notice when operating on synthetic demonstration data."""
    meta: Optional[Dict[str, Any]] = st.session_state.get("dataset_meta")
    if not meta:
        return
    if meta.get("is_synthetic"):
        st.markdown(
            """
            <div class="ciq-banner-demo">
                <strong>Demonstration Dataset Notice:</strong> Local IBM Telco CSV was not found in <code>data/</code>,
                so CustomerIQ generated a <strong>Synthetic Telco Demonstration Dataset</strong> (7,043 rows).
                Metrics, segments, and model outputs shown here are for demonstration purposes only and do not
                represent actual business results. Upload your CSV/Excel file in <strong>Data Management</strong>
                or place <code>WA_Fn-UseC_-Telco-Customer-Churn.csv</code> inside <code>data/</code>.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="ciq-banner-info">
                <strong>Active Dataset:</strong> {meta.get('name', 'Custom Dataset')}
                ({len(st.session_state['df']):,} records, {st.session_state['df'].shape[1]} columns)
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_kpi_card(label: str, value: str, subtitle: str = "", accent_color: str = "#2563EB") -> None:
    """Render a styled SaaS KPI metric card."""
    st.markdown(
        f"""
        <div class="ciq-kpi-card" style="border-top-color: {accent_color};">
            <div class="ciq-kpi-label">{label}</div>
            <div class="ciq-kpi-value">{value}</div>
            <div class="ciq-kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
