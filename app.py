"""CustomerIQ — End-to-End Customer Segmentation & Churn Prediction Platform."""

from __future__ import annotations

import streamlit as st

from utils.ui import apply_custom_css, init_app_state, render_sidebar_chrome

st.set_page_config(
    page_title="CustomerIQ | Customer Intelligence Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_app_state()
apply_custom_css(st.session_state.get("theme", "light"))
render_sidebar_chrome()

pages = [
    st.Page("pages/1_Dashboard.py", title="Dashboard Overview", icon=":material/dashboard:", default=True),
    st.Page("pages/2_Data_Management.py", title="Data Management", icon=":material/database:"),
    st.Page("pages/3_Customer_Segmentation.py", title="Customer Segmentation", icon=":material/hub:"),
    st.Page("pages/4_Churn_Prediction.py", title="Churn Prediction", icon=":material/model_training:"),
    st.Page("pages/5_Business_Insights.py", title="Business Insights", icon=":material/insights:"),
    st.Page("pages/6_Customer_Explorer.py", title="Customer Explorer", icon=":material/person_search:"),
]

navigation = st.navigation(pages)
navigation.run()
