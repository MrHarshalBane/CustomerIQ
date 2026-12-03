"""Streamlit AppTest verification across all CustomerIQ pages."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _run_page(page_rel_path: str, timeout: int = 30) -> AppTest:
    prev_cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        at = AppTest.from_file(str(ROOT / page_rel_path), default_timeout=timeout)
        at.run()
        assert not at.exception, f"Exception in {page_rel_path}: {at.exception}"
        return at
    finally:
        os.chdir(prev_cwd)


def test_all_pages_render_without_exception():
    # 1. Dashboard Overview + trigger full pipeline button
    at_dash = _run_page("pages/1_Dashboard.py", timeout=60)
    run_btns = [b for b in at_dash.button if "Run Full Analytics Pipeline" in b.label]
    if run_btns:
        run_btns[0].click().run(timeout=60)
        assert not at_dash.exception

    # 2. Data Management
    _run_page("pages/2_Data_Management.py", timeout=30)

    # 3. Customer Segmentation
    _run_page("pages/3_Customer_Segmentation.py", timeout=30)

    # 4. Churn Prediction
    _run_page("pages/4_Churn_Prediction.py", timeout=45)

    # 5. Business Insights
    _run_page("pages/5_Business_Insights.py", timeout=30)

    # 6. Customer Explorer
    _run_page("pages/6_Customer_Explorer.py", timeout=30)
