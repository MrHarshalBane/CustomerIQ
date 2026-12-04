"""Automated verification suite for CustomerIQ backend, ML pipelines, SQLite, and charts."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.analytics import compute_dashboard_kpis, generate_business_insights
from utils.database import (
    init_db,
    load_dataset,
    load_model_evaluations,
    load_predictions,
    load_segments,
    save_dataset,
    save_model_evaluations,
    save_predictions,
    save_segments,
)
from utils.prediction import (
    LEAKAGE_COLUMN_TOKENS,
    load_churn_bundle,
    score_single_customer,
    train_and_evaluate_churn_models,
)
from utils.preprocessing import (
    clean_dataset,
    compute_dataframe_describe,
    inspect_dataset,
    read_uploaded_file,
    standardize_dataframe_schema,
)
from utils.sample_data import generate_synthetic_telco_data
from utils.segmentation import (
    apply_segmentation_bundle,
    load_segmentation_bundle,
    train_segmentation_model,
)
from utils.visualizations import (
    plot_churn_trends,
    plot_confusion_matrix_seaborn,
    plot_contract_churn_bar,
    plot_customer_distribution,
    plot_elbow_silhouette_matplotlib,
    plot_feature_importance,
    plot_model_comparison,
    plot_revenue_distribution,
    plot_roc_curves,
    plot_segment_revenue_and_churn,
    plot_segment_scatter,
)


def test_synthetic_data_and_cleaning(tmp_path: Path):
    raw_df = generate_synthetic_telco_data(n_rows=300, seed=42)
    assert len(raw_df) == 300
    assert "TotalCharges" in raw_df.columns

    profile = inspect_dataset(raw_df)
    assert "TotalCharges" in profile["numeric_like_object_cols"]

    # Add a duplicate row to verify deduplication
    dup_df = pd.concat([raw_df, raw_df.iloc[[0]]], ignore_index=True)
    cleaned_df, log = clean_dataset(dup_df, missing_strategy="smart")
    assert len(cleaned_df) == 300
    assert log["duplicates_removed"] == 1
    assert log["missing_after"] == 0
    assert pd.api.types.is_numeric_dtype(cleaned_df["TotalCharges"])


def test_upload_validation_and_excel(tmp_path: Path):
    # Empty file error
    df_empty, err_empty = read_uploaded_file("empty.csv", b"")
    assert df_empty is None and err_empty is not None

    # Unsupported extension
    df_bad, err_bad = read_uploaded_file("data.json", b'{"a": 1}')
    assert df_bad is None and "Unsupported" in err_bad

    # Valid Excel bytes
    sample = generate_synthetic_telco_data(n_rows=40, seed=7)
    buf = io.BytesIO()
    sample.to_excel(buf, index=False)
    parsed_xlsx, err_xlsx = read_uploaded_file("sample.xlsx", buf.getvalue())
    assert err_xlsx is None
    assert parsed_xlsx is not None and len(parsed_xlsx) == 40


def test_end_to_end_ml_sqlite_and_visuals(tmp_path: Path):
    db_path = tmp_path / "test_customeriq.db"
    seg_path = tmp_path / "seg_bundle.joblib"
    churn_path = tmp_path / "churn_bundle.joblib"

    raw_df = generate_synthetic_telco_data(n_rows=500, seed=42)
    # Inject a sensitive column to verify SQLite strips it
    raw_df["email"] = "sensitive@example.com"
    cleaned_df, _ = clean_dataset(raw_df, missing_strategy="smart")

    meta = {"name": "Test Synthetic", "source_type": "synthetic_demo", "is_synthetic": True, "description": "test"}
    init_db(db_path)
    save_dataset(cleaned_df, meta, db_path=db_path)
    loaded_df, loaded_meta = load_dataset(db_path=db_path)
    assert loaded_df is not None
    assert "email" not in loaded_df.columns
    assert loaded_meta["is_synthetic"] is True

    # Segmentation
    seg_res = train_segmentation_model(
        cleaned_df,
        feature_cols=["tenure", "MonthlyCharges", "TotalCharges"],
        n_clusters=4,
        save_path=seg_path,
    )
    assert seg_path.exists()
    assert len(seg_res["assignments"]) == len(cleaned_df)
    assert set(seg_res["profiles"]["segment_name"]).issubset(
        {"High Value Customers", "Regular Customers", "Low Engagement Customers", "At-Risk Customers"}
    )
    save_segments(seg_res["assignments"], db_path=db_path)
    assert len(load_segments(db_path=db_path)) == len(cleaned_df)

    reloaded_seg = load_segmentation_bundle(seg_path)
    assert reloaded_seg is not None
    re_scored_seg = apply_segmentation_bundle(cleaned_df, reloaded_seg)
    assert re_scored_seg is not None and len(re_scored_seg) == len(cleaned_df)

    # Churn prediction
    pred_res = train_and_evaluate_churn_models(cleaned_df, save_path=churn_path)
    assert churn_path.exists()
    bundle = pred_res["bundle"]
    preds = pred_res["predictions"]
    assert len(preds) == len(cleaned_df)
    assert len(bundle["evaluations"]) == 3

    # Verify leakage prevention
    feature_lower = {c.lower() for c in bundle["feature_cols"]}
    assert feature_lower.isdisjoint(LEAKAGE_COLUMN_TOKENS)

    save_predictions(preds, db_path=db_path)
    save_model_evaluations(
        bundle["evaluations"],
        bundle["best_model_name"],
        bundle["selection_metric"],
        "Test Synthetic",
        db_path=db_path,
    )
    assert len(load_predictions(db_path=db_path)) == len(cleaned_df)
    assert len(load_model_evaluations(db_path=db_path)) == 3

    # Single customer scoring from reloaded joblib bundle
    reloaded_churn = load_churn_bundle(churn_path)
    assert reloaded_churn is not None
    sample_row = cleaned_df.iloc[0].to_dict()
    single_out = score_single_customer(sample_row, reloaded_churn)
    assert 0.0 <= single_out["churn_probability"] <= 1.0
    assert single_out["risk_category"] in {"Low", "Medium", "High"}

    # KPIs & Business Insights
    kpis = compute_dashboard_kpis(cleaned_df, seg_res["assignments"], preds)
    assert kpis["total_customers"] == len(cleaned_df)
    assert kpis["num_segments"] == 4

    insights = generate_business_insights(cleaned_df, seg_res["assignments"], preds)
    assert not insights["segment_summary"].empty
    assert not insights["contract_summary"].empty
    assert len(insights["recommendations"]) >= 1

    # Visualizations smoke test for light & dark themes
    for theme in ("light", "dark"):
        assert plot_customer_distribution(cleaned_df, seg_res["assignments"], theme=theme) is not None
        assert plot_churn_trends(cleaned_df, theme=theme) is not None
        assert plot_revenue_distribution(cleaned_df, theme=theme) is not None
        assert plot_contract_churn_bar(insights["contract_summary"], theme=theme) is not None
        assert plot_segment_revenue_and_churn(insights["segment_summary"], theme=theme) is not None
        merged_seg = cleaned_df.copy()
        merged_seg["segment_name"] = seg_res["assignments"]["segment_name"].values
        merged_seg["PCA_1"] = seg_res["assignments"]["pca_x"].values
        merged_seg["PCA_2"] = seg_res["assignments"]["pca_y"].values
        assert plot_segment_scatter(merged_seg, "PCA_1", "PCA_2", theme=theme) is not None
        eval_df = pd.DataFrame(bundle["evaluations"])
        assert plot_model_comparison(eval_df, theme=theme) is not None
        assert plot_roc_curves(bundle["roc_curves"], bundle["evaluations"], theme=theme) is not None
        assert plot_feature_importance(bundle["feature_importances"][bundle["best_model_name"]], bundle["best_model_name"], theme=theme) is not None
        fig_cm = plot_confusion_matrix_seaborn(bundle["evaluations"][0]["confusion_matrix"], "Test", theme=theme)
        assert fig_cm is not None
        fig_diag = plot_elbow_silhouette_matplotlib(pd.DataFrame({"k": [2, 3], "inertia": [100, 60], "silhouette": [0.4, 0.45]}), theme=theme)
        assert fig_diag is not None


def test_standardize_dataframe_schema_and_describe():
    raw_df = generate_synthetic_telco_data(n_rows=120, seed=11)
    std_df, log = standardize_dataframe_schema(raw_df, snake_case=True)
    assert log["snake_case_applied"] is True
    assert "customer_id" in std_df.columns
    assert "total_charges" in std_df.columns
    assert log["missing_after"] == 0

    desc = compute_dataframe_describe(std_df)
    assert not desc.empty
    assert "feature" in desc.columns
    assert "mean" in desc.columns
