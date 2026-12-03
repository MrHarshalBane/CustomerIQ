"""Module D: Supervised Churn Prediction Pipeline & Model Comparison."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.database import save_model_evaluations, save_predictions
from utils.prediction import (
    score_single_customer,
    train_and_evaluate_churn_models,
)
from utils.preprocessing import detect_churn_column, detect_id_column
from utils.ui import (
    init_app_state,
    render_dataset_banner,
    render_kpi_card,
    render_page_header,
)
from utils.visualizations import (
    plot_confusion_matrix_seaborn,
    plot_feature_importance,
    plot_model_comparison,
    plot_roc_curves,
)

init_app_state()

theme = st.session_state.get("theme", "light")
df = st.session_state["df"]
meta = st.session_state.get("dataset_meta", {})

render_page_header(
    "Churn Prediction & Model Intelligence",
    "Compare Logistic Regression, Decision Tree, and Random Forest using leakage-free stratified pipelines.",
)
render_dataset_banner()

churn_col = detect_churn_column(df)
if churn_col is None:
    st.error(
        "No Churn target column was found in the active dataset. "
        "Please upload a dataset with a 'Churn' column (Yes/No or 1/0) in Data Management."
    )
    st.stop()

# Training controls
with st.container():
    c1, c2, c3, c4 = st.columns([1.1, 1.2, 1.0, 1.1])
    with c1:
        test_size = st.slider("Test Split Size", min_value=0.15, max_value=0.35, value=0.20, step=0.05)
    with c2:
        selection_metric = st.selectbox(
            "Best Model Selection Metric",
            options=["roc_auc", "f1_score", "recall", "precision", "accuracy"],
            format_func=lambda m: {
                "roc_auc": "ROC-AUC (Recommended for Imbalanced Risk)",
                "f1_score": "F1-Score (Precision/Recall Balance)",
                "recall": "Recall (Maximize Churn Capture)",
                "precision": "Precision (Minimize False Alarms)",
                "accuracy": "Accuracy",
            }[m],
        )
    with c3:
        use_balanced = st.checkbox("Class-Weighted Training", value=True, help="Applies class_weight='balanced' to handle churn class imbalance.")
    with c4:
        st.markdown("<div style='height: 1.55rem;'></div>", unsafe_allow_html=True)
        train_btn = st.button("Train & Compare Models", type="primary", width="stretch")

if train_btn:
    try:
        with st.spinner("Running stratified split, preprocessing pipelines, and training 3 classifiers..."):
            result = train_and_evaluate_churn_models(
                df=df,
                test_size=test_size,
                selection_metric=selection_metric,
                use_class_weight=use_balanced,
            )
            bundle = result["bundle"]
            preds = result["predictions"]
            st.session_state["churn_bundle"] = bundle
            st.session_state["predictions_df"] = preds
            save_predictions(preds)
            save_model_evaluations(
                evaluations=bundle["evaluations"],
                best_model_name=bundle["best_model_name"],
                selection_metric=bundle["selection_metric"],
                dataset_source=str(meta.get("name", "Dataset")),
            )
        st.success(f"Models trained & persisted via Joblib. Best model selected: **{bundle['best_model_name']}**.")
        st.rerun()
    except Exception as exc:
        st.error(f"Training failed: {exc}")

bundle = st.session_state.get("churn_bundle")
predictions_df = st.session_state.get("predictions_df")

if bundle is None or predictions_df is None or len(predictions_df) != len(df):
    st.info("Click **Train & Compare Models** above to train Logistic Regression, Decision Tree, and Random Forest.")
    st.stop()

# Class imbalance & Leakage safeguard summary
cb = bundle["class_balance"]
best_name = bundle["best_model_name"]
eval_df = pd.DataFrame(bundle["evaluations"])
best_row = eval_df[eval_df["model_name"] == best_name].iloc[0]

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    render_kpi_card("Best Model", best_name, f"Selected by {bundle['selection_metric'].upper()}", "#2563EB")
with k2:
    render_kpi_card("Best ROC-AUC", f"{best_row['roc_auc']:.3f}", "Ranking discrimination", "#10B981")
with k3:
    render_kpi_card("Best F1-Score", f"{best_row['f1_score']:.3f}", f"Precision {best_row['precision']:.3f} | Recall {best_row['recall']:.3f}", "#3B82F6")
with k4:
    render_kpi_card(
        "Churn Class Balance",
        f"{cb['positive_rate_pct']:.1f}% Pos",
        f"{cb['churn_positive']:,} Yes vs {cb['churn_negative']:,} No (1:{cb['imbalance_ratio']})",
        "#F59E0B" if cb["is_imbalanced"] else "#10B981",
    )
with k5:
    high_cnt = int((predictions_df["risk_category"] == "High").sum())
    render_kpi_card("High-Risk Flagged", f"{high_cnt:,}", "Probability >= 65%", "#EF4444")

with st.expander("Pipeline Integrity, Imbalance & Leakage Prevention Audit"):
    st.markdown(
        f"""
        - **Data Leakage Prevention:** Excluded identifier and target/post-hoc columns from training features: `{', '.join(bundle['excluded_cols'])}`
        - **Stratified Split:** {int((1 - bundle['test_size']) * 100)}% train / {int(bundle['test_size'] * 100)}% test stratified on `{churn_col}` (`random_state=42`).
        - **Class Imbalance Handling:** Minority positive class rate is **{cb['positive_rate_pct']:.2f}%**. Class weighting is **{'Enabled (`balanced`)' if bundle['use_class_weight'] else 'Disabled'}**.
        - **Preprocessing Reproducibility:** Identical `ColumnTransformer` (`SimpleImputer` + `StandardScaler` for {len(bundle['num_cols'])} numeric cols; `SimpleImputer` + `OneHotEncoder` for {len(bundle['cat_cols'])} categorical cols) serialized inside the Joblib `Pipeline`.
        """
    )

st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

tab_eval, tab_preds, tab_sim = st.tabs(
    ["Model Comparison & Diagnostics", "Customer-Level Predictions", "Single-Customer Churn Simulator"]
)

with tab_eval:
    st.subheader("Evaluation Metrics Table (Test Set)")
    metrics_display = eval_df[["model_name", "accuracy", "precision", "recall", "f1_score", "roc_auc"]].copy()
    metrics_display.columns = ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    metrics_display["Selected"] = metrics_display["Model"].apply(lambda m: "Best" if m == best_name else "")
    st.dataframe(metrics_display, width="stretch", hide_index=True)

    c_left, c_right = st.columns(2)
    with c_left:
        st.plotly_chart(plot_model_comparison(eval_df, theme=theme), width="stretch")
    with c_right:
        st.plotly_chart(plot_roc_curves(bundle["roc_curves"], bundle["evaluations"], theme=theme), width="stretch")

    cm_col, fi_col = st.columns([0.9, 1.3])
    with cm_col:
        inspect_model = st.selectbox(
            "Inspect Confusion Matrix & Drivers for Model",
            options=eval_df["model_name"].tolist(),
            index=eval_df["model_name"].tolist().index(best_name),
        )
        sel_ev = next(e for e in bundle["evaluations"] if e["model_name"] == inspect_model)
        fig_cm = plot_confusion_matrix_seaborn(sel_ev["confusion_matrix"], inspect_model, theme=theme)
        st.pyplot(fig_cm, width="stretch")

    with fi_col:
        fi_df = bundle["feature_importances"].get(inspect_model, pd.DataFrame())
        st.plotly_chart(plot_feature_importance(fi_df, inspect_model, theme=theme), width="stretch")

with tab_preds:
    st.subheader("Customer-Level Churn Risk Predictions")
    f1, f2 = st.columns([1.2, 1.8])
    with f1:
        risk_filter = st.multiselect(
            "Filter by Risk Category",
            options=["High", "Medium", "Low"],
            default=["High", "Medium", "Low"],
        )
    with f2:
        search_cid = st.text_input("Search Customer ID", placeholder="e.g., 7590 or CUST-0001")

    display_preds = predictions_df[predictions_df["risk_category"].isin(risk_filter)].copy()
    if search_cid.strip():
        display_preds = display_preds[
            display_preds["customer_id"].astype(str).str.contains(search_cid.strip(), case=False, na=False)
        ]

    display_preds = display_preds.sort_values("churn_probability", ascending=False).reset_index(drop=True)
    formatted_preds = display_preds.rename(
        columns={
            "customer_id": "Customer ID",
            "model_name": "Model",
            "churn_probability": "Churn Probability",
            "predicted_churn": "Predicted Churn",
            "risk_category": "Risk Category",
        }
    )
    st.dataframe(formatted_preds.head(200), width="stretch", hide_index=True)

    pred_csv = formatted_preds.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Prediction Results (CSV)",
        data=pred_csv,
        file_name="customeriq_churn_predictions.csv",
        mime="text/csv",
    )

with tab_sim:
    st.subheader("Predict Churn for a Single Customer Profile")
    st.caption(
        "Adjust customer attributes below to score churn probability using the exact saved preprocessing + ML pipeline."
    )
    feature_cols = bundle["feature_cols"]
    num_cols = set(bundle["num_cols"])

    with st.form("single_customer_sim_form"):
        sim_inputs = {}
        cols_grid = st.columns(3)
        for idx, col in enumerate(feature_cols):
            with cols_grid[idx % 3]:
                if col in num_cols:
                    series_num = pd.to_numeric(df[col], errors="coerce").dropna()
                    min_v = float(series_num.min()) if not series_num.empty else 0.0
                    max_v = float(series_num.max()) if not series_num.empty else 100.0
                    med_v = float(series_num.median()) if not series_num.empty else 0.0
                    if max_v <= min_v:
                        max_v = min_v + 10.0
                    sim_inputs[col] = st.number_input(col, min_value=min_v, max_value=max_v * 1.5, value=med_v)
                else:
                    uniq_vals = sorted(df[col].dropna().astype(str).unique().tolist())
                    if not uniq_vals:
                        uniq_vals = ["Unknown"]
                    sim_inputs[col] = st.selectbox(col, options=uniq_vals)

        sim_model = st.selectbox("Classifier to Use", options=eval_df["model_name"].tolist(), index=eval_df["model_name"].tolist().index(best_name))
        submitted = st.form_submit_button("Predict Customer Churn Risk", type="primary")

    if submitted:
        res = score_single_customer(sim_inputs, bundle=bundle, model_name=sim_model)
        prob_pct = res["churn_probability"] * 100
        rc1, rc2, rc3 = st.columns(3)
        with rc1:
            render_kpi_card("Predicted Churn Probability", f"{prob_pct:.1f}%", f"Model: {res['model_name']}", "#2563EB")
        with rc2:
            render_kpi_card(
                "Predicted Status",
                res["predicted_churn"],
                "Threshold >= 50%",
                "#EF4444" if res["predicted_churn"] == "Yes" else "#10B981",
            )
        with rc3:
            color = {"High": "#EF4444", "Medium": "#F59E0B", "Low": "#10B981"}[res["risk_category"]]
            render_kpi_card("Risk Category", res["risk_category"], "Low <35% | Med 35-65% | High >=65%", color)
