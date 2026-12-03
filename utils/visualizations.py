"""Theme-aware Plotly, Matplotlib, and Seaborn visualization builders for CustomerIQ."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns

NAVY_PRIMARY = "#1B365D"
BLUE_ACCENT = "#2563EB"
BLUE_LIGHT = "#3B82F6"
TEAL_SUCCESS = "#10B981"
AMBER_WARN = "#F59E0B"
RED_DANGER = "#EF4444"
SLATE_MUTED = "#64748B"

SEGMENT_COLORS = {
    "High Value Customers": "#10B981",
    "Regular Customers": "#2563EB",
    "Low Engagement Customers": "#F59E0B",
    "At-Risk Customers": "#EF4444",
}

RISK_COLORS = {
    "Low": "#10B981",
    "Medium": "#F59E0B",
    "High": "#EF4444",
}


def _palette(theme: str) -> Dict[str, str]:
    if theme == "dark":
        return {
            "bg": "rgba(0,0,0,0)",
            "plot_bg": "rgba(15, 23, 42, 0.35)",
            "text": "#E2E8F0",
            "grid": "rgba(148, 163, 184, 0.16)",
            "card_bg": "#111C33",
        }
    return {
        "bg": "rgba(0,0,0,0)",
        "plot_bg": "rgba(248, 250, 252, 0.7)",
        "text": "#0F172A",
        "grid": "rgba(15, 23, 42, 0.08)",
        "card_bg": "#FFFFFF",
    }


def _apply_plotly_theme(fig: go.Figure, theme: str, title: str = "", height: int = 380) -> go.Figure:
    pal = _palette(theme)
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=pal["text"], family="Inter, Segoe UI, sans-serif")),
        paper_bgcolor=pal["bg"],
        plot_bgcolor=pal["plot_bg"],
        font=dict(color=pal["text"], family="Inter, Segoe UI, sans-serif", size=12),
        height=height,
        margin=dict(l=24, r=24, t=48 if title else 24, b=24),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(gridcolor=pal["grid"], zerolinecolor=pal["grid"]),
        yaxis=dict(gridcolor=pal["grid"], zerolinecolor=pal["grid"]),
    )
    return fig


def plot_customer_distribution(
    df: pd.DataFrame,
    segments_df: Optional[pd.DataFrame],
    theme: str = "light",
) -> go.Figure:
    """Plot customer distribution by business segment (or contract/tenure fallback)."""
    if segments_df is not None and not segments_df.empty and "segment_name" in segments_df.columns:
        counts = segments_df["segment_name"].value_counts().reset_index()
        counts.columns = ["Segment", "Customers"]
        colors = [SEGMENT_COLORS.get(s, BLUE_ACCENT) for s in counts["Segment"]]
        fig = go.Figure(
            data=[
                go.Pie(
                    labels=counts["Segment"],
                    values=counts["Customers"],
                    hole=0.52,
                    marker=dict(colors=colors, line=dict(color="#FFFFFF" if theme == "light" else "#0F172A", width=2)),
                    textinfo="percent+label",
                )
            ]
        )
        return _apply_plotly_theme(fig, theme, "Customer Distribution by Segment", height=370)

    if "Contract" in df.columns:
        counts = df["Contract"].value_counts().reset_index()
        counts.columns = ["Contract", "Customers"]
        fig = px.bar(
            counts,
            x="Contract",
            y="Customers",
            color="Contract",
            color_discrete_sequence=[BLUE_ACCENT, NAVY_PRIMARY, BLUE_LIGHT],
            text_auto=True,
        )
        fig.update_layout(showlegend=False)
        return _apply_plotly_theme(fig, theme, "Customer Distribution by Contract Type", height=370)

    # Generic fallback using first categorical column
    cat_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    col = cat_cols[0] if cat_cols else df.columns[0]
    counts = df[col].astype(str).value_counts().head(8).reset_index()
    counts.columns = [col, "Customers"]
    fig = px.bar(counts, x=col, y="Customers", color_discrete_sequence=[BLUE_ACCENT], text_auto=True)
    return _apply_plotly_theme(fig, theme, f"Customer Distribution by {col}", height=370)


def plot_churn_trends(df: pd.DataFrame, theme: str = "light") -> go.Figure:
    """Plot churn rate trend across tenure cohorts or contract types."""
    work = df.copy()
    if "Churn" not in work.columns:
        fig = go.Figure()
        fig.add_annotation(text="No Churn column in active dataset", showarrow=False, font=dict(size=14))
        return _apply_plotly_theme(fig, theme, "Churn Trends", height=370)

    work["_churn_bin"] = work["Churn"].astype(str).str.strip().str.lower().isin(["yes", "1", "true", "churned"]).astype(int)

    if "tenure" in work.columns:
        work["_tenure"] = pd.to_numeric(work["tenure"], errors="coerce").fillna(0)
        bins = [-1, 6, 12, 24, 36, 48, 60, 1000]
        labels = ["0-6m", "7-12m", "13-24m", "25-36m", "37-48m", "49-60m", "60m+"]
        work["Tenure Cohort"] = pd.cut(work["_tenure"], bins=bins, labels=labels)
        grouped = (
            work.groupby("Tenure Cohort", observed=False)
            .agg(Churn_Rate=("_churn_bin", lambda s: round(float(s.mean()) * 100, 1) if len(s) else 0.0), Customers=("_churn_bin", "count"))
            .reset_index()
        )
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=grouped["Tenure Cohort"].astype(str),
                y=grouped["Customers"],
                name="Customers",
                marker_color="rgba(37, 99, 235, 0.28)",
                yaxis="y2",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=grouped["Tenure Cohort"].astype(str),
                y=grouped["Churn_Rate"],
                name="Churn Rate (%)",
                mode="lines+markers+text",
                text=[f"{v:.1f}%" for v in grouped["Churn_Rate"]],
                textposition="top center",
                line=dict(color=RED_DANGER, width=3),
                marker=dict(size=8, color=RED_DANGER),
            )
        )
        fig = _apply_plotly_theme(fig, theme, "Churn Rate Trend Across Tenure Cohorts", height=370)
        fig.update_layout(
            yaxis=dict(title="Churn Rate (%)", range=[0, max(grouped["Churn_Rate"].max() * 1.25, 10)]),
            yaxis2=dict(title="Customer Count", overlaying="y", side="right", showgrid=False),
        )
        return fig

    # Fallback by first categorical column
    cat_cols = [c for c in work.columns if c not in ("Churn", "_churn_bin") and not pd.api.types.is_numeric_dtype(work[c])]
    col = cat_cols[0] if cat_cols else "Churn"
    grouped = work.groupby(col)["_churn_bin"].mean().mul(100).round(1).reset_index()
    fig = px.bar(grouped, x=col, y="_churn_bin", text_auto=True, color_discrete_sequence=[RED_DANGER])
    fig.update_yaxes(title="Churn Rate (%)")
    return _apply_plotly_theme(fig, theme, f"Churn Rate by {col}", height=370)


def plot_revenue_distribution(df: pd.DataFrame, theme: str = "light") -> go.Figure:
    """Plot MonthlyCharges distribution segmented by Churn status."""
    if "MonthlyCharges" not in df.columns:
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        if not num_cols:
            fig = go.Figure()
            fig.add_annotation(text="No numeric charge columns available", showarrow=False)
            return _apply_plotly_theme(fig, theme, "Revenue Distribution", height=370)
        col = num_cols[0]
        fig = px.histogram(df, x=col, nbins=30, color_discrete_sequence=[BLUE_ACCENT])
        return _apply_plotly_theme(fig, theme, f"Distribution of {col}", height=370)

    work = df.copy()
    work["MonthlyCharges"] = pd.to_numeric(work["MonthlyCharges"], errors="coerce")
    work = work.dropna(subset=["MonthlyCharges"])

    if "Churn" in work.columns:
        fig = px.histogram(
            work,
            x="MonthlyCharges",
            color="Churn",
            nbins=32,
            barmode="overlay",
            opacity=0.72,
            color_discrete_map={"No": BLUE_ACCENT, "Yes": RED_DANGER, 0: BLUE_ACCENT, 1: RED_DANGER},
        )
        fig.update_xaxes(title="Monthly Charges ($)")
        fig.update_yaxes(title="Customer Count")
        return _apply_plotly_theme(fig, theme, "Monthly Revenue Distribution by Churn Status", height=370)

    fig = px.histogram(work, x="MonthlyCharges", nbins=32, color_discrete_sequence=[BLUE_ACCENT])
    return _apply_plotly_theme(fig, theme, "Monthly Revenue Distribution", height=370)


def plot_contract_churn_bar(contract_df: pd.DataFrame, theme: str = "light") -> go.Figure:
    """Plot churn rate and customer volume by Contract Type."""
    if contract_df.empty:
        return _apply_plotly_theme(go.Figure(), theme, "Contract Churn Overview", height=360)

    y_col = "Observed Churn Rate (%)" if contract_df["Observed Churn Rate (%)"].notna().any() else "Customers"
    fig = px.bar(
        contract_df,
        x="Contract Type",
        y=y_col,
        color="Contract Type",
        text_auto=True,
        color_discrete_sequence=[RED_DANGER, AMBER_WARN, TEAL_SUCCESS],
    )
    fig.update_layout(showlegend=False)
    return _apply_plotly_theme(fig, theme, f"{y_col} by Contract Type", height=360)


def plot_segment_scatter(
    merged_seg_df: pd.DataFrame,
    x_col: str,
    y_col: str,
    theme: str = "light",
    title: str = "Customer Segments",
) -> go.Figure:
    """Interactive Plotly scatter plot of customer segments."""
    sample = merged_seg_df if len(merged_seg_df) <= 3500 else merged_seg_df.sample(3500, random_state=42)
    hover_cols = [c for c in ["customerID", "customer_id", "tenure", "MonthlyCharges", "TotalCharges", "Churn"] if c in sample.columns]

    fig = px.scatter(
        sample,
        x=x_col,
        y=y_col,
        color="segment_name",
        color_discrete_map=SEGMENT_COLORS,
        hover_data=hover_cols,
        opacity=0.78,
    )
    fig.update_traces(marker=dict(size=7))
    return _apply_plotly_theme(fig, theme, title, height=460)


def plot_elbow_silhouette_matplotlib(metrics_df: pd.DataFrame, theme: str = "light") -> plt.Figure:
    """Render side-by-side Elbow (Inertia) and Silhouette plots using Matplotlib/Seaborn."""
    dark = theme == "dark"
    bg = "#0F172A" if dark else "#FFFFFF"
    fg = "#E2E8F0" if dark else "#0F172A"
    grid_c = "#334155" if dark else "#E2E8F0"

    sns.set_style("whitegrid" if not dark else "darkgrid")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), facecolor=bg)

    for ax in axes:
        ax.set_facecolor(bg)
        ax.tick_params(colors=fg)
        ax.xaxis.label.set_color(fg)
        ax.yaxis.label.set_color(fg)
        ax.title.set_color(fg)
        ax.grid(color=grid_c, linestyle="--", linewidth=0.6, alpha=0.7)
        for spine in ax.spines.values():
            spine.set_edgecolor(grid_c)

    axes[0].plot(metrics_df["k"], metrics_df["inertia"], marker="o", color=BLUE_ACCENT, linewidth=2.2)
    axes[0].set_title("Elbow Method (Inertia)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia")

    axes[1].plot(metrics_df["k"], metrics_df["silhouette"], marker="s", color=TEAL_SUCCESS, linewidth=2.2)
    axes[1].set_title("Silhouette Score (Higher is Better)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")

    fig.tight_layout()
    return fig


def plot_model_comparison(eval_df: pd.DataFrame, theme: str = "light") -> go.Figure:
    """Grouped bar chart comparing Accuracy, Precision, Recall, F1, and ROC-AUC across models."""
    melted = eval_df.melt(
        id_vars=["model_name"],
        value_vars=["accuracy", "precision", "recall", "f1_score", "roc_auc"],
        var_name="Metric",
        value_name="Score",
    )
    label_map = {
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1_score": "F1-Score",
        "roc_auc": "ROC-AUC",
    }
    melted["Metric"] = melted["Metric"].map(label_map)
    fig = px.bar(
        melted,
        x="Metric",
        y="Score",
        color="model_name",
        barmode="group",
        text_auto=".3f",
        color_discrete_sequence=[NAVY_PRIMARY, BLUE_ACCENT, TEAL_SUCCESS],
    )
    fig.update_yaxes(range=[0, 1.08])
    return _apply_plotly_theme(fig, theme, "Model Performance Comparison (Test Set)", height=400)


def plot_roc_curves(roc_curves: Dict[str, Dict[str, List[float]]], evaluations: List[Dict[str, Any]], theme: str = "light") -> go.Figure:
    """Interactive ROC curve comparison across all trained classifiers."""
    auc_map = {e["model_name"]: e["roc_auc"] for e in evaluations}
    colors = [NAVY_PRIMARY, BLUE_ACCENT, TEAL_SUCCESS]
    fig = go.Figure()
    for idx, (name, coords) in enumerate(roc_curves.items()):
        fig.add_trace(
            go.Scatter(
                x=coords["fpr"],
                y=coords["tpr"],
                mode="lines",
                name=f"{name} (AUC = {auc_map.get(name, 0):.3f})",
                line=dict(color=colors[idx % len(colors)], width=2.5),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline",
            line=dict(color=SLATE_MUTED, dash="dash", width=1.5),
        )
    )
    fig.update_xaxes(title="False Positive Rate")
    fig.update_yaxes(title="True Positive Rate")
    return _apply_plotly_theme(fig, theme, "ROC Curves Across Classifiers", height=400)


def plot_confusion_matrix_seaborn(cm: List[List[int]], model_name: str, theme: str = "light") -> plt.Figure:
    """Render a clean Confusion Matrix heatmap with Seaborn/Matplotlib."""
    dark = theme == "dark"
    bg = "#0F172A" if dark else "#FFFFFF"
    fg = "#E2E8F0" if dark else "#0F172A"

    fig, ax = plt.subplots(figsize=(4.6, 3.8), facecolor=bg)
    ax.set_facecolor(bg)
    cm_arr = np.asarray(cm)
    sns.heatmap(
        cm_arr,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Pred: No", "Pred: Yes"],
        yticklabels=["Actual: No", "Actual: Yes"],
        annot_kws={"size": 12, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {model_name}", color=fg, fontsize=11, fontweight="bold", pad=10)
    ax.tick_params(colors=fg)
    fig.tight_layout()
    return fig


def plot_feature_importance(fi_df: pd.DataFrame, model_name: str, theme: str = "light") -> go.Figure:
    """Horizontal bar chart of top predictive features."""
    if fi_df.empty:
        return _apply_plotly_theme(go.Figure(), theme, f"Top Features — {model_name}", height=380)

    ordered = fi_df.sort_values("importance", ascending=True)
    fig = px.bar(
        ordered,
        x="importance",
        y="feature",
        orientation="h",
        color_discrete_sequence=[BLUE_ACCENT],
        text_auto=".3f",
    )
    fig.update_xaxes(title="Normalized Relative Importance")
    fig.update_yaxes(title="")
    return _apply_plotly_theme(fig, theme, f"Top Predictive Drivers — {model_name}", height=410)


def plot_segment_revenue_and_churn(seg_summary: pd.DataFrame, theme: str = "light") -> go.Figure:
    """Dual chart comparing segment monthly revenue share vs observed churn rate."""
    if seg_summary.empty:
        return _apply_plotly_theme(go.Figure(), theme, "Segment Revenue & Churn", height=380)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=seg_summary["Segment"],
            y=seg_summary["Monthly Revenue ($)"],
            name="Monthly Revenue ($)",
            marker_color=BLUE_ACCENT,
        )
    )
    if seg_summary["Churn Rate (%)"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=seg_summary["Segment"],
                y=seg_summary["Churn Rate (%)"],
                name="Observed Churn Rate (%)",
                yaxis="y2",
                mode="lines+markers+text",
                text=[f"{v:.1f}%" for v in seg_summary["Churn Rate (%)"]],
                textposition="top center",
                line=dict(color=RED_DANGER, width=3),
                marker=dict(size=9, color=RED_DANGER),
            )
        )
    fig = _apply_plotly_theme(fig, theme, "Monthly Revenue Contribution vs. Churn Rate by Segment", height=390)
    fig.update_layout(
        yaxis=dict(title="Monthly Revenue ($)"),
        yaxis2=dict(title="Churn Rate (%)", overlaying="y", side="right", showgrid=False),
    )
    return fig
