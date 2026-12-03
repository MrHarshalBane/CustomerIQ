"""Dynamic KPI calculations and transparent rule-based business insights for CustomerIQ."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from utils.preprocessing import (
    churn_series_to_binary,
    coerce_numeric_columns,
    detect_churn_column,
    detect_id_column,
)


def merge_customer_intelligence(
    df: pd.DataFrame,
    segments_df: Optional[pd.DataFrame] = None,
    predictions_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Combine base customer records with segment assignments and ML churn predictions."""
    work = coerce_numeric_columns(df.copy())
    id_col = detect_id_column(work) or "customerID"
    if id_col not in work.columns:
        work["customerID"] = [f"CUST-{i+1:05d}" for i in range(len(work))]
        id_col = "customerID"

    work["_join_id"] = work[id_col].astype(str)

    if segments_df is not None and not segments_df.empty:
        seg_clean = segments_df[["customer_id", "cluster_id", "segment_name"]].drop_duplicates("customer_id")
        work = work.merge(seg_clean, left_on="_join_id", right_on="customer_id", how="left")
        work.drop(columns=[c for c in ["customer_id"] if c in work.columns], inplace=True)

    if predictions_df is not None and not predictions_df.empty:
        pred_clean = predictions_df[
            ["customer_id", "churn_probability", "predicted_churn", "risk_category", "model_name"]
        ].drop_duplicates("customer_id")
        work = work.merge(pred_clean, left_on="_join_id", right_on="customer_id", how="left")
        work.drop(columns=[c for c in ["customer_id"] if c in work.columns], inplace=True)

    work.drop(columns=["_join_id"], inplace=True)
    return work


def compute_dashboard_kpis(
    df: pd.DataFrame,
    segments_df: Optional[pd.DataFrame] = None,
    predictions_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Calculate all Dashboard KPIs dynamically from the active dataset, segments, and predictions."""
    work = coerce_numeric_columns(df.copy())
    total_customers = int(len(work))

    churn_col = detect_churn_column(work)
    if churn_col is not None:
        churn_bin = churn_series_to_binary(work[churn_col])
        total_churned = int(churn_bin.fillna(0).sum())
        active_customers = int((churn_bin == 0).sum())
        churn_rate = round(float(total_churned) / max(total_customers, 1) * 100, 2)
    else:
        total_churned = 0
        active_customers = total_customers
        churn_rate = 0.0

    # High-risk customers: from ML predictions if available, otherwise transparent heuristic fallback
    if predictions_df is not None and not predictions_df.empty and "risk_category" in predictions_df.columns:
        high_risk_count = int((predictions_df["risk_category"] == "High").sum())
        high_risk_source = "ML Prediction"
    else:
        # Transparent rule-based fallback before model training:
        # Month-to-month + short tenure (<= 12m) among active/all customers
        if "Contract" in work.columns and "tenure" in work.columns:
            t_num = pd.to_numeric(work["tenure"], errors="coerce").fillna(999)
            mask = (work["Contract"].astype(str).str.contains("Month", case=False, na=False)) & (t_num <= 12)
            high_risk_count = int(mask.sum())
            high_risk_source = "Rule Heuristic (Train ML for score)"
        else:
            high_risk_count = 0
            high_risk_source = "Model Not Trained"

    if segments_df is not None and not segments_df.empty and "segment_name" in segments_df.columns:
        num_segments = int(segments_df["segment_name"].nunique())
    else:
        num_segments = 0

    monthly_revenue = (
        round(float(pd.to_numeric(work["MonthlyCharges"], errors="coerce").fillna(0).sum()), 2)
        if "MonthlyCharges" in work.columns
        else 0.0
    )
    avg_monthly_charge = (
        round(float(pd.to_numeric(work["MonthlyCharges"], errors="coerce").mean()), 2)
        if "MonthlyCharges" in work.columns
        else 0.0
    )

    return {
        "total_customers": total_customers,
        "total_churned": total_churned,
        "churn_rate_pct": churn_rate,
        "active_customers": active_customers,
        "high_risk_customers": high_risk_count,
        "high_risk_source": high_risk_source,
        "num_segments": num_segments,
        "monthly_revenue": monthly_revenue,
        "avg_monthly_charge": avg_monthly_charge,
        "has_churn_col": churn_col is not None,
    }


def generate_business_insights(
    df: pd.DataFrame,
    segments_df: Optional[pd.DataFrame] = None,
    predictions_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Compute segment, contract, pricing, and engagement analytics plus rule-based recommendations.

    Uses statistical associations and transparent heuristics; explicitly avoids presenting
    observational correlations as proven causal mechanisms.
    """
    merged = merge_customer_intelligence(df, segments_df, predictions_df)
    churn_col = detect_churn_column(merged)
    if churn_col is not None:
        merged["_churn_bin"] = churn_series_to_binary(merged[churn_col])
    else:
        merged["_churn_bin"] = np.nan

    results: Dict[str, Any] = {
        "segment_summary": pd.DataFrame(),
        "contract_summary": pd.DataFrame(),
        "charge_tier_summary": pd.DataFrame(),
        "high_value_at_risk": pd.DataFrame(),
        "declining_engagement": pd.DataFrame(),
        "recommendations": [],
        "metrics": {},
    }

    total_monthly_rev = (
        float(pd.to_numeric(merged["MonthlyCharges"], errors="coerce").fillna(0).sum())
        if "MonthlyCharges" in merged.columns
        else 0.0
    )

    # 1. Segment analysis
    if "segment_name" in merged.columns and merged["segment_name"].notna().any():
        seg_rows = []
        for seg, grp in merged.groupby("segment_name"):
            m_rev = float(pd.to_numeric(grp["MonthlyCharges"], errors="coerce").fillna(0).sum()) if "MonthlyCharges" in grp.columns else 0.0
            t_rev = float(pd.to_numeric(grp["TotalCharges"], errors="coerce").fillna(0).sum()) if "TotalCharges" in grp.columns else 0.0
            c_rate = round(float(grp["_churn_bin"].mean()) * 100, 2) if grp["_churn_bin"].notna().any() else None
            avg_prob = round(float(grp["churn_probability"].mean()) * 100, 2) if "churn_probability" in grp.columns and grp["churn_probability"].notna().any() else None
            seg_rows.append(
                {
                    "Segment": seg,
                    "Customers": int(len(grp)),
                    "Churn Rate (%)": c_rate,
                    "Avg Predicted Risk (%)": avg_prob,
                    "Monthly Revenue ($)": round(m_rev, 2),
                    "Revenue Share (%)": round(m_rev / max(total_monthly_rev, 1e-6) * 100, 2),
                    "Total Historical Revenue ($)": round(t_rev, 2),
                }
            )
        seg_summary = pd.DataFrame(seg_rows).sort_values("Monthly Revenue ($)", ascending=False).reset_index(drop=True)
        results["segment_summary"] = seg_summary

    # 2. Contract type associations
    if "Contract" in merged.columns:
        con_rows = []
        for contract_type, grp in merged.groupby("Contract"):
            c_rate = round(float(grp["_churn_bin"].mean()) * 100, 2) if grp["_churn_bin"].notna().any() else None
            m_rev = float(pd.to_numeric(grp["MonthlyCharges"], errors="coerce").fillna(0).sum()) if "MonthlyCharges" in grp.columns else 0.0
            con_rows.append(
                {
                    "Contract Type": contract_type,
                    "Customers": int(len(grp)),
                    "Customer Share (%)": round(len(grp) / max(len(merged), 1) * 100, 2),
                    "Observed Churn Rate (%)": c_rate,
                    "Monthly Revenue ($)": round(m_rev, 2),
                }
            )
        results["contract_summary"] = pd.DataFrame(con_rows).sort_values(
            by="Observed Churn Rate (%)" if merged["_churn_bin"].notna().any() else "Customers",
            ascending=False,
        ).reset_index(drop=True)

    # 3. Monthly charge tiers
    if "MonthlyCharges" in merged.columns:
        mc = pd.to_numeric(merged["MonthlyCharges"], errors="coerce")
        try:
            tiers = pd.qcut(mc, q=4, labels=["Q1 (Lowest)", "Q2 (Moderate)", "Q3 (Upper-Mid)", "Q4 (Highest)"], duplicates="drop")
            merged["_charge_tier"] = tiers
            tier_rows = []
            for tier, grp in merged.groupby("_charge_tier", observed=False):
                c_rate = round(float(grp["_churn_bin"].mean()) * 100, 2) if grp["_churn_bin"].notna().any() else None
                tier_rows.append(
                    {
                        "Monthly Charge Tier": str(tier),
                        "Customers": int(len(grp)),
                        "Avg Monthly Charge ($)": round(float(pd.to_numeric(grp["MonthlyCharges"], errors="coerce").mean()), 2),
                        "Observed Churn Rate (%)": c_rate,
                    }
                )
            results["charge_tier_summary"] = pd.DataFrame(tier_rows)
        except Exception:
            pass

    # 4. High-value customers at risk
    id_col = detect_id_column(merged) or "customerID"
    if "MonthlyCharges" in merged.columns:
        mc_q75 = float(pd.to_numeric(merged["MonthlyCharges"], errors="coerce").quantile(0.75))
        high_val_mask = pd.to_numeric(merged["MonthlyCharges"], errors="coerce") >= mc_q75
        if "segment_name" in merged.columns:
            high_val_mask = high_val_mask | (merged["segment_name"] == "High Value Customers")

        if "risk_category" in merged.columns and merged["risk_category"].notna().any():
            risk_mask = merged["risk_category"].isin(["High", "Medium"])
        elif "Contract" in merged.columns and "tenure" in merged.columns:
            risk_mask = merged["Contract"].astype(str).str.contains("Month", case=False, na=False) & (
                pd.to_numeric(merged["tenure"], errors="coerce").fillna(999) <= 24
            )
        else:
            risk_mask = pd.Series(False, index=merged.index)

        # Focus on active customers if churn column exists
        active_mask = (merged["_churn_bin"] == 0) if merged["_churn_bin"].notna().any() else pd.Series(True, index=merged.index)
        hv_risk = merged[high_val_mask & risk_mask & active_mask].copy()
        display_cols = [
            c
            for c in [
                id_col,
                "segment_name",
                "Contract",
                "tenure",
                "MonthlyCharges",
                "TotalCharges",
                "churn_probability",
                "risk_category",
            ]
            if c in hv_risk.columns
        ]
        if not hv_risk.empty:
            sort_col = "churn_probability" if "churn_probability" in hv_risk.columns else "MonthlyCharges"
            hv_risk = hv_risk[display_cols].sort_values(sort_col, ascending=False)
        results["high_value_at_risk"] = hv_risk

    # 5. Declining / low engagement cohort heuristic:
    # Active customers with short-to-mid tenure, low add-on service adoption (<=1 add-on), and month-to-month billing
    addon_cols = [
        c
        for c in ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
        if c in merged.columns
    ]
    if addon_cols:
        addon_count = sum((merged[c].astype(str) == "Yes").astype(int) for c in addon_cols)
        merged["_addon_count"] = addon_count
        active_mask = (merged["_churn_bin"] == 0) if merged["_churn_bin"].notna().any() else pd.Series(True, index=merged.index)
        tenure_vals = pd.to_numeric(merged["tenure"], errors="coerce").fillna(0) if "tenure" in merged.columns else pd.Series(0, index=merged.index)
        low_eng = merged[active_mask & (merged["_addon_count"] <= 1) & (tenure_vals <= 18)].copy()
        eng_cols = [
            c
            for c in [id_col, "segment_name", "tenure", "Contract", "MonthlyCharges", "_addon_count", "risk_category"]
            if c in low_eng.columns
        ]
        results["declining_engagement"] = low_eng[eng_cols].rename(columns={"_addon_count": "Active Add-ons"})

    # 6. Rule-based business recommendations (strictly non-causal framing)
    recommendations: List[Dict[str, str]] = []

    if not results["segment_summary"].empty and results["segment_summary"]["Churn Rate (%)"].notna().any():
        top_churn_seg = results["segment_summary"].sort_values("Churn Rate (%)", ascending=False).iloc[0]
        recommendations.append(
            {
                "priority": "High",
                "category": "Segment Retention Focus",
                "finding": (
                    f"'{top_churn_seg['Segment']}' shows the highest observed churn rate at "
                    f"{top_churn_seg['Churn Rate (%)']:.1f}% ({int(top_churn_seg['Customers']):,} customers, "
                    f"${top_churn_seg['Monthly Revenue ($)']:,.0f}/mo revenue)."
                ),
                "recommendation": (
                    "Prioritize targeted retention outreach (e.g., proactive account check-ins or loyalty incentives) "
                    "for active members in this segment, especially those flagged as High Risk by the predictive model."
                ),
            }
        )

    if not results["contract_summary"].empty and results["contract_summary"]["Observed Churn Rate (%)"].notna().any():
        top_con = results["contract_summary"].iloc[0]
        low_con = results["contract_summary"].iloc[-1]
        recommendations.append(
            {
                "priority": "High",
                "category": "Contract Migration Opportunity",
                "finding": (
                    f"'{top_con['Contract Type']}' contracts are associated with a {top_con['Observed Churn Rate (%)']:.1f}% "
                    f"churn rate compared with {low_con['Observed Churn Rate (%)']:.1f}% for '{low_con['Contract Type']}' contracts "
                    "(observational association, not proven causation)."
                ),
                "recommendation": (
                    "Test structured incentives—such as discounted annual/two-year upgrade offers or bundled security/support "
                    "add-ons—to evaluate whether contract migration improves retention among month-to-month subscribers."
                ),
            }
        )

    hv_count = len(results["high_value_at_risk"])
    if hv_count > 0:
        hv_mrr = (
            float(pd.to_numeric(results["high_value_at_risk"]["MonthlyCharges"], errors="coerce").sum())
            if "MonthlyCharges" in results["high_value_at_risk"].columns
            else 0.0
        )
        recommendations.append(
            {
                "priority": "High",
                "category": "High-Value Revenue Protection",
                "finding": (
                    f"Identified {hv_count:,} active high-value customers currently classified as Medium or High churn risk, "
                    f"representing ${hv_mrr:,.2f}/month in recurring revenue exposure."
                ),
                "recommendation": (
                    "Route these accounts to dedicated customer success workflows with personalized billing reviews "
                    "and priority technical support."
                ),
            }
        )

    if not results["charge_tier_summary"].empty and results["charge_tier_summary"]["Observed Churn Rate (%)"].notna().any():
        top_tier = results["charge_tier_summary"].sort_values("Observed Churn Rate (%)", ascending=False).iloc[0]
        recommendations.append(
            {
                "priority": "Medium",
                "category": "Pricing & Value Alignment",
                "finding": (
                    f"Customers in the '{top_tier['Monthly Charge Tier']}' tier (avg ${top_tier['Avg Monthly Charge ($)']:.2f}/mo) "
                    f"exhibit the highest observed churn rate ({top_tier['Observed Churn Rate (%)']:.1f}%)."
                ),
                "recommendation": (
                    "Audit perceived value for upper-tier plans (for example, Fiber Optic bundles lacking Tech Support or "
                    "Online Security) and consider value-added perks rather than blanket price cuts."
                ),
            }
        )

    eng_count = len(results["declining_engagement"])
    if eng_count > 0:
        recommendations.append(
            {
                "priority": "Medium",
                "category": "Onboarding & Service Adoption",
                "finding": (
                    f"{eng_count:,} active customers with tenure <= 18 months subscribe to 1 or fewer add-on services, "
                    "indicating shallow product adoption."
                ),
                "recommendation": (
                    "Run guided onboarding and trial campaigns for Online Security, Backup, or Tech Support during the first "
                    "90–180 days to deepen engagement."
                ),
            }
        )

    if not recommendations:
        recommendations.append(
            {
                "priority": "Info",
                "category": "Pipeline Readiness",
                "finding": "Run Customer Segmentation and Churn Prediction to unlock segment-level and risk-weighted recommendations.",
                "recommendation": "Use the sidebar modules to train clustering and classification models on your active dataset.",
            }
        )

    results["recommendations"] = recommendations
    results["metrics"] = {
        "total_monthly_revenue": round(total_monthly_rev, 2),
        "high_value_at_risk_count": int(hv_count),
        "high_value_at_risk_mrr": round(
            float(pd.to_numeric(results["high_value_at_risk"]["MonthlyCharges"], errors="coerce").sum())
            if not results["high_value_at_risk"].empty and "MonthlyCharges" in results["high_value_at_risk"].columns
            else 0.0,
            2,
        ),
        "low_engagement_count": int(eng_count),
    }
    return results
