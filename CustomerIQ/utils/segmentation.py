"""K-Means customer segmentation pipeline and dynamic segment naming for CustomerIQ."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from utils.preprocessing import churn_series_to_binary, detect_churn_column, detect_id_column

SEGMENTATION_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "segmentation_bundle.joblib"

SEGMENT_DESCRIPTIONS = {
    "High Value Customers": (
        "Customers with the highest overall revenue contribution, strong average monthly spend, "
        "and established tenure. Key focus: loyalty protection and VIP retention."
    ),
    "Regular Customers": (
        "Steady, mid-tier customers with moderate tenure and balanced spend. "
        "Key focus: cross-selling value-add services and multi-year contract migration."
    ),
    "At-Risk Customers": (
        "Customers exhibiting elevated churn risk indicators such as higher monthly charge sensitivity, "
        "shorter tenure, or higher historical churn concentration. Key focus: proactive retention offers."
    ),
    "Low Engagement Customers": (
        "Customers with lower overall spend, fewer subscribed services, or early-stage tenure. "
        "Key focus: onboarding guidance, engagement campaigns, and usage activation."
    ),
}


def compute_elbow_and_silhouette(
    df: pd.DataFrame,
    feature_cols: List[str],
    k_range: range = range(2, 8),
    random_state: int = 42,
) -> pd.DataFrame:
    """Evaluate inertia and silhouette scores across candidate cluster counts."""
    X = df[feature_cols].copy()
    prep = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    X_scaled = prep.fit_transform(X)

    # Subsample for silhouette computation on large datasets to keep UI snappy
    n_samples = X_scaled.shape[0]
    if n_samples > 3000:
        rng = np.random.default_rng(random_state)
        sample_idx = rng.choice(n_samples, size=3000, replace=False)
    else:
        sample_idx = np.arange(n_samples)

    records = []
    for k in k_range:
        if k >= n_samples:
            continue
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled[sample_idx], labels[sample_idx]))
        records.append({"k": int(k), "inertia": float(km.inertia_), "silhouette": round(sil, 4)})
    return pd.DataFrame(records)


def _assign_business_segment_names(
    cluster_stats: pd.DataFrame,
    feature_cols: List[str],
) -> Dict[int, str]:
    """Assign meaningful business segment names deterministically from actual cluster metrics.

    Never relies on raw cluster IDs; inspects standardized value, tenure/engagement,
    and observed churn rate (if available) to label clusters accurately.
    """
    stats = cluster_stats.copy()
    n_clusters = len(stats)

    def _norm(col_name: str) -> pd.Series:
        if col_name not in stats.columns:
            return pd.Series(0.5, index=stats.index)
        s = stats[col_name].astype(float)
        span = s.max() - s.min()
        if span == 0:
            return pd.Series(0.5, index=stats.index)
        return (s - s.min()) / span

    # Identify spend/value, tenure, and churn signals from available columns
    spend_cols = [c for c in feature_cols if any(k in c.lower() for k in ("total", "monthly", "revenue", "spend", "charge"))]
    tenure_cols = [c for c in feature_cols if "tenure" in c.lower()]

    if spend_cols:
        value_score = sum(_norm(c) for c in spend_cols) / len(spend_cols)
    else:
        value_score = sum(_norm(c) for c in feature_cols) / max(len(feature_cols), 1)

    tenure_score = sum(_norm(c) for c in tenure_cols) / len(tenure_cols) if tenure_cols else value_score
    churn_score = _norm("churn_rate") if "churn_rate" in stats.columns else (1.0 - tenure_score)

    stats["_value_score"] = value_score
    stats["_tenure_score"] = tenure_score
    stats["_risk_score"] = 0.65 * churn_score + 0.35 * (1.0 - tenure_score)

    assigned: Dict[int, str] = {}
    remaining = set(stats["cluster_id"].tolist())

    if n_clusters == 4:
        # 1. High Value Customers: highest combined value & tenure
        hv_idx = (stats["_value_score"] + 0.4 * stats["_tenure_score"]).idxmax()
        hv_cid = int(stats.loc[hv_idx, "cluster_id"])
        assigned[hv_cid] = "High Value Customers"
        remaining.remove(hv_cid)

        # 2. At-Risk Customers: among remaining, highest risk score (churn rate + short tenure)
        rem_df = stats[stats["cluster_id"].isin(remaining)]
        ar_idx = rem_df["_risk_score"].idxmax()
        ar_cid = int(rem_df.loc[ar_idx, "cluster_id"])
        assigned[ar_cid] = "At-Risk Customers"
        remaining.remove(ar_cid)

        # 3. Low Engagement Customers: among remaining 2, lower value/tenure score
        rem_df = stats[stats["cluster_id"].isin(remaining)]
        le_idx = (rem_df["_value_score"] + rem_df["_tenure_score"]).idxmin()
        le_cid = int(rem_df.loc[le_idx, "cluster_id"])
        assigned[le_cid] = "Low Engagement Customers"
        remaining.remove(le_cid)

        # 4. Regular Customers: the remaining balanced cluster
        for cid in remaining:
            assigned[int(cid)] = "Regular Customers"
        return assigned

    # General deterministic naming for k != 4
    ordered = stats.sort_values(by=["_value_score", "_tenure_score"], ascending=[False, False]).reset_index(drop=True)
    if n_clusters == 2:
        assigned[int(ordered.loc[0, "cluster_id"])] = "High Value Customers"
        assigned[int(ordered.loc[1, "cluster_id"])] = "At-Risk Customers" if ordered.loc[1, "_risk_score"] >= ordered.loc[0, "_risk_score"] else "Low Engagement Customers"
        return assigned

    if n_clusters == 3:
        assigned[int(ordered.loc[0, "cluster_id"])] = "High Value Customers"
        rem = ordered.iloc[1:]
        ar_cid = int(rem.loc[rem["_risk_score"].idxmax(), "cluster_id"])
        assigned[ar_cid] = "At-Risk Customers"
        for cid in rem["cluster_id"]:
            if int(cid) not in assigned:
                assigned[int(cid)] = "Low Engagement Customers"
        return assigned

    # For k >= 5: label top, riskiest, lowest, regular, and numbered tiers
    hv_cid = int(ordered.loc[0, "cluster_id"])
    assigned[hv_cid] = "High Value Customers"
    rem = stats[stats["cluster_id"] != hv_cid]
    ar_cid = int(rem.loc[rem["_risk_score"].idxmax(), "cluster_id"])
    assigned[ar_cid] = "At-Risk Customers"
    rem2 = rem[rem["cluster_id"] != ar_cid]
    le_cid = int(rem2.loc[(rem2["_value_score"] + rem2["_tenure_score"]).idxmin(), "cluster_id"])
    assigned[le_cid] = "Low Engagement Customers"

    other_idx = 1
    for cid in ordered["cluster_id"]:
        cid_int = int(cid)
        if cid_int not in assigned:
            if other_idx == 1:
                assigned[cid_int] = "Regular Customers"
            else:
                assigned[cid_int] = f"Growth / Niche Segment {other_idx - 1}"
            other_idx += 1
    return assigned


def get_segment_description(segment_name: str) -> str:
    """Return business description for a segment name."""
    if segment_name in SEGMENT_DESCRIPTIONS:
        return SEGMENT_DESCRIPTIONS[segment_name]
    return (
        "Distinct behavioral customer cohort derived from clustering attributes. "
        "Review cluster mean metrics to tailor targeted engagement and pricing strategies."
    )


def train_segmentation_model(
    df: pd.DataFrame,
    feature_cols: List[str],
    n_clusters: int = 4,
    random_state: int = 42,
    save_path: Path = SEGMENTATION_MODEL_PATH,
) -> Dict[str, Any]:
    """Train K-Means clustering pipeline, name segments dynamically, and persist with Joblib."""
    if len(feature_cols) < 2:
        raise ValueError("Select at least 2 numerical features for customer segmentation.")

    id_col = detect_id_column(df) or "customerID"
    churn_col = detect_churn_column(df)

    X = df[feature_cols].copy()
    prep = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    X_scaled = prep.fit_transform(X)

    kmeans = KMeans(n_clusters=int(n_clusters), random_state=random_state, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)

    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(X_scaled)
    explained_var = [round(float(v) * 100, 1) for v in pca.explained_variance_ratio_]

    # Build cluster summary profile
    work_df = df.copy()
    work_df["_cluster_id"] = clusters
    if churn_col is not None:
        work_df["_churn_bin"] = churn_series_to_binary(work_df[churn_col])

    profile_rows = []
    for cid in sorted(work_df["_cluster_id"].unique()):
        sub = work_df[work_df["_cluster_id"] == cid]
        row: Dict[str, Any] = {
            "cluster_id": int(cid),
            "customer_count": int(len(sub)),
            "share_pct": round(float(len(sub)) / max(len(work_df), 1) * 100, 2),
        }
        for col in feature_cols:
            row[col] = round(float(pd.to_numeric(sub[col], errors="coerce").mean()), 2)
        if "_churn_bin" in sub.columns and sub["_churn_bin"].notna().any():
            row["churn_rate"] = round(float(sub["_churn_bin"].mean()) * 100, 2)
        profile_rows.append(row)

    cluster_stats = pd.DataFrame(profile_rows)
    segment_map = _assign_business_segment_names(cluster_stats, feature_cols)

    cluster_stats["segment_name"] = cluster_stats["cluster_id"].map(segment_map)
    cluster_stats["description"] = cluster_stats["segment_name"].map(get_segment_description)

    # Customer-level segment output
    seg_assignments = pd.DataFrame(
        {
            "customer_id": df[id_col].astype(str) if id_col in df.columns else [f"CUST-{i+1:05d}" for i in range(len(df))],
            "cluster_id": clusters.astype(int),
            "segment_name": [segment_map[int(c)] for c in clusters],
            "pca_x": np.round(coords[:, 0], 4),
            "pca_y": np.round(coords[:, 1], 4),
        }
    )

    sil_n = min(3000, len(X_scaled))
    rng = np.random.default_rng(random_state)
    s_idx = rng.choice(len(X_scaled), size=sil_n, replace=False) if len(X_scaled) > sil_n else np.arange(len(X_scaled))
    sil_score = round(float(silhouette_score(X_scaled[s_idx], clusters[s_idx])), 4)

    bundle = {
        "preprocessor": prep,
        "kmeans": kmeans,
        "pca": pca,
        "pca_explained_variance": explained_var,
        "feature_cols": list(feature_cols),
        "n_clusters": int(n_clusters),
        "segment_map": segment_map,
        "cluster_profiles": cluster_stats,
        "silhouette_score": sil_score,
        "inertia": round(float(kmeans.inertia_), 2),
    }

    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, save_path)

    return {
        "bundle": bundle,
        "assignments": seg_assignments,
        "profiles": cluster_stats,
    }


def load_segmentation_bundle(save_path: Path = SEGMENTATION_MODEL_PATH) -> Optional[Dict[str, Any]]:
    """Load persisted segmentation model bundle if it exists."""
    if not save_path.exists():
        return None
    try:
        return joblib.load(save_path)
    except Exception:
        return None


def apply_segmentation_bundle(df: pd.DataFrame, bundle: Dict[str, Any]) -> Optional[pd.DataFrame]:
    """Score a DataFrame using an existing persisted segmentation bundle."""
    feature_cols = bundle.get("feature_cols", [])
    if not all(c in df.columns for c in feature_cols):
        return None

    id_col = detect_id_column(df) or "customerID"
    X_scaled = bundle["preprocessor"].transform(df[feature_cols])
    clusters = bundle["kmeans"].predict(X_scaled)
    coords = bundle["pca"].transform(X_scaled)
    segment_map = bundle["segment_map"]

    return pd.DataFrame(
        {
            "customer_id": df[id_col].astype(str) if id_col in df.columns else [f"CUST-{i+1:05d}" for i in range(len(df))],
            "cluster_id": clusters.astype(int),
            "segment_name": [segment_map.get(int(c), f"Segment {c}") for c in clusters],
            "pca_x": np.round(coords[:, 0], 4),
            "pca_y": np.round(coords[:, 1], 4),
        }
    )
