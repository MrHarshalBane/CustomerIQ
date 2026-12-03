"""Supervised churn prediction pipeline, model comparison, and Joblib persistence."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from utils.preprocessing import (
    churn_series_to_binary,
    coerce_numeric_columns,
    detect_churn_column,
    detect_id_column,
)

CHURN_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "churn_bundle.joblib"

# Columns that must NEVER enter feature matrix X to prevent data leakage
LEAKAGE_COLUMN_TOKENS = {
    "customerid",
    "customer_id",
    "cust_id",
    "id",
    "churn",
    "is_churn",
    "churned",
    "churn_probability",
    "predicted_churn",
    "risk_category",
    "segment_name",
    "cluster_id",
    "pca_x",
    "pca_y",
}


def assign_risk_category(prob: float, high_thresh: float = 0.65, medium_thresh: float = 0.35) -> str:
    """Categorize churn probability into Low, Medium, or High risk."""
    if prob >= high_thresh:
        return "High"
    if prob >= medium_thresh:
        return "Medium"
    return "Low"


def _build_feature_matrix(
    df: pd.DataFrame,
    churn_col: str,
    id_col: Optional[str],
) -> Tuple[pd.DataFrame, pd.Series, List[str], List[str], List[str]]:
    """Prepare clean feature matrix X and binary target y while preventing data leakage."""
    work = coerce_numeric_columns(df.copy())
    y_raw = churn_series_to_binary(work[churn_col])
    valid_mask = y_raw.notna()
    work = work.loc[valid_mask].reset_index(drop=True)
    y = y_raw.loc[valid_mask].astype(int).reset_index(drop=True)

    excluded = []
    feature_cols = []
    for col in work.columns:
        low = str(col).strip().lower()
        if col == churn_col or (id_col and col == id_col) or low in LEAKAGE_COLUMN_TOKENS:
            excluded.append(col)
        else:
            feature_cols.append(col)

    X = work[feature_cols].copy()

    # Separate numerical vs categorical features
    num_cols: List[str] = []
    cat_cols: List[str] = []
    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]) and not pd.api.types.is_bool_dtype(X[col]):
            num_cols.append(col)
        else:
            X[col] = X[col].astype(str)
            cat_cols.append(col)

    return X, y, num_cols, cat_cols, excluded


def _build_preprocessor(num_cols: List[str], cat_cols: List[str]) -> ColumnTransformer:
    """Create a reusable ColumnTransformer with identical preprocessing for train & inference."""
    transformers = []
    if num_cols:
        num_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, num_cols))
    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def _extract_feature_importances(
    pipeline: Pipeline,
    model_name: str,
) -> pd.DataFrame:
    """Extract normalized feature importances or absolute coefficients from a fitted pipeline."""
    prep: ColumnTransformer = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]

    try:
        feature_names = list(prep.get_feature_names_out())
    except Exception:
        return pd.DataFrame(columns=["feature", "importance"])

    clean_names = [fn.replace("num__", "").replace("cat__", "") for fn in feature_names]

    if hasattr(clf, "feature_importances_"):
        importances = np.asarray(clf.feature_importances_, dtype=float)
    elif hasattr(clf, "coef_"):
        importances = np.abs(np.asarray(clf.coef_, dtype=float).ravel())
    else:
        return pd.DataFrame(columns=["feature", "importance"])

    if importances.sum() > 0:
        importances = importances / importances.sum()

    fi_df = (
        pd.DataFrame({"feature": clean_names, "importance": np.round(importances, 4)})
        .sort_values("importance", ascending=False)
        .head(15)
        .reset_index(drop=True)
    )
    fi_df["model_name"] = model_name
    return fi_df


def train_and_evaluate_churn_models(
    df: pd.DataFrame,
    test_size: float = 0.20,
    selection_metric: str = "roc_auc",
    use_class_weight: bool = True,
    random_state: int = 42,
    high_risk_threshold: float = 0.65,
    medium_risk_threshold: float = 0.35,
    save_path: Path = CHURN_MODEL_PATH,
) -> Dict[str, Any]:
    """Train Logistic Regression, Decision Tree, and Random Forest with stratified split."""
    churn_col = detect_churn_column(df)
    if churn_col is None:
        raise ValueError(
            "No Churn target column detected. Ensure your dataset has a 'Churn' column with Yes/No or 1/0 values."
        )

    id_col = detect_id_column(df) or "customerID"
    X, y, num_cols, cat_cols, excluded_cols = _build_feature_matrix(df, churn_col, id_col)

    if len(X) < 30:
        raise ValueError("At least 30 valid labeled rows are required to train churn models.")
    if y.nunique() < 2:
        raise ValueError("The Churn target column must contain both positive (Yes/1) and negative (No/0) classes.")
    if not num_cols and not cat_cols:
        raise ValueError("No valid predictive features remain after excluding identifiers and target columns.")

    # Class imbalance analysis
    n_total = int(len(y))
    n_pos = int(y.sum())
    n_neg = n_total - n_pos
    pos_rate = round(float(n_pos) / n_total * 100, 2)
    class_balance = {
        "total_rows": n_total,
        "churn_positive": n_pos,
        "churn_negative": n_neg,
        "positive_rate_pct": pos_rate,
        "imbalance_ratio": round(float(n_neg) / max(n_pos, 1), 2),
        "is_imbalanced": pos_rate < 35.0 or pos_rate > 65.0,
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    cw = "balanced" if use_class_weight else None
    estimators = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight=cw,
            random_state=random_state,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=12,
            class_weight=cw,
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            class_weight=cw,
            random_state=random_state,
            n_jobs=1 if sys.platform == "emscripten" else -1,
        ),
    }

    evaluations: List[Dict[str, Any]] = []
    fitted_pipelines: Dict[str, Pipeline] = {}
    roc_curves: Dict[str, Dict[str, List[float]]] = {}
    feature_importances: Dict[str, pd.DataFrame] = {}

    for model_name, clf in estimators.items():
        preprocessor = _build_preprocessor(num_cols, cat_cols)
        pipe = Pipeline(
            [
                ("preprocessor", preprocessor),
                ("classifier", clf),
            ]
        )
        pipe.fit(X_train, y_train)
        fitted_pipelines[model_name] = pipe

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        cm = confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_curves[model_name] = {
            "fpr": [round(float(v), 4) for v in fpr],
            "tpr": [round(float(v), 4) for v in tpr],
        }

        ev = {
            "model_name": model_name,
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "confusion_matrix": cm,
        }
        evaluations.append(ev)
        feature_importances[model_name] = _extract_feature_importances(pipe, model_name)

    metric_key = selection_metric if selection_metric in {"roc_auc", "f1_score", "recall", "precision", "accuracy"} else "roc_auc"
    best_eval = max(evaluations, key=lambda item: item[metric_key])
    best_model_name = best_eval["model_name"]
    best_pipeline = fitted_pipelines[best_model_name]

    # Score full dataset using exact fitted pipeline
    full_predictions = score_customers_with_pipeline(
        df=df,
        pipeline=best_pipeline,
        feature_cols=list(X.columns),
        model_name=best_model_name,
        high_thresh=high_risk_threshold,
        medium_thresh=medium_risk_threshold,
    )

    bundle = {
        "best_model_name": best_model_name,
        "best_pipeline": best_pipeline,
        "all_pipelines": fitted_pipelines,
        "evaluations": evaluations,
        "roc_curves": roc_curves,
        "feature_importances": feature_importances,
        "feature_cols": list(X.columns),
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "excluded_cols": excluded_cols,
        "selection_metric": metric_key,
        "class_balance": class_balance,
        "test_size": test_size,
        "use_class_weight": use_class_weight,
        "high_risk_threshold": high_risk_threshold,
        "medium_risk_threshold": medium_risk_threshold,
    }

    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, save_path)

    return {
        "bundle": bundle,
        "predictions": full_predictions,
    }


def score_customers_with_pipeline(
    df: pd.DataFrame,
    pipeline: Pipeline,
    feature_cols: List[str],
    model_name: str,
    high_thresh: float = 0.65,
    medium_thresh: float = 0.35,
) -> pd.DataFrame:
    """Generate churn probabilities and risk labels using the exact saved preprocessing pipeline."""
    id_col = detect_id_column(df) or "customerID"
    work = coerce_numeric_columns(df.copy())

    for col in feature_cols:
        if col not in work.columns:
            work[col] = np.nan

    X_infer = work[feature_cols].copy()
    for col in X_infer.columns:
        if not pd.api.types.is_numeric_dtype(X_infer[col]):
            X_infer[col] = X_infer[col].astype(str)

    probs = pipeline.predict_proba(X_infer)[:, 1]
    pred_labels = np.where(probs >= 0.50, "Yes", "No")
    risk_cats = [assign_risk_category(float(p), high_thresh, medium_thresh) for p in probs]

    cids = (
        df[id_col].astype(str).tolist()
        if id_col in df.columns
        else [f"CUST-{i+1:05d}" for i in range(len(df))]
    )

    return pd.DataFrame(
        {
            "customer_id": cids,
            "model_name": model_name,
            "churn_probability": np.round(probs, 4),
            "predicted_churn": pred_labels,
            "risk_category": risk_cats,
        }
    )


def score_single_customer(
    customer_input: Dict[str, Any],
    bundle: Dict[str, Any],
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Predict churn probability and risk category for a single customer profile."""
    chosen_name = model_name or bundle["best_model_name"]
    pipe: Pipeline = bundle["all_pipelines"].get(chosen_name, bundle["best_pipeline"])
    feature_cols: List[str] = bundle["feature_cols"]
    num_cols = set(bundle.get("num_cols", []))

    row = {}
    for col in feature_cols:
        val = customer_input.get(col)
        if col in num_cols:
            row[col] = pd.to_numeric(val, errors="coerce")
        else:
            row[col] = str(val) if val is not None else "Unknown"

    X_one = pd.DataFrame([row], columns=feature_cols)
    prob = float(pipe.predict_proba(X_one)[0, 1])
    high_t = float(bundle.get("high_risk_threshold", 0.65))
    med_t = float(bundle.get("medium_risk_threshold", 0.35))

    return {
        "model_name": chosen_name,
        "churn_probability": round(prob, 4),
        "predicted_churn": "Yes" if prob >= 0.50 else "No",
        "risk_category": assign_risk_category(prob, high_t, med_t),
    }


def load_churn_bundle(save_path: Path = CHURN_MODEL_PATH) -> Optional[Dict[str, Any]]:
    """Load persisted churn prediction bundle from Joblib if available."""
    if not save_path.exists():
        return None
    try:
        return joblib.load(save_path)
    except Exception:
        return None
