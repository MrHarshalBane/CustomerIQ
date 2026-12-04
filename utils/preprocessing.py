"""Data loading, validation, quality profiling, and cleaning utilities for CustomerIQ."""

from __future__ import annotations

import io
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ID_CANDIDATES = ["customerid", "customer_id", "cust_id", "id", "client_id", "user_id"]
CHURN_CANDIDATES = ["churn", "is_churn", "churned", "exited", "attrition"]


def read_uploaded_file(file_name: str, file_bytes: bytes) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Parse an uploaded CSV or Excel file with validation and clear error messages."""
    if not file_bytes:
        return None, "The uploaded file is empty."

    lower_name = file_name.lower()
    buffer = io.BytesIO(file_bytes)

    try:
        if lower_name.endswith(".csv"):
            df = None
            last_err = None
            for encoding in ("utf-8", "utf-8-sig", "latin-1"):
                try:
                    buffer.seek(0)
                    df = pd.read_csv(buffer, encoding=encoding)
                    break
                except UnicodeDecodeError as exc:
                    last_err = exc
            if df is None:
                return None, f"Could not decode CSV file encoding: {last_err}"
        elif lower_name.endswith((".xlsx", ".xls")):
            buffer.seek(0)
            df = pd.read_excel(buffer)
        else:
            return None, "Unsupported file format. Please upload a .csv, .xlsx, or .xls file."
    except Exception as exc:
        return None, f"Failed to parse file '{file_name}': {exc}"

    if df.empty or df.shape[0] < 10:
        return None, "The dataset must contain at least 10 rows for meaningful analytics and modeling."
    if df.shape[1] < 2:
        return None, "The dataset must contain at least 2 columns."

    # Clean column header whitespace
    df.columns = [str(c).strip() for c in df.columns]
    return df, None


def detect_id_column(df: pd.DataFrame) -> Optional[str]:
    """Find the most likely customer identifier column."""
    lower_map = {str(c).lower(): c for c in df.columns}
    for cand in ID_CANDIDATES:
        if cand in lower_map:
            return lower_map[cand]
    return None


def detect_churn_column(df: pd.DataFrame) -> Optional[str]:
    """Find the most likely churn target column."""
    lower_map = {str(c).lower(): c for c in df.columns}
    for cand in CHURN_CANDIDATES:
        if cand in lower_map:
            return lower_map[cand]
    return None


def ensure_customer_id(df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    """Ensure a clean customerID column exists in the DataFrame."""
    out = df.copy()
    id_col = detect_id_column(out)
    if id_col is None:
        out.insert(0, "customerID", [f"CUST-{i + 1:05d}" for i in range(len(out))])
        return out, "customerID"
    out[id_col] = out[id_col].astype(str).str.strip()
    return out, id_col


def detect_numeric_like_object_columns(df: pd.DataFrame) -> List[str]:
    """Identify object/string columns (such as TotalCharges) that represent numeric values."""
    suspects: List[str] = []
    id_col = detect_id_column(df)
    for col in df.columns:
        if col == id_col:
            continue
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            series = df[col].astype(str).str.strip()
            non_blank = series[(series != "") & (series.str.lower() != "nan") & (series.str.lower() != "none")]
            if len(non_blank) == 0:
                continue
            converted = pd.to_numeric(non_blank, errors="coerce")
            valid_ratio = float(converted.notna().mean())
            if valid_ratio >= 0.80:
                suspects.append(col)
    return suspects


def normalize_blank_strings(df: pd.DataFrame) -> pd.DataFrame:
    """Convert whitespace-only strings in object/string columns to NaN."""
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_object_dtype(out[col]) or pd.api.types.is_string_dtype(out[col]):
            out[col] = out[col].replace(r"^\s*$", np.nan, regex=True)
    return out


def coerce_numeric_columns(df: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
    """Convert numeric-like object columns (e.g. TotalCharges) to float64."""
    out = normalize_blank_strings(df)
    target_cols = columns if columns is not None else detect_numeric_like_object_columns(out)
    # Always include TotalCharges if present
    for col in out.columns:
        if col.lower() == "totalcharges" and col not in target_cols:
            target_cols.append(col)

    for col in target_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def churn_series_to_binary(series: pd.Series) -> pd.Series:
    """Map churn labels (Yes/No, 1/0, True/False, Churned/Retained) to 1/0 float (NaN if unknown)."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").map(lambda x: 1.0 if x == 1 else (0.0 if x == 0 else np.nan))

    mapping = {
        "yes": 1.0,
        "y": 1.0,
        "true": 1.0,
        "1": 1.0,
        "churn": 1.0,
        "churned": 1.0,
        "no": 0.0,
        "n": 0.0,
        "false": 0.0,
        "0": 0.0,
        "retained": 0.0,
        "active": 0.0,
    }
    return series.astype(str).str.strip().str.lower().map(mapping)


def inspect_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute a comprehensive data quality profile for a DataFrame."""
    normalized = normalize_blank_strings(df)
    missing_counts = normalized.isna().sum()
    missing_df = pd.DataFrame(
        {
            "Column": normalized.columns,
            "Dtype": [str(df[c].dtype) for c in df.columns],
            "Missing Count": [int(missing_counts[c]) for c in df.columns],
            "Missing (%)": [round(float(missing_counts[c]) / max(len(df), 1) * 100, 2) for c in df.columns],
            "Unique Values": [int(normalized[c].nunique(dropna=True)) for c in df.columns],
        }
    )

    numeric_like = detect_numeric_like_object_columns(df)
    id_col = detect_id_column(df)
    churn_col = detect_churn_column(df)
    duplicate_rows = int(df.duplicated().sum())
    duplicate_ids = int(df[id_col].duplicated().sum()) if id_col else 0

    return {
        "row_count": int(len(df)),
        "col_count": int(df.shape[1]),
        "total_missing": int(missing_counts.sum()),
        "duplicate_rows": duplicate_rows,
        "duplicate_ids": duplicate_ids,
        "numeric_like_object_cols": numeric_like,
        "id_column": id_col,
        "churn_column": churn_col,
        "missing_table": missing_df,
        "memory_kb": round(float(df.memory_usage(deep=True).sum()) / 1024.0, 2),
    }


def clean_dataset(
    df: pd.DataFrame,
    coerce_numeric: bool = True,
    missing_strategy: str = "smart",
    remove_duplicates: bool = True,
    deduplicate_by_id: bool = True,
    standardize_churn: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Apply reproducible cleaning steps and return the cleaned DataFrame plus a summary log."""
    cleaned = df.copy()
    cleaned.columns = [str(c).strip() for c in cleaned.columns]
    cleaned, id_col = ensure_customer_id(cleaned)
    cleaned = normalize_blank_strings(cleaned)

    log: Dict[str, Any] = {
        "initial_rows": int(len(df)),
        "coerced_columns": [],
        "duplicates_removed": 0,
        "missing_before": int(cleaned.isna().sum().sum()),
        "missing_after": 0,
        "churn_standardized": False,
    }

    if coerce_numeric:
        suspects = detect_numeric_like_object_columns(cleaned)
        for col in cleaned.columns:
            if col.lower() == "totalcharges" and col not in suspects:
                suspects.append(col)
        cleaned = coerce_numeric_columns(cleaned, suspects)
        log["coerced_columns"] = suspects

    # Handle duplicates before imputation
    before_dup = len(cleaned)
    if remove_duplicates:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    if deduplicate_by_id and id_col in cleaned.columns:
        cleaned = cleaned.drop_duplicates(subset=[id_col], keep="first").reset_index(drop=True)
    log["duplicates_removed"] = before_dup - len(cleaned)

    # Standardize Churn column if present
    churn_col = detect_churn_column(cleaned)
    if standardize_churn and churn_col is not None:
        binary = churn_series_to_binary(cleaned[churn_col])
        valid_mask = binary.notna()
        if valid_mask.any():
            cleaned = cleaned.loc[valid_mask].copy()
            cleaned[churn_col] = np.where(binary.loc[valid_mask] == 1.0, "Yes", "No")
            log["churn_standardized"] = True

    # Missing value handling
    if missing_strategy == "drop_rows":
        cleaned = cleaned.dropna().reset_index(drop=True)
    elif missing_strategy == "smart":
        # Domain-aware: if TotalCharges is missing and tenure == 0, set to 0.0
        if "TotalCharges" in cleaned.columns and "tenure" in cleaned.columns:
            tc_missing = cleaned["TotalCharges"].isna()
            tenure_zero = pd.to_numeric(cleaned["tenure"], errors="coerce").fillna(0) == 0
            cleaned.loc[tc_missing & tenure_zero, "TotalCharges"] = 0.0

        for col in cleaned.columns:
            if cleaned[col].isna().any():
                if pd.api.types.is_numeric_dtype(cleaned[col]):
                    fill_val = cleaned[col].median()
                    cleaned[col] = cleaned[col].fillna(0.0 if pd.isna(fill_val) else fill_val)
                else:
                    mode_vals = cleaned[col].mode(dropna=True)
                    fill_val = mode_vals.iloc[0] if not mode_vals.empty else "Unknown"
                    cleaned[col] = cleaned[col].fillna(fill_val)
    elif missing_strategy == "median_mode":
        for col in cleaned.columns:
            if cleaned[col].isna().any():
                if pd.api.types.is_numeric_dtype(cleaned[col]):
                    fill_val = cleaned[col].median()
                    cleaned[col] = cleaned[col].fillna(0.0 if pd.isna(fill_val) else fill_val)
                else:
                    mode_vals = cleaned[col].mode(dropna=True)
                    fill_val = mode_vals.iloc[0] if not mode_vals.empty else "Unknown"
                    cleaned[col] = cleaned[col].fillna(fill_val)
    elif missing_strategy == "zero_unknown":
        for col in cleaned.columns:
            if cleaned[col].isna().any():
                if pd.api.types.is_numeric_dtype(cleaned[col]):
                    cleaned[col] = cleaned[col].fillna(0.0)
                else:
                    cleaned[col] = cleaned[col].fillna("Unknown")

    cleaned = cleaned.reset_index(drop=True)
    log["final_rows"] = int(len(cleaned))
    log["missing_after"] = int(cleaned.isna().sum().sum())
    return cleaned, log


def get_clean_numeric_columns(df: pd.DataFrame) -> List[str]:
    """Return numeric columns suitable for analytics and clustering (excluding IDs and binary flags if desired)."""
    id_col = detect_id_column(df)
    cols = []
    for col in df.columns:
        if col == id_col:
            continue
        if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
            cols.append(col)
    return cols


def standardize_dataframe_schema(
    df: pd.DataFrame,
    snake_case: bool = False,
    missing_strategy: str = "smart",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Return a standardized, clean Pandas DataFrame with normalized headers, types, and target labels."""
    cleaned, log = clean_dataset(df, missing_strategy=missing_strategy)
    for col in cleaned.columns:
        if pd.api.types.is_object_dtype(cleaned[col]) or pd.api.types.is_string_dtype(cleaned[col]):
            cleaned[col] = cleaned[col].astype(str).str.strip()

    if snake_case:
        import re

        cleaned.columns = [
            re.sub(r"[\s\-]+", "_", re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(c).strip())).lower()
            for c in cleaned.columns
        ]
        log["snake_case_applied"] = True
    else:
        log["snake_case_applied"] = False

    return cleaned, log


def compute_dataframe_describe(df: pd.DataFrame) -> pd.DataFrame:
    """Compute a tidy Pandas .describe() summary table for all clean numeric columns."""
    num_cols = get_clean_numeric_columns(df)
    if not num_cols:
        return pd.DataFrame(columns=["feature", "count", "mean", "std", "min", "25%", "50%", "75%", "max"])
    desc = df[num_cols].describe().T.reset_index().rename(columns={"index": "feature"})
    for stat_col in ["mean", "std", "min", "25%", "50%", "75%", "max"]:
        if stat_col in desc.columns:
            desc[stat_col] = desc[stat_col].round(2)
    return desc
