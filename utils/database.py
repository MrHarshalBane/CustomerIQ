"""SQLite persistence layer for CustomerIQ."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "customeriq.db"

# Columns that represent sensitive personal data we avoid persisting unnecessarily
SENSITIVE_COLUMNS_LOWER = {
    "email",
    "phone",
    "phonenumber",
    "phone_number",
    "ssn",
    "address",
    "street",
    "dob",
    "date_of_birth",
    "credit_card_number",
    "card_number",
    "password",
    "ip_address",
}


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Create a SQLite connection ensuring the parent directory exists."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """Initialize required SQLite tables if they do not exist."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS dataset_metadata (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                name TEXT NOT NULL,
                source_type TEXT NOT NULL,
                is_synthetic INTEGER NOT NULL DEFAULT 0,
                description TEXT,
                row_count INTEGER NOT NULL,
                col_count INTEGER NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS customer_records (
                record_index INTEGER PRIMARY KEY,
                customer_id TEXT,
                payload_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS customer_segments (
                customer_id TEXT PRIMARY KEY,
                cluster_id INTEGER NOT NULL,
                segment_name TEXT NOT NULL,
                pca_x REAL,
                pca_y REAL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS churn_predictions (
                customer_id TEXT PRIMARY KEY,
                model_name TEXT NOT NULL,
                churn_probability REAL NOT NULL,
                predicted_churn TEXT NOT NULL,
                risk_category TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS model_evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name TEXT NOT NULL,
                accuracy REAL NOT NULL,
                precision_score REAL NOT NULL,
                recall_score REAL NOT NULL,
                f1_score REAL NOT NULL,
                roc_auc REAL NOT NULL,
                confusion_matrix_json TEXT NOT NULL,
                is_best INTEGER NOT NULL DEFAULT 0,
                selection_metric TEXT NOT NULL,
                dataset_source TEXT NOT NULL,
                trained_at TEXT NOT NULL
            );
            """
        )


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _strip_sensitive_columns(df: pd.DataFrame) -> pd.DataFrame:
    keep_cols = [c for c in df.columns if str(c).strip().lower() not in SENSITIVE_COLUMNS_LOWER]
    return df[keep_cols]


def save_dataset(
    df: pd.DataFrame,
    meta: Dict[str, Any],
    id_col: str = "customerID",
    db_path: Path = DB_PATH,
) -> None:
    """Persist processed customer records and dataset metadata to SQLite."""
    init_db(db_path)
    safe_df = _strip_sensitive_columns(df).copy()

    # Convert NaN/NaT to None for clean JSON serialization
    records_json = safe_df.astype(object).where(pd.notnull(safe_df), None).to_dict(orient="records")
    rows = []
    for idx, rec in enumerate(records_json):
        cid = str(rec.get(id_col, f"CUST-{idx+1}"))
        rows.append((idx, cid, json.dumps(rec, default=str)))

    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM customer_records")
        conn.executemany(
            "INSERT INTO customer_records (record_index, customer_id, payload_json) VALUES (?, ?, ?)",
            rows,
        )
        conn.execute(
            """
            INSERT INTO dataset_metadata
                (id, name, source_type, is_synthetic, description, row_count, col_count, updated_at)
            VALUES (1, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                name = excluded.name,
                source_type = excluded.source_type,
                is_synthetic = excluded.is_synthetic,
                description = excluded.description,
                row_count = excluded.row_count,
                col_count = excluded.col_count,
                updated_at = excluded.updated_at
            """,
            (
                str(meta.get("name", "Dataset")),
                str(meta.get("source_type", "uploaded")),
                1 if meta.get("is_synthetic", False) else 0,
                str(meta.get("description", "")),
                int(len(safe_df)),
                int(safe_df.shape[1]),
                _utc_now(),
            ),
        )
        conn.commit()


def load_dataset(db_path: Path = DB_PATH) -> Tuple[Optional[pd.DataFrame], Optional[Dict[str, Any]]]:
    """Load persisted customer records and metadata from SQLite if present."""
    if not db_path.exists():
        return None, None
    init_db(db_path)
    with get_connection(db_path) as conn:
        meta_row = conn.execute("SELECT * FROM dataset_metadata WHERE id = 1").fetchone()
        if meta_row is None:
            return None, None
        rec_rows = conn.execute(
            "SELECT payload_json FROM customer_records ORDER BY record_index ASC"
        ).fetchall()
        if not rec_rows:
            return None, None

    records = [json.loads(r["payload_json"]) for r in rec_rows]
    df = pd.DataFrame(records)
    meta = {
        "name": meta_row["name"],
        "source_type": meta_row["source_type"],
        "is_synthetic": bool(meta_row["is_synthetic"]),
        "description": meta_row["description"],
        "updated_at": meta_row["updated_at"],
    }
    return df, meta


def save_segments(seg_df: pd.DataFrame, db_path: Path = DB_PATH) -> None:
    """Persist customer segment assignments to SQLite."""
    init_db(db_path)
    now = _utc_now()
    rows = [
        (
            str(row["customer_id"]),
            int(row["cluster_id"]),
            str(row["segment_name"]),
            float(row["pca_x"]) if pd.notnull(row.get("pca_x")) else None,
            float(row["pca_y"]) if pd.notnull(row.get("pca_y")) else None,
            now,
        )
        for _, row in seg_df.iterrows()
    ]
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM customer_segments")
        conn.executemany(
            """
            INSERT INTO customer_segments
                (customer_id, cluster_id, segment_name, pca_x, pca_y, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()


def load_segments(db_path: Path = DB_PATH) -> Optional[pd.DataFrame]:
    """Load persisted customer segment assignments."""
    if not db_path.exists():
        return None
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM customer_segments").fetchall()
    if not rows:
        return None
    return pd.DataFrame([dict(r) for r in rows])


def clear_segments(db_path: Path = DB_PATH) -> None:
    """Remove stored segment assignments when dataset changes."""
    if not db_path.exists():
        return
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM customer_segments")
        conn.commit()


def save_predictions(pred_df: pd.DataFrame, db_path: Path = DB_PATH) -> None:
    """Persist customer-level churn predictions to SQLite."""
    init_db(db_path)
    now = _utc_now()
    rows = [
        (
            str(row["customer_id"]),
            str(row["model_name"]),
            float(row["churn_probability"]),
            str(row["predicted_churn"]),
            str(row["risk_category"]),
            now,
        )
        for _, row in pred_df.iterrows()
    ]
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM churn_predictions")
        conn.executemany(
            """
            INSERT INTO churn_predictions
                (customer_id, model_name, churn_probability, predicted_churn, risk_category, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()


def load_predictions(db_path: Path = DB_PATH) -> Optional[pd.DataFrame]:
    """Load persisted customer-level churn predictions."""
    if not db_path.exists():
        return None
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM churn_predictions").fetchall()
    if not rows:
        return None
    return pd.DataFrame([dict(r) for r in rows])


def clear_predictions(db_path: Path = DB_PATH) -> None:
    """Remove stored predictions when dataset changes."""
    if not db_path.exists():
        return
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM churn_predictions")
        conn.commit()


def save_model_evaluations(
    evaluations: List[Dict[str, Any]],
    best_model_name: str,
    selection_metric: str,
    dataset_source: str,
    db_path: Path = DB_PATH,
) -> None:
    """Persist latest model comparison metrics to SQLite."""
    init_db(db_path)
    now = _utc_now()
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM model_evaluations")
        for ev in evaluations:
            conn.execute(
                """
                INSERT INTO model_evaluations
                    (model_name, accuracy, precision_score, recall_score, f1_score, roc_auc,
                     confusion_matrix_json, is_best, selection_metric, dataset_source, trained_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ev["model_name"],
                    float(ev["accuracy"]),
                    float(ev["precision"]),
                    float(ev["recall"]),
                    float(ev["f1_score"]),
                    float(ev["roc_auc"]),
                    json.dumps(ev["confusion_matrix"]),
                    1 if ev["model_name"] == best_model_name else 0,
                    selection_metric,
                    dataset_source,
                    now,
                ),
            )
        conn.commit()


def load_model_evaluations(db_path: Path = DB_PATH) -> Optional[pd.DataFrame]:
    """Load persisted model evaluation records."""
    if not db_path.exists():
        return None
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM model_evaluations ORDER BY roc_auc DESC").fetchall()
    if not rows:
        return None
    return pd.DataFrame([dict(r) for r in rows])
