"""Sample and synthetic dataset utilities for CustomerIQ."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

LOCAL_TELCO_CANDIDATES = [
    "WA_Fn-UseC_-Telco-Customer-Churn.csv",
    "Telco-Customer-Churn.csv",
    "telco-customer-churn.csv",
    "telco_churn.csv",
]


def find_local_telco_file() -> Path | None:
    """Return path to a locally placed IBM Telco Customer Churn CSV if available."""
    for filename in LOCAL_TELCO_CANDIDATES:
        candidate = DATA_DIR / filename
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    return None


def generate_synthetic_telco_data(n_rows: int = 7043, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic synthetic dataset matching the IBM Telco Customer Churn schema.

    Includes realistic correlations between contract type, tenure, monthly charges,
    and churn, as well as whitespace TotalCharges values for tenure == 0 rows so
    that preprocessing and cleaning workflows are authentically exercised.
    """
    rng = np.random.default_rng(seed)

    # Customer IDs in IBM Telco format (e.g. 7590-VHVEG)
    letters = np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
    ids = []
    seen = set()
    while len(ids) < n_rows:
        num = rng.integers(1000, 9999)
        suffix = "".join(rng.choice(letters, size=5))
        cid = f"{num}-{suffix}"
        if cid not in seen:
            seen.add(cid)
            ids.append(cid)

    gender = rng.choice(["Female", "Male"], size=n_rows, p=[0.495, 0.505])
    senior_citizen = rng.choice([0, 1], size=n_rows, p=[0.838, 0.162])
    partner = rng.choice(["Yes", "No"], size=n_rows, p=[0.483, 0.517])
    dependents = np.where(
        partner == "Yes",
        rng.choice(["Yes", "No"], size=n_rows, p=[0.45, 0.55]),
        rng.choice(["Yes", "No"], size=n_rows, p=[0.16, 0.84]),
    )

    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_rows,
        p=[0.55, 0.21, 0.24],
    )

    # Tenure distribution conditioned on contract
    tenure = np.zeros(n_rows, dtype=int)
    for i, c in enumerate(contract):
        if c == "Month-to-month":
            tenure[i] = int(np.clip(rng.exponential(18), 0, 72))
        elif c == "One year":
            tenure[i] = int(np.clip(rng.normal(42, 18), 1, 72))
        else:
            tenure[i] = int(np.clip(rng.normal(57, 15), 1, 72))

    # Inject ~11 zero-tenure rows like the real IBM Telco dataset
    zero_indices = rng.choice(np.where(contract == "Month-to-month")[0], size=min(11, n_rows), replace=False)
    tenure[zero_indices] = 0

    phone_service = rng.choice(["Yes", "No"], size=n_rows, p=[0.903, 0.097])
    multiple_lines = np.where(
        phone_service == "No",
        "No phone service",
        rng.choice(["Yes", "No"], size=n_rows, p=[0.467, 0.533]),
    )

    internet_service = rng.choice(
        ["DSL", "Fiber optic", "No"],
        size=n_rows,
        p=[0.344, 0.440, 0.216],
    )

    def internet_addon(p_yes: float) -> np.ndarray:
        return np.where(
            internet_service == "No",
            "No internet service",
            rng.choice(["Yes", "No"], size=n_rows, p=[p_yes, 1.0 - p_yes]),
        )

    online_security = internet_addon(0.365)
    online_backup = internet_addon(0.440)
    device_protection = internet_addon(0.438)
    tech_support = internet_addon(0.370)
    streaming_tv = internet_addon(0.490)
    streaming_movies = internet_addon(0.495)

    paperless_billing = np.where(
        internet_service == "No",
        rng.choice(["Yes", "No"], size=n_rows, p=[0.30, 0.70]),
        rng.choice(["Yes", "No"], size=n_rows, p=[0.67, 0.33]),
    )

    payment_method = np.where(
        contract == "Month-to-month",
        rng.choice(
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
            size=n_rows,
            p=[0.47, 0.22, 0.16, 0.15],
        ),
        rng.choice(
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
            size=n_rows,
            p=[0.17, 0.23, 0.30, 0.30],
        ),
    )

    # Monthly charges derived realistically from subscribed services
    base_charge = np.where(phone_service == "Yes", 20.0, 0.0)
    base_charge += np.where(multiple_lines == "Yes", 5.5, 0.0)
    base_charge += np.where(internet_service == "DSL", 25.0, 0.0)
    base_charge += np.where(internet_service == "Fiber optic", 50.0, 0.0)
    for addon, price in [
        (online_security, 5.0),
        (online_backup, 5.0),
        (device_protection, 5.0),
        (tech_support, 5.0),
        (streaming_tv, 10.0),
        (streaming_movies, 10.0),
    ]:
        base_charge += np.where(addon == "Yes", price, 0.0)

    monthly_charges = np.round(
        np.clip(base_charge + rng.normal(0.0, 3.5, size=n_rows), 18.25, 118.75),
        2,
    )

    total_numeric = np.round(
        np.maximum(monthly_charges * tenure + rng.normal(0.0, 25.0, size=n_rows), monthly_charges),
        2,
    )
    total_charges_str = np.where(tenure == 0, " ", total_numeric.astype(str))

    # Logistic churn model to simulate realistic domain patterns
    logit = (
        -1.35
        + np.where(contract == "Month-to-month", 1.25, 0.0)
        + np.where(contract == "Two year", -1.35, 0.0)
        + np.where(internet_service == "Fiber optic", 0.72, 0.0)
        + np.where(internet_service == "No", -0.65, 0.0)
        + np.where(payment_method == "Electronic check", 0.45, 0.0)
        + np.where(online_security == "Yes", -0.42, 0.0)
        + np.where(tech_support == "Yes", -0.40, 0.0)
        + np.where(paperless_billing == "Yes", 0.25, 0.0)
        + 0.28 * senior_citizen
        + 0.014 * (monthly_charges - 65.0)
        - 0.042 * tenure
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    churn_flag = rng.binomial(1, prob)
    churn = np.where(churn_flag == 1, "Yes", "No")

    df = pd.DataFrame(
        {
            "customerID": ids,
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges_str,
            "Churn": churn,
        }
    )
    return df


def load_initial_dataset() -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Load the local IBM Telco CSV if present, otherwise generate synthetic demo data."""
    local_path = find_local_telco_file()
    if local_path is not None:
        df = pd.read_csv(local_path)
        return df, {
            "name": local_path.name,
            "source_type": "local_telco",
            "is_synthetic": False,
            "description": f"Loaded local IBM Telco Customer Churn dataset ({local_path.name}).",
        }

    df = generate_synthetic_telco_data(n_rows=7043, seed=42)
    return df, {
        "name": "Synthetic Telco Demonstration Dataset",
        "source_type": "synthetic_demo",
        "is_synthetic": True,
        "description": (
            "Synthetic demonstration dataset generated to match the IBM Telco Customer Churn schema. "
            "Model metrics and insights on this dataset are for demonstration only and do not represent "
            "actual business outcomes."
        ),
    }
