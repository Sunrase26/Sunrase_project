"""Deterministic generator for the autonomous customer churn dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_OUTPUT = Path("data/customer_churn.csv")
DEFAULT_ROWS = 1200
DEFAULT_SEED = 42


def generate_churn_dataset(
    n_rows: int = DEFAULT_ROWS,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Create a synthetic yet realistic customer churn tabular dataset."""
    rng = np.random.default_rng(seed)

    tenure_months = rng.integers(1, 73, size=n_rows)
    contract_type = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_rows,
        p=[0.54, 0.24, 0.22],
    )
    internet_service = rng.choice(
        ["Fiber optic", "DSL", "No internet"],
        size=n_rows,
        p=[0.46, 0.34, 0.20],
    )
    payment_method = rng.choice(
        ["Electronic check", "Credit card", "Bank transfer", "Mailed check"],
        size=n_rows,
        p=[0.35, 0.23, 0.22, 0.20],
    )
    paperless_billing = rng.choice(["Yes", "No"], size=n_rows, p=[0.62, 0.38])
    num_active_services = rng.integers(1, 7, size=n_rows)

    base_charge = np.where(
        internet_service == "Fiber optic",
        74.0,
        np.where(internet_service == "DSL", 48.0, 22.0),
    )
    monthly_charges = np.round(
        np.clip(
            base_charge + num_active_services * 6.5 + rng.normal(0.0, 9.5, size=n_rows),
            18.0,
            135.0,
        ),
        2,
    )
    total_charges = np.round(
        np.maximum(
            monthly_charges,
            tenure_months * monthly_charges + rng.normal(0.0, 45.0, size=n_rows),
        ),
        2,
    )
    support_tickets_90d = rng.poisson(
        np.where(contract_type == "Month-to-month", 2.1, 0.9),
        size=n_rows,
    )
    support_tickets_90d = np.clip(support_tickets_90d, 0, 9)
    avg_weekly_usage_hours = np.round(
        np.clip(
            18.0
            + 0.14 * tenure_months
            - 1.9 * support_tickets_90d
            + rng.normal(0.0, 5.5, size=n_rows),
            0.5,
            50.0,
        ),
        1,
    )

    # Underlying log-odds model combining linear effects and non-linear interactions.
    logit = (
        -0.75
        - 0.042 * tenure_months
        + 0.021 * (monthly_charges - 60.0)
        + 0.42 * support_tickets_90d
        - 0.055 * avg_weekly_usage_hours
        - 0.14 * num_active_services
        + np.where(contract_type == "Month-to-month", 0.95, 0.0)
        + np.where(contract_type == "Two year", -0.85, 0.0)
        + np.where(internet_service == "Fiber optic", 0.48, 0.0)
        + np.where(payment_method == "Electronic check", 0.42, 0.0)
        + np.where(paperless_billing == "Yes", 0.22, 0.0)
        + np.where((tenure_months <= 12) & (support_tickets_90d >= 3), 0.9, 0.0)
        + rng.normal(0.0, 0.45, size=n_rows)
    )
    probs = 1.0 / (1.0 + np.exp(-logit))
    churn = (rng.random(n_rows) < probs).astype(int)

    df = pd.DataFrame(
        {
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "support_tickets_90d": support_tickets_90d,
            "avg_weekly_usage_hours": avg_weekly_usage_hours,
            "num_active_services": num_active_services,
            "contract_type": contract_type,
            "payment_method": payment_method,
            "internet_service": internet_service,
            "paperless_billing": paperless_billing,
            "churn": churn,
        }
    )

    # Introduce deterministic controlled missing values (~2-3% on selected columns)
    # so preprocessing imputation inside ColumnTransformer is genuinely exercised.
    for col, rate in [
        ("monthly_charges", 0.025),
        ("total_charges", 0.03),
        ("payment_method", 0.02),
        ("internet_service", 0.02),
    ]:
        mask = rng.random(n_rows) < rate
        df.loc[mask, col] = np.nan

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate customer_churn.csv dataset")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df = generate_churn_dataset(n_rows=args.rows, seed=args.seed)
    df.to_csv(args.output, index=False)
    churn_rate = float(df["churn"].mean())
    print(f"Generated {len(df)} rows at {args.output} (churn_rate={churn_rate:.3f})")


if __name__ == "__main__":
    main()
