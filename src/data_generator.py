"""
data_generator.py
=================

Generate a synthetic stream of card transactions with realistic structure for
studying *budget-aware* fraud detection.

Design goals
------------
1. Class imbalance: fraud is rare (~0.5%).
2. Monetary heterogeneity: fraud amounts differ from legitimate amounts, so
   *dollar* recall is not the same as *count* recall. This is the core reason a
   budget-aware system needs to rank by expected loss, not probability.
3. Temporal structure with concept drift: the relationship between features and
   fraud changes across time blocks, so a static threshold degrades.

No external data is used. Everything here is synthetic and reproducible via a
seed. There are no real users, accounts, or institutions involved.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# Feature columns produced by the generator (kept here so other modules can
# import a single source of truth instead of hard-coding strings).
FEATURE_COLUMNS = [
    "amount",
    "amount_log",
    "hour",
    "is_night",
    "merchant_risk",
    "account_age_days",
    "txn_velocity_1h",
    "distance_from_home",
    "foreign_txn",
]

LABEL_COLUMN = "is_fraud"
AMOUNT_COLUMN = "amount"
TIME_COLUMN = "time_block"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_transactions(
    n: int = 60_000,
    n_time_blocks: int = 6,
    base_fraud_rate: float = 0.005,
    drift_strength: float = 0.9,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a synthetic, time-ordered transaction dataset.

    Parameters
    ----------
    n
        Total number of transactions.
    n_time_blocks
        Number of sequential time blocks (e.g. days/weeks). Concept drift is
        applied across blocks.
    base_fraud_rate
        Approximate overall fraud prevalence.
    drift_strength
        How strongly the fraud-generating mechanism shifts across time blocks.
        0.0 means no drift; larger values mean later blocks behave differently
        from earlier ones.
    seed
        Random seed for reproducibility.

    Returns
    -------
    pandas.DataFrame
        Columns: FEATURE_COLUMNS + [LABEL_COLUMN, TIME_COLUMN]. Rows are sorted
        by time_block so downstream code can split chronologically.
    """
    rng = np.random.default_rng(seed)

    # Assign each transaction to a time block, roughly uniformly.
    time_block = rng.integers(0, n_time_blocks, size=n)

    # --- Base (legitimate-leaning) features ---------------------------------
    # Transaction amount: heavy-tailed (log-normal) like real spending.
    amount = rng.lognormal(mean=3.2, sigma=1.1, size=n)
    amount = np.clip(amount, 1.0, 5000.0)
    amount_log = np.log1p(amount)

    hour = rng.integers(0, 24, size=n)
    is_night = ((hour < 6) | (hour >= 23)).astype(int)

    merchant_risk = rng.beta(2.0, 8.0, size=n)  # mostly low risk
    account_age_days = rng.integers(1, 3650, size=n)
    txn_velocity_1h = rng.poisson(lam=1.2, size=n)  # txns in past hour
    distance_from_home = rng.exponential(scale=20.0, size=n)  # km
    foreign_txn = rng.binomial(1, 0.07, size=n)

    df = pd.DataFrame(
        {
            "amount": amount,
            "amount_log": amount_log,
            "hour": hour,
            "is_night": is_night,
            "merchant_risk": merchant_risk,
            "account_age_days": account_age_days,
            "txn_velocity_1h": txn_velocity_1h,
            "distance_from_home": distance_from_home,
            "foreign_txn": foreign_txn,
            TIME_COLUMN: time_block,
        }
    )

    # --- Fraud-generating mechanism with drift ------------------------------
    # The logit of fraud probability depends on features. Coefficients drift
    # linearly across time blocks so that the optimal decision boundary moves.
    # This is what breaks a static-threshold baseline over time.
    block_frac = df[TIME_COLUMN].to_numpy() / max(n_time_blocks - 1, 1)

    # Early-regime coefficients.
    beta_early = {
        "merchant_risk": 3.0,
        "is_night": 0.8,
        "foreign_txn": 1.2,
        "distance_from_home": 0.02,
        "txn_velocity_1h": 0.25,
        "amount_log": 0.15,
        "account_age_days": -0.0006,
    }
    # Late-regime coefficients (the relationship shifts: fraudsters change
    # tactics -- amount and velocity matter more, raw merchant_risk less).
    beta_late = {
        "merchant_risk": 1.2,
        "is_night": 0.3,
        "foreign_txn": 0.6,
        "distance_from_home": 0.01,
        "txn_velocity_1h": 0.9,
        "amount_log": 0.7,
        "account_age_days": -0.0006,
    }

    logit = np.full(n, 0.0)
    for feat in beta_early:
        # Interpolate coefficient between early and late regimes by block.
        coef = (
            (1.0 - drift_strength * block_frac) * beta_early[feat]
            + (drift_strength * block_frac) * beta_late[feat]
        )
        logit = logit + coef * df[feat].to_numpy()

    # Center the logit so the realized fraud rate is near base_fraud_rate.
    target_logit = np.log(base_fraud_rate / (1 - base_fraud_rate))
    logit = logit - logit.mean() + target_logit

    p_fraud = _sigmoid(logit)
    is_fraud = rng.binomial(1, p_fraud)
    df[LABEL_COLUMN] = is_fraud

    # --- Make fraud amounts distinct ----------------------------------------
    # Fraudulent transactions skew toward larger amounts, so that maximizing
    # *count* of caught fraud is not the same as maximizing *dollars* saved.
    fraud_mask = df[LABEL_COLUMN] == 1
    bump = rng.lognormal(mean=0.6, sigma=0.5, size=int(fraud_mask.sum()))
    df.loc[fraud_mask, "amount"] = np.clip(
        df.loc[fraud_mask, "amount"].to_numpy() * bump, 1.0, 20000.0
    )
    df["amount_log"] = np.log1p(df["amount"])

    # Sort chronologically so chronological train/test splits are trivial.
    df = df.sort_values(TIME_COLUMN, kind="stable").reset_index(drop=True)
    return df


if __name__ == "__main__":
    data = generate_transactions()
    print(f"Generated {len(data):,} transactions")
    print(f"Fraud rate: {data[LABEL_COLUMN].mean():.4%}")
    print(
        "Mean amount  legit: ${:.2f}  fraud: ${:.2f}".format(
            data.loc[data[LABEL_COLUMN] == 0, AMOUNT_COLUMN].mean(),
            data.loc[data[LABEL_COLUMN] == 1, AMOUNT_COLUMN].mean(),
        )
    )
