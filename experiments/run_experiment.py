"""
run_experiment.py
=================

End-to-end reproducible experiment.

Pipeline
--------
1. Generate a synthetic transaction stream (fixed seed).
2. Chronological train/test split (train on early blocks, test on later).
3. Train baseline (logistic regression, probability ranking) and the improved
   budget-aware model (gradient boosting, expected-loss ranking + drift
   recalibration).
4. Evaluate both at a fixed alert budget and across a budget sweep.
5. Compare per-time-block dollar recall to show drift robustness.
6. Write a metrics table (CSV + console) and figures to ``results/``.

Run:
    python experiments/run_experiment.py

Everything is seeded, so re-running reproduces identical numbers.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

# Make ``src`` importable whether run from repo root or experiments/.
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(THIS_DIR)
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from data_generator import generate_transactions  # noqa: E402
from preprocessing import chronological_split  # noqa: E402
from baseline import BaselineFraudModel  # noqa: E402
from model import BudgetAwareFraudModel  # noqa: E402
from evaluation import evaluate_at_budget, budget_sweep  # noqa: E402
from visualization import plot_budget_curves, plot_drift_effect  # noqa: E402


BUDGET_FRAC = 0.005   # team can review 0.5% of transactions
TRAIN_BLOCKS = 4      # first 4 of 6 time blocks for training
SEED = 42


def dollar_recall_by_block(
    scores: np.ndarray,
    y: np.ndarray,
    amount: np.ndarray,
    blocks: np.ndarray,
    budget_frac: float,
) -> dict[int, float]:
    """Compute dollar recall at the given budget, separately per time block."""
    out: dict[int, float] = {}
    for b in np.unique(blocks):
        mask = blocks == b
        if mask.sum() == 0 or y[mask].sum() == 0:
            out[int(b)] = 0.0
            continue
        m = evaluate_at_budget(
            scores[mask], y[mask], amount[mask], budget_frac=budget_frac
        )
        out[int(b)] = m.dollar_recall_at_k
    return out


def main() -> None:
    results_dir = os.path.join(REPO_ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)

    print("=" * 64)
    print("Budget-aware fraud detection -- reproducible experiment")
    print("=" * 64)

    # 1. Data ----------------------------------------------------------------
    df = generate_transactions(seed=SEED)
    print(f"\nGenerated {len(df):,} transactions | "
          f"fraud rate {df['is_fraud'].mean():.3%}")

    # 2. Split ---------------------------------------------------------------
    split = chronological_split(df, train_blocks=TRAIN_BLOCKS)
    print(f"Train {len(split.y_train):,} | Test {len(split.y_test):,} | "
          f"alert budget {BUDGET_FRAC:.2%}")

    # 3. Train ---------------------------------------------------------------
    baseline = BaselineFraudModel(seed=SEED).fit(split.X_train, split.y_train)
    improved = BudgetAwareFraudModel(seed=SEED).fit(split.X_train, split.y_train)

    # Recalibrate the improved model using training-block labels (a delayed,
    # already-known signal) before applying it to the test stream.
    improved.recalibrate(
        split.X_train, split.amount_train, split.y_train,
        split.block_train, budget_frac=BUDGET_FRAC,
    )

    # 4. Score test stream ---------------------------------------------------
    base_scores = baseline.score(split.X_test, split.amount_test)
    impr_scores = improved.score_adapted(
        split.X_test, split.amount_test, split.block_test
    )

    base_m = evaluate_at_budget(
        base_scores, split.y_test, split.amount_test, budget_frac=BUDGET_FRAC
    )
    impr_m = evaluate_at_budget(
        impr_scores, split.y_test, split.amount_test, budget_frac=BUDGET_FRAC
    )

    # 5. Report --------------------------------------------------------------
    rows = []
    for name, m in [("baseline", base_m), ("budget_aware", impr_m)]:
        d = m.as_dict()
        d = {"model": name, **d}
        rows.append(d)
    table = pd.DataFrame(rows)
    csv_path = os.path.join(results_dir, "metrics.csv")
    table.to_csv(csv_path, index=False)

    print("\n--- Metrics @ alert budget = {:.2%} ---".format(BUDGET_FRAC))
    cols = [
        "model", "precision_at_k", "count_recall_at_k",
        "dollar_recall_at_k", "net_savings_at_k", "roc_auc",
    ]
    with pd.option_context("display.float_format", lambda v: f"{v:,.4f}"):
        print(table[cols].to_string(index=False))

    dr_base = base_m.dollar_recall_at_k
    dr_impr = impr_m.dollar_recall_at_k
    lift = (dr_impr - dr_base) / dr_base * 100 if dr_base > 0 else float("nan")
    print(f"\nDollar-recall lift (budget-aware vs baseline): {lift:+.1f}%")

    # 6. Sweeps and figures --------------------------------------------------
    base_sweep = budget_sweep(base_scores, split.y_test, split.amount_test)
    impr_sweep = budget_sweep(impr_scores, split.y_test, split.amount_test)

    fig1 = plot_budget_curves(
        base_sweep, impr_sweep,
        os.path.join(results_dir, "budget_curves.png"),
    )

    base_block = dollar_recall_by_block(
        base_scores, split.y_test, split.amount_test,
        split.block_test, BUDGET_FRAC,
    )
    impr_block = dollar_recall_by_block(
        impr_scores, split.y_test, split.amount_test,
        split.block_test, BUDGET_FRAC,
    )
    fig2 = plot_drift_effect(
        split.block_test, base_block, impr_block,
        os.path.join(results_dir, "drift_effect.png"),
    )

    print(f"\nWrote: {csv_path}")
    print(f"Wrote: {fig1}")
    print(f"Wrote: {fig2}")
    print("\nDone.")


if __name__ == "__main__":
    main()
