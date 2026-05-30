"""
test_basic.py
=============

Lightweight tests that double as sanity checks for reproducibility and the
core claims of the prototype. Run with:

    pytest -q

or simply:

    python tests/test_basic.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(THIS_DIR)
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from data_generator import generate_transactions, LABEL_COLUMN  # noqa: E402
from preprocessing import chronological_split  # noqa: E402
from baseline import BaselineFraudModel  # noqa: E402
from model import BudgetAwareFraudModel  # noqa: E402
from evaluation import evaluate_at_budget  # noqa: E402


def test_generation_is_reproducible():
    a = generate_transactions(n=5000, seed=7)
    b = generate_transactions(n=5000, seed=7)
    assert a.equals(b), "Same seed must produce identical data"


def test_fraud_is_rare_and_present():
    df = generate_transactions(n=20000, seed=1)
    rate = df[LABEL_COLUMN].mean()
    assert 0.0 < rate < 0.05, f"Fraud rate should be small but nonzero, got {rate}"


def test_chronological_split_has_no_overlap():
    df = generate_transactions(n=10000, seed=2)
    split = chronological_split(df, train_blocks=4)
    assert split.X_train.shape[0] + split.X_test.shape[0] == len(df)
    assert split.X_train.shape[1] == split.X_test.shape[1]


def test_models_train_and_score():
    df = generate_transactions(n=15000, seed=3)
    split = chronological_split(df, train_blocks=4)

    base = BaselineFraudModel(seed=3).fit(split.X_train, split.y_train)
    impr = BudgetAwareFraudModel(seed=3).fit(split.X_train, split.y_train)

    bs = base.score(split.X_test, split.amount_test)
    is_ = impr.score(split.X_test, split.amount_test)

    assert bs.shape == split.y_test.shape
    assert is_.shape == split.y_test.shape
    assert np.all(np.isfinite(bs)) and np.all(np.isfinite(is_))


def test_metrics_are_in_valid_ranges():
    df = generate_transactions(n=20000, seed=4)
    split = chronological_split(df, train_blocks=4)
    base = BaselineFraudModel(seed=4).fit(split.X_train, split.y_train)
    scores = base.score(split.X_test, split.amount_test)
    m = evaluate_at_budget(scores, split.y_test, split.amount_test)
    for v in [m.precision_at_k, m.count_recall_at_k, m.dollar_recall_at_k]:
        assert 0.0 <= v <= 1.0


def test_budget_aware_requires_amount():
    df = generate_transactions(n=3000, seed=5)
    split = chronological_split(df, train_blocks=4)
    impr = BudgetAwareFraudModel(seed=5).fit(split.X_train, split.y_train)
    try:
        impr.score(split.X_test, None)
    except ValueError:
        return
    raise AssertionError("Expected ValueError when amount is None")


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nAll {len(fns)} tests passed.")


if __name__ == "__main__":
    _run_all()
