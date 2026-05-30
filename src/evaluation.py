"""
evaluation.py
=============

Evaluation metrics for budget-aware fraud detection.

Standard ranking metrics (ROC-AUC, average precision) are included for
reference, but the metrics that matter for this problem are evaluated *at a
fixed alert budget k* -- the fraction of transactions a team can review:

- precision@k        : of the k reviewed, what fraction were fraud (count).
- count_recall@k     : of all fraud, what fraction was caught (count).
- dollar_recall@k    : of all fraud *dollars*, what fraction was recovered.
- net_savings@k      : dollars recovered minus a per-review cost.

dollar_recall@k is the headline metric: a system can have high count_recall@k
yet low dollar_recall@k if it spends its budget on small frauds.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass
class BudgetMetrics:
    budget_frac: float
    k: int
    precision_at_k: float
    count_recall_at_k: float
    dollar_recall_at_k: float
    net_savings_at_k: float
    roc_auc: float
    avg_precision: float

    def as_dict(self) -> dict:
        return asdict(self)


def evaluate_at_budget(
    scores: np.ndarray,
    y_true: np.ndarray,
    amount: np.ndarray,
    budget_frac: float = 0.005,
    review_cost: float = 5.0,
) -> BudgetMetrics:
    """Evaluate a scoring under a fixed review budget.

    Parameters
    ----------
    scores
        Ranking score per transaction (higher = inspect first).
    y_true
        Binary fraud labels.
    amount
        Transaction amounts (dollars at risk).
    budget_frac
        Fraction of transactions that can be reviewed (the alert budget).
    review_cost
        Cost in dollars of manually reviewing one transaction. Used for
        net_savings only.

    Returns
    -------
    BudgetMetrics
    """
    n = len(scores)
    k = max(1, int(np.floor(budget_frac * n)))

    # Top-k transactions by score (the ones a team would review).
    order = np.argsort(-scores, kind="stable")
    topk = order[:k]

    caught = y_true[topk]
    caught_count = int(caught.sum())
    total_fraud_count = int(y_true.sum())
    total_fraud_dollars = float(amount[y_true == 1].sum())

    recovered_dollars = float((amount[topk] * caught).sum())

    precision_at_k = caught_count / k
    count_recall = caught_count / total_fraud_count if total_fraud_count else 0.0
    dollar_recall = (
        recovered_dollars / total_fraud_dollars if total_fraud_dollars else 0.0
    )
    net_savings = recovered_dollars - review_cost * k

    # Reference ranking metrics (threshold-independent).
    auc = roc_auc_score(y_true, scores) if total_fraud_count else float("nan")
    ap = average_precision_score(y_true, scores) if total_fraud_count else float("nan")

    return BudgetMetrics(
        budget_frac=budget_frac,
        k=k,
        precision_at_k=precision_at_k,
        count_recall_at_k=count_recall,
        dollar_recall_at_k=dollar_recall,
        net_savings_at_k=net_savings,
        roc_auc=auc,
        avg_precision=ap,
    )


def budget_sweep(
    scores: np.ndarray,
    y_true: np.ndarray,
    amount: np.ndarray,
    budget_fracs: list[float] | None = None,
) -> list[BudgetMetrics]:
    """Evaluate dollar/count recall across a range of budgets."""
    if budget_fracs is None:
        budget_fracs = [0.001, 0.0025, 0.005, 0.01, 0.02, 0.05]
    return [
        evaluate_at_budget(scores, y_true, amount, budget_frac=bf)
        for bf in budget_fracs
    ]


if __name__ == "__main__":
    from data_generator import generate_transactions
    from preprocessing import chronological_split
    from baseline import BaselineFraudModel

    data = generate_transactions()
    split = chronological_split(data, train_blocks=4)
    model = BaselineFraudModel().fit(split.X_train, split.y_train)
    scores = model.score(split.X_test, split.amount_test)
    m = evaluate_at_budget(scores, split.y_test, split.amount_test)
    print(m.as_dict())
