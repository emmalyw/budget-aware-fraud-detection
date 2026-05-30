"""
baseline.py
===========

Baseline fraud detector: L2-regularized logistic regression ranking
transactions by predicted fraud *probability*, with a single static threshold.

This represents the common default approach. Its two weaknesses, which the
improved model in ``model.py`` addresses, are:

1. It ranks by probability, ignoring transaction amount. Under a fixed review
   budget that means it may spend the budget catching many small frauds while
   missing fewer, larger ones (lower dollars saved).
2. Its threshold is fixed for all time, so it degrades as the data drifts.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


class BaselineFraudModel:
    """Logistic-regression baseline that scores by fraud probability."""

    def __init__(self, C: float = 1.0, seed: int = 42) -> None:
        # class_weight='balanced' is a mild, standard concession to imbalance;
        # we keep the baseline reasonable rather than a strawman.
        self.clf = LogisticRegression(
            C=C,
            class_weight="balanced",
            max_iter=1000,
            random_state=seed,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaselineFraudModel":
        self.clf.fit(X, y)
        return self

    def score(self, X: np.ndarray, amount: np.ndarray | None = None) -> np.ndarray:
        """Return a ranking score per transaction.

        The baseline ignores ``amount`` and ranks purely by P(fraud).
        """
        return self.clf.predict_proba(X)[:, 1]


if __name__ == "__main__":
    from data_generator import generate_transactions
    from preprocessing import chronological_split

    data = generate_transactions()
    split = chronological_split(data, train_blocks=4)
    model = BaselineFraudModel().fit(split.X_train, split.y_train)
    scores = model.score(split.X_test, split.amount_test)
    print(f"Scored {len(scores):,} test transactions")
    print(f"Score range: [{scores.min():.4f}, {scores.max():.4f}]")
