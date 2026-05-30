# Methodology

This document describes the data, models, evaluation protocol, and the
reasoning behind each design choice.

## 1. Problem formulation

Let a stream of transactions arrive over time. Each transaction `i` has a
feature vector `x_i`, a monetary amount `a_i`, and a hidden binary label
`y_i ∈ {0, 1}` (fraud / legitimate). An investigation team has a fixed **alert
budget**: it can review only `k = ⌊b · N⌋` transactions out of `N`, where `b`
is the budget fraction (e.g. 0.5%).

The decision is therefore a **top-k selection** problem: choose the `k`
transactions to review so as to maximize recovered value. We define recovered
value as fraud dollars correctly flagged:

```
recovered_dollars = Σ_{i ∈ reviewed}  a_i · y_i
```

This differs from the usual probability-thresholding formulation and is the
crux of the project.

## 2. Synthetic data

`src/data_generator.py` produces a reproducible, time-ordered dataset:

- **Imbalance.** Overall fraud prevalence ≈ 1%.
- **Features.** Amount (log-normal, heavy-tailed), hour / night indicator,
  merchant risk, account age, 1-hour transaction velocity, distance from home,
  and a foreign-transaction flag.
- **Fraud mechanism.** Fraud probability is a logistic function of the features.
  The coefficients **interpolate between an early regime and a late regime**
  across time blocks, simulating concept drift (fraud tactics change: later on,
  amount and velocity matter more, raw merchant risk less).
- **Distinct fraud amounts.** Fraudulent transactions are multiplied by a
  positive bump so they skew larger. This is what makes *dollar* recall diverge
  from *count* recall and motivates expected-loss ranking.

All randomness flows from a single seed; identical seeds give identical frames
(verified in `tests/test_basic.py`).

## 3. Preprocessing and splitting

`src/preprocessing.py` performs a **chronological** split: the earliest time
blocks form the training set and the later blocks form the test set. Standard
scaling is fit on the training set only. A random split would leak future
information into training and is inappropriate for a streaming task,
particularly under drift.

## 4. Baseline

`src/baseline.py`: L2-regularized logistic regression with
`class_weight="balanced"`. It ranks transactions by predicted fraud
**probability** and uses a single static cutoff. This is a fair, commonly used
default — not a strawman.

## 5. Improved method

`src/model.py` introduces two ideas on top of a `HistGradientBoostingClassifier`
(chosen for strength without heavy deep-learning dependencies):

1. **Expected-loss ranking.** Score `s_i = P(fraud | x_i) · a_i`. Under a fixed
   budget, sorting by expected loss is the value-maximizing greedy rule when
   review costs are uniform: it directs scarce capacity toward the transactions
   carrying the most dollar risk. This is a direct application of cost-sensitive
   decision theory.
2. **Drift-adaptive recalibration.** A lightweight, per-time-block score scaling
   estimated from already-known (delayed) labels. It nudges the operating point
   so blocks with higher recent fraud value receive proportionally more of the
   budget, keeping performance steadier as the data drifts. It is intentionally
   simple and transparent rather than a full online-learning system.

## 6. Evaluation

`src/evaluation.py` computes, at a fixed budget `b`:

- **precision@k** — fraction of reviewed transactions that were fraud (count).
- **count recall@k** — fraction of all fraud cases caught.
- **dollar recall@k** — fraction of all fraud *dollars* recovered (headline).
- **net savings@k** — recovered dollars minus a per-review cost × k.

ROC-AUC and average precision are reported for reference only; they are
threshold-independent and do not capture the budget constraint.

`budget_sweep` repeats the evaluation across a range of budgets to produce the
tradeoff curves, and `run_experiment.py` additionally computes per-time-block
dollar recall to visualize drift robustness.

## 7. Reproducibility

`experiments/run_experiment.py` fixes all seeds and writes `results/metrics.csv`
plus two figures. Re-running yields identical numbers. The whole pipeline
completes in a few seconds on a laptop with the libraries in
`requirements.txt`.
