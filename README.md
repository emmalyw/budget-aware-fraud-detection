# Budget-Aware Fraud Detection

Cost-sensitive transaction fraud detection under a fixed investigator alert
budget, with drift-adaptive threshold recalibration. A reproducible research
prototype on synthetic transaction streams.

## Project Overview

Production fraud-detection teams cannot review every flagged transaction. They
operate under a hard **alert budget**: investigators can only manually inspect a
small fraction of transactions per day (often well under 1%). Yet most
fraud-detection studies optimize ranking metrics such as ROC-AUC at a free
threshold, which does not reflect this operating reality.

This prototype studies a narrow, concrete question: **given a fixed alert
budget, how should we rank transactions to maximize the fraud *value* recovered
— not just the fraud *count* — and how do we keep that performance stable as
spending behavior drifts over time?**

## Research Problem

- Fraud is rare (~1% here) and fraudulent transactions tend to be larger, so
  catching the most fraud *cases* is not the same as recovering the most fraud
  *dollars*.
- Review capacity is fixed, so the decision is fundamentally "which top-k
  transactions do we inspect?" rather than "which exceed probability p?".
- Transaction patterns drift over time, so an operating point chosen on old
  data slowly degrades.

The prototype compares a standard baseline against an improved method that is
explicitly designed around the budget constraint and the drift.

## Why This Topic Matters

Misallocating a fixed review budget has a direct cost: a system that spends its
quota on many small frauds while missing a few large ones recovers fewer
dollars and erodes trust. Aligning the model's objective with the actual
operational constraint (a budget) and the actual quantity of interest (dollars
at risk) is a small change in framing with a measurable effect, and it is
broadly relevant to risk, abuse, and anomaly-triage systems beyond payments.

## Repository Structure

```
budget-aware-fraud-detection/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── src/
│   ├── data_generator.py     # synthetic transaction stream with drift
│   ├── preprocessing.py      # chronological train/test split + scaling
│   ├── baseline.py           # logistic regression, probability ranking
│   ├── model.py              # gradient boosting, expected-loss ranking + recalibration
│   ├── evaluation.py         # budget-aware metrics (dollar recall, precision@k, ...)
│   └── visualization.py      # comparison + drift figures
├── experiments/
│   └── run_experiment.py     # end-to-end reproducible experiment
├── docs/
│   ├── methodology.md
│   ├── limitations.md
│   └── research_positioning.md
└── tests/
    └── test_basic.py
```

Running the experiment also creates a `results/` directory with a metrics CSV
and figures.

## Installation

Requires Python 3.10+.

```bash
git clone <your-fork-url>
cd budget-aware-fraud-detection
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
```

## Quick Start

```bash
# Run the full experiment (a few seconds; writes results/ and figures)
python experiments/run_experiment.py

# Run the tests
python tests/test_basic.py        # or: pytest -q
```

## Methodology Summary

- **Data.** A synthetic, time-ordered transaction stream with class imbalance,
  heavy-tailed amounts, larger-than-average fraud amounts, and concept drift
  across time blocks (the feature→fraud relationship shifts over time). Fully
  seeded. See `docs/methodology.md`.
- **Split.** Chronological train/test split (train on earlier blocks, test on
  later ones) to avoid leaking future information — the realistic streaming
  setup.
- **Baseline.** L2-regularized logistic regression that ranks by predicted
  fraud probability with a single static cutoff.
- **Improved method.** Gradient-boosted classifier that (1) ranks by
  **expected monetary loss** `P(fraud) × amount` so the fixed budget is spent on
  the highest-dollar risk, and (2) applies a lightweight **drift-adaptive
  recalibration** of the per-time-block operating point.
- **Metrics.** Evaluated at a fixed alert budget: precision@k, count recall@k,
  **dollar recall@k** (headline), and net savings@k, plus reference ROC-AUC and
  average precision.

## Example Output

Representative run (`budget = 0.5%`, seed 42; numbers are reproducible):

| model         | precision@k | count recall@k | **dollar recall@k** | net savings@k | ROC-AUC |
|---------------|-------------|----------------|---------------------|---------------|---------|
| baseline      | 0.525       | 0.120          | 0.420               | $38,216       | 0.874   |
| budget_aware  | 0.505       | 0.116          | **0.457**           | $41,619       | 0.854   |

Dollar-recall lift of the budget-aware model over the baseline: **≈ +8.8%** at
the same review budget. Notably, the budget-aware model has slightly *lower*
ROC-AUC and count recall — it deliberately trades catching more small frauds
for catching more fraud *dollars*, which is the right objective under a budget.
This illustrates why the choice of metric matters. Figures
`results/budget_curves.png` and `results/drift_effect.png` show the tradeoff
across budgets and over time.

## Limitations

This is a controlled study on synthetic data with a simplified recalibration
mechanism and equal review costs. See `docs/limitations.md` for the full list
and the assumptions that would need testing on real data.

## Future Work

- Validate on public benchmarks (e.g. the IEEE-CIS / European card datasets).
- Replace block-level recalibration with a true online estimator using
  delayed-label arrival.
- Add per-transaction review costs and capacity queues.
- Compare against learning-to-rank and cost-sensitive boosting objectives.

## Disclaimer

This is a **research prototype** built for study and demonstration. It uses
only synthetic data, makes no claims of production readiness or real-world
deployment, and should not be used as-is for any operational fraud decisioning.
