# Research Positioning

## Relation to the broader research field

This prototype sits at the intersection of three well-studied areas in applied
machine learning: **imbalanced classification**, **cost-sensitive learning**,
and **learning under distribution shift / concept drift**. Each is mature on its
own, but they are usually studied separately and against threshold-free ranking
metrics. The contribution here is to combine them around a single, realistic
operating constraint — a fixed human review budget — and to evaluate against the
quantity practitioners actually care about: monetary value recovered, not
abstract ranking quality.

The reframing is deliberately modest and honest. Ranking by expected loss is a
textbook consequence of cost-sensitive decision theory; the point of the
prototype is not to claim a novel algorithm but to show that *aligning the
objective and the evaluation metric with the operational constraint* produces a
measurable, interpretable change — and to implement that end to end in a clean,
reproducible way.

## Practical relevance of the problem

Fixed-capacity triage is ubiquitous wherever automated scoring feeds a limited
pool of human reviewers: payment fraud, account-abuse detection, content
moderation, insurance claims, and anti-money-laundering alerts. In all of these,
the real decision is "which top-k items get human attention today?" and the cost
of misallocating that budget is concrete. A method that spends a fixed budget on
the highest-value risk, and that does not silently degrade as behavior drifts,
is directly useful to teams operating these systems. The project keeps its
claims proportionate: it demonstrates the mechanism and the tradeoff on
synthetic data, and explicitly defers real-world effect sizes to validation on
public benchmarks.

## How the prototype demonstrates technical implementation ability

- **Problem framing.** It identifies a specific, defensible gap (budget-aware,
  drift-robust value recovery) rather than restating a broad industry goal, and
  formalizes it as a top-k value-maximization problem.
- **Sound experimental design.** Chronological splitting, a fair baseline,
  seeded reproducibility, and metrics chosen to expose the count-vs-dollars
  distinction reflect careful methodology, not just working code.
- **Clean, modular engineering.** Data generation, preprocessing, models,
  evaluation, and visualization are separated into focused modules with
  consistent imports and a single source of truth for feature names; the whole
  pipeline runs from one command in seconds and is covered by tests.
- **Honest interpretation.** The improved method shows a *lower* ROC-AUC while
  recovering more fraud dollars — and the write-up explains why that is the
  correct outcome under the budget objective. Surfacing and explaining a
  counterintuitive tradeoff, rather than hiding it, is itself evidence of
  research maturity.

Taken together, the repository shows the ability to translate a research idea
into a reproducible, well-reasoned technical implementation with appropriately
scoped claims.
