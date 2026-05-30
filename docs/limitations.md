# Limitations

This prototype is a controlled study, not a production system. Its conclusions
should be read with the following limitations in mind.

## Data

- **Synthetic data.** The dataset is generated from a known logistic mechanism.
  Real fraud has structure (networks, sequences, adversarial adaptation) that
  this generator does not capture. Results demonstrate the *method's mechanism*,
  not real-world effect sizes.
- **Engineered drift.** Concept drift is imposed by interpolating coefficients
  across time blocks. Real drift is messier and not guaranteed to be smooth or
  monotonic.
- **Independent transactions.** Transactions are drawn independently; there is
  no account-level history, no entity graph, and no temporal autocorrelation
  beyond the block structure.

## Modeling

- **Simplified recalibration.** The drift-adaptive step is a transparent
  per-block score scaling estimated from already-known labels. It is a
  stand-in for, not an implementation of, a full online learner with realistic
  delayed-label dynamics.
- **Uniform review cost.** Expected-loss ranking is value-optimal under uniform
  review cost. Real review costs vary (some cases take longer) and capacity is
  queued, which would change the optimal rule.
- **No threshold uncertainty.** Probability estimates are treated as point
  values; calibration error and its effect on expected-loss ranking are not
  modeled.

## Evaluation

- **Single synthetic scenario.** Numbers come from one data-generating process
  and one seed family. They are reproducible but not externally validated.
- **Label availability.** Real systems receive labels with delay and partially
  (only reviewed or charged-back items are confirmed). The experiment assumes
  labels are available for evaluation, which overstates how cleanly performance
  can be measured online.
- **No statistical significance testing** across many seeds or datasets; the
  reported lift is illustrative of direction and rough magnitude.

## Scope

- The prototype deliberately addresses **one** narrow question (budget-aware
  ranking under drift). It is not a general fraud platform and omits feature
  pipelines, monitoring, model governance, and deployment concerns entirely.

See `future_work` in the README for how each limitation could be addressed.
