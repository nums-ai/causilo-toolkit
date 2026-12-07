# Regression Prediction Intervals

Status: Development — correctness implemented; adoption unverified

## User workflow

- **When to use** — You have a fitted regressor and separate labeled calibration
  rows, and need bounds around future predictions.
- **Why use it** — An interval can support decisions that depend on how wide
  the plausible range is, with calibration adapted to the selected backend.
- **What to expect** — Lower and upper bounds at a requested nominal coverage.
  Coverage is evaluated over held-out rows and reported by split regime.

## TFM mechanism

Calibrate residuals from each backend's point predictions using a held-out
subset of the official training split. When the backend can supply matching
native quantiles, evaluate a conformalized quantile path using the same split.
Use past-only calibration for temporal tasks.

## Sources & license

[Conformalized Quantile Regression](https://papers.neurips.cc/paper_files/paper/2019/hash/5103c3584b063c431bd1268e9b5e76fb-Abstract.html)
defines the quantile calibration method. Use [MAPIE 1.6.0](https://pypi.org/project/MAPIE/1.6.0/)
as an external baseline ([BSD-3-Clause](https://github.com/scikit-learn-contrib/MAPIE/blob/v1.6.0/LICENSE)).
Verify the applicable backend and individual dataset terms before running or
publishing the evaluation. See the [shared registry](../../../../../docs/licensing.md#shared-registry).

## Evaluation

Use the pinned [BeyondArena Core2K split inventory](https://huggingface.co/nums-ai/causilo-1.5/blob/ec07168e1df86ba4b008ab6c11fdc2056f1f8ffb/benchmarks/beyondarena/split-results.csv)
for all 44 regression datasets and 554 splits. Pair comparisons on identical
backend outputs and calibration rows. At nominal 90% coverage, target 87–93%
empirical coverage per supported regime and at least 5% lower scaled interval
score and mean width versus the strongest matched-coverage MAPIE baseline.
Limit serving p95 overhead to 10% and report subgroup coverage.

## First implementation (development)

The Python-first calibration API is implemented; the adoption target above is
**unverified**. Point and symmetric CQR routes reproduce MAPIE bounds on identical
saved outputs. They cannot by themselves provide a 5% improvement over the same
algorithm. No backend/route is yet recommended on quality evidence.

```python
from tfm_toolkit.tools.decision.regression_prediction_intervals import RegressionIntervals

# predictor is already fitted on proper train, excluding calibration rows.
intervals = RegressionIntervals(predictor, coverage=0.9)
intervals.calibrate(X_calibration, y_calibration)
bounds = intervals.predict(X_query)  # DataFrame: lower, upper; query index/order
```

Inputs are pandas DataFrames and aligned numeric label Series. Duplicate query
indices are supported. Caller must keep the fitted predictor frozen and ensure
calibration is disjoint from proper train and official test. The tool does not
refit a predictor, infer a regression task from labels, or verify row provenance.
Nonfinite outputs, crossed native quantiles, insufficient finite-rank support,
and empty CQR intervals are rejected. Failed calibration leaves prior state intact.

For CQR, supply `quantiles=callable` returning an aligned DataFrame with columns
`lower`, `upper`, at the fixed native 5% and 95% quantiles for 90% coverage.
It must use the same proper-train fitted model as point predictions. This is an
explicit capability contract; the tool does not synthesize native quantiles.
The current shared Causilo adapter exposes points only. Causilo-native CQR can be
replayed from saved quantiles; live quantile integration remains pending.
Kumo and TabPFN adapter integration is pending. The common point route works
with any prepared `Predictor` exposing finite numeric regression outputs.

`protocol.calibration_partition` reserves 20% inside official train with IID,
whole-group, whole-timestamp, or disjoint-group chronological rules. Minimum
support is 50 calibration rows and two calibration groups. Group-time overlap
is rejected explicitly. Record every rejection before scoring test outcomes.

Run the offline example and correctness checks:

```sh
python -m tfm_toolkit.tools.decision.regression_prediction_intervals.example
python -m unittest discover -s tests
```

For baseline parity, install `MAPIE==1.6.0`, then replay a single saved split:

```sh
python -m tfm_toolkit.tools.decision.regression_prediction_intervals.benchmark \
  predictions.csv --metadata metadata.json
```

The CSV has `partition` (`proper_train`, `calibration`, `test`), `y`, and
`prediction`; optional `lower`, `upper` provide native quantiles. Metadata must
record Git revision, model/checkpoint, config, seed, official split hashes,
execution mode, device and job ID. The evaluator reports coverage, scaled width,
90% interval score, misses, exact MAPIE parity and measured deltas. It reports
MAPIE's default asymmetric CQR separately from symmetric CQR parity. Scale is
proper-train IQR, falling back to proper-train standard deviation then 1 when
below 1e-12. Test data never fits a correction or selects deployment coverage.

This replay is a correctness benchmark, not the full adoption evaluation.
Dataset-equal aggregation, paired uncertainty, prespecified supported slices,
matched-coverage curves, and all-backend serving measurements remain required.
The final comparison must include the strongest qualifying fixed comparator,
including asymmetric MAPIE CQR, rather than selecting symmetric CQR for a win.

### Implementation sources and output terms

The order statistic and CQR correction are independently implemented from the
methods; no upstream code or fixtures are incorporated. MAPIE 1.6.0 is an
optional external benchmark dependency under BSD-3-Clause. The offline example
and tests generate synthetic data with NumPy and use no model weights.
Research pilots may report aggregate metrics and provenance, excluding model
weights and raw source datasets. Dataset and model permissions must be verified
for each pilot and for the full inventory. The shared model registry above does
not grant a blanket license for all datasets or execution modes.

### Locally scaled research candidates

An optional `scale=callable` returns a strictly positive, finite, aligned Series.
The callable must be fixed using proper train or frozen model outputs before
calibration labels are examined. Scores divide by scale and query corrections
multiply by scale. The replay benchmark prespecifies native P95-minus-P05 width
as this scale, floored at 1e-6 times proper-train target scale, for point and CQR
candidates. These are native uncertainty routes, separately labeled from plain
point conformal. They remain experimental and have no measured adoption claim.
Serving measurements must include any inference needed to compute scale; a
callable that predicts native bands again can exceed the overhead budget.
