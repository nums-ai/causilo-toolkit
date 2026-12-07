# Regression Prediction Intervals

Status: Proposed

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
