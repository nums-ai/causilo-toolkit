# Global Feature Importance

Status: Implemented. Comparative evaluation in progress.

## User workflow

- **When to use** — Rank groups of columns for a fitted tabular predictor with labeled
  validation data. Use the returned shortlist to investigate inputs or decide what to refit.
- **Why use it** — Correlated columns can carry the same signal. Keeping or masking
  them together avoids treating proxies as separate decisions.
- **What to expect** — Signed loss reductions, ranked group names and their member
  columns. Compute depends on groups, paths, donor rows and the backend. The benchmark
  tests whether the shortlist improves retained-feature decisions.

## TFM mechanism

Call `rank_groups(predict, X, y, groups, loss, background=train_donors)`
from `tfm_toolkit.tools.interpretation.global_feature_importance`. For regression,
pass a fitted `Predictor.predict` or another callable returning one numeric value
per row. For classification, pass the prepared backend's probability callable
and a scalar loss that uses its class order. In either case the callable must
preserve row order and be invariant to batch composition. The same fitted model
and inference context serve every mask.

Use training-only groups and donors. `discover_groups(training)` forms connected
components from absolute Spearman correlations at a default threshold of 0.9.
Categorical and constant columns are singletons. You can supply a domain partition
as a mapping from group names to member columns. Every column must appear once.

The tool samples coalition paths in pairs with reversed order. Each coalition
replaces all missing columns with values from a single training donor at a time
and averages predictions over the given donors before computing loss. It caches
coalition losses within each call and reuses them on later paths. Scores average
the loss reduction gained when a group enters a coalition. Negative scores are
possible and remain signed. `max_evaluations` bounds scored rows in multiples of
the validation size. `batch_rows` limits the rows passed to any prediction call.

`GroupRanking.scores` maps group names to scores in descending order.
`retained_columns()` returns the member columns in the top half of groups,
rounded up. Feature retention is a separate downstream decision. Evaluate it
with a fresh fit and an untouched test partition.

```sh
python -m tfm_toolkit.tools.interpretation.global_feature_importance.example
python -m unittest discover -s tests -p test_global_feature_importance.py
```

The example ranks `('signal', 'proxy')` first and retains both columns. The
tests check that correlated columns stay paired through perturbation, the ranking
respects its prediction budget, an invalid group partition fails, and exact
attributions conserve loss on a fixture.

## Evaluation

The [benchmark protocol](https://app.notion.com/p/42f90e8b997381a2abc8ca36938ecd34)
specifies 60 exact-oracle cases and the full TabArena v0.1 workload of 51 datasets
and 816 official splits. Fit and define groups inside official train, derive
rankings on an inner validation partition, and then refit on official train for
each retained-feature arm. Score once on official test. Keep the full model
as context and log failures and exclusions.

```sh
python -m tfm_toolkit.tools.interpretation.global_feature_importance.benchmark --seeds 30
python -m tfm_toolkit.tools.interpretation.global_feature_importance.smoke --backend causilo --device cuda
```

The proposed thresholds are nDCG@5 ≥ 0.95 against the exhaustive oracle, median
official loss ≥ 2% lower than Scikit-Explain 1.0.0 grouped permutation at the same
ranking budget, wins on ≥ 60% of eligible datasets, official loss within 1% of
SAGE 0.0.6, and p95 ranking latency ≥ 30% below SAGE. Measure and report the
comparisons by backend, including dataset-paired uncertainty and split coverage.
The latency includes grouping and ranking, with retained-feature retraining
reported separately.

## Sources & license

- [SAGE](https://github.com/iancovert/sage) is a method reference. Toolkit
  independently implements coalition sampling and cache reuse. The pinned
  [SAGE baseline](https://github.com/iancovert/sage/tree/v0.0.6) runs as a
  separate Python dependency under its upstream terms.
- [Scikit-Explain](https://scikit-explain.readthedocs.io/en/latest/notebooks/permutation_importance_tutorial.html)
  is the grouped permutation baseline. Invoke the pinned package as a separate
  dependency under its upstream terms.
- The exact regression fixtures are generated from original code. The
  [pinned TabArena manifest](https://github.com/autogluon/tabarena/blob/34e00135ce99d9cfd53275319a1855a40b14e43d/packages/tabarena/src/tabarena/benchmark/task/metadata/sources/data/TabArena-v0.1_tasks_metadata.csv)
  identifies datasets with individual OpenML terms. Intended publication is
  aggregate metrics and reproduction configuration. Keep row-level predictions
  and evaluation caches in the controlled environment.
- Local model modes use `causilo-code`, `causilo-1.5-weights`, `kumo-code`,
  `kumo-weights`, `tabpfn-code` and `tabpfn-3.5-weights` from the project's
  [licensing registry](../../../../docs/licensing.md). The TabPFN owner must
  provide an approved local checkpoint. Benchmark mode does not fetch TabPFN weights.
