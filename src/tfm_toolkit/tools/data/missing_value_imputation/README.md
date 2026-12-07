# Missing Value Imputation

Status: Implemented first pass. Full benchmark and backend coverage pending.

## User workflow

- **When to use** — Complete numeric and categorical predictor tables from a
  separate training table with observed examples for every column. Pass only
  predictors, never downstream targets. Entirely missing training columns fail.
- **Why use it** — Reuse a supervised tabular foundation model to predict each
  missing column while retaining observed cells and training-only context.
- **What to expect** — A completed DataFrame in original row/index/column order.
  Observed scalars survive unchanged; categorical domains and categorical dtype
  survive. Missing integer columns can become floating point. Unknown query
  categories, nonfinite numbers, unsupported outputs, and lossy conversions fail.
  Quality and latency adoption targets remain unverified.

```python
from tfm_toolkit import Predictor
from tfm_toolkit.backends import Causilo
from tfm_toolkit.tools.data.missing_value_imputation import MissingValueImputer

# X_train and X_query contain predictor columns only, with matching column order.
# Install .[causilo] explicitly; checkpoint download may occur on first inference.
imputer = MissingValueImputer(
    lambda task: Predictor(backend=Causilo(task, device="cuda")), n_iter=1
).fit(X_train)
completed = imputer.transform(X_query)
```

Run the offline [example](example.py):
`python -m tfm_toolkit.tools.data.missing_value_imputation.example`.
Add `--backend causilo --device cuda` for the optional local adapter.
Factory receives `classification` for categorical/boolean columns and `regression`
for numeric columns. It must return a fresh shared `Predictor`. Causilo 1.5.1
local execution is wired; Kumo Tabular and TabPFN adapter integration is pending.
No shared Predictor or adapter contract changes are required by this tool.

## TFM mechanism

Training median/mode initializes missing predictors. In fixed input column order,
for each iteration, fit a fresh predictor on that column's originally observed
training labels, excluding the target column from features. Update only originally
missing training cells. Transform initializes with the same training defaults and
replays frozen stages in the same order, updating only originally missing query
cells. Query rows never enter context. Constant columns and single-column tables
use the training constant/median/mode without fitting a model. There is no silent
fallback on model failure. Fit stores all stages (memory grows with columns and
iterations); calling transform never refits them.

## Sources & license

This workflow and synthetic fixtures are independently implemented. Runtime Causilo
code and weights use registry entries `causilo-code` and `causilo-1.5-weights` in
[shared terms](../../../../../docs/licensing.md#shared-registry). User-supplied
backend factories remain responsible for their explicit model setup.

Benchmark references (external dependencies, no source copied into toolkit):

- [Notion protocol](https://app.notion.com/p/42f90e8b997381b59d04df8d49d77071).
- [MissBench runner](https://github.com/jacobf18/tabular/tree/d5039363df436b947ba8e4631bbd0488bb0d71d3/mcpfn/benchmark),
  pinned `d5039363df436b947ba8e4631bbd0488bb0d71d3`.
- [TabImpute weights](https://huggingface.co/Tabimpute/TabImpute/tree/53c062ee6f9376bf8f346fb3cf0d2231392f8872),
  root metadata declares Apache-2.0; confirm scope for each asset before distribution.
- [MatrixFormer+ source](https://github.com/jacobf18/tabular/blob/2cf54ac47dbcc1154b35e875b527ed0c42a9f416/mcpfn/MATRIXFORMER_PLUS_RESULTS.md),
  pinned `2cf54ac47dbcc1154b35e875b527ed0c42a9f416`.
- [TabArena v0.1 manifest](https://github.com/autogluon/tabarena/blob/34e00135ce99d9cfd53275319a1855a40b14e43d/packages/tabarena/src/tabarena/benchmark/task/metadata/sources/data/TabArena-v0.1_tasks_metadata.csv).
  Dataset-specific OpenML terms must be recorded before data use/publication.
- Mixed comparators: TabPFN Extensions v0.6.3 with model v3.5, HyperImpute
  0.1.17 with train-fitted encoding; code/model terms reviewed separately.

Pending, owner tool maintainer: pinned TabImpute/MatrixFormer source trees lack
project-level LICENSE. Clarify permission for benchmark/runtime use and any
redistribution before incorporating source or executing that external baseline.
Publish aggregate metrics and run metadata only pending asset/output review;
synthetic smoke predictions contain no user data.

## Evaluation

[Contract tests](../../../../../tests/test_missing_value_imputation.py):
`python -m unittest discover -s tests` (13 tests passed at first implementation).
[Smoke benchmark](benchmark.py):

```sh
python -m tfm_toolkit.tools.data.missing_value_imputation.benchmark \
  --backend demo --output smoke.json
# Explicit model run, inside Studio allocation:
python -m tfm_toolkit.tools.data.missing_value_imputation.benchmark \
  --backend causilo --device cuda --output causilo-smoke.json
```

This smoke is a synthetic correctness milestone, not adoption evidence. It saves
predictions/masks for CPU reevaluation and includes fit in end-to-end timing.

Frozen full success criterion: complete 462 numeric MissBench dataset-pattern
pairs (42 datasets × 11 patterns, p=.40). Columnwise masked-cell NRMSE within
2% relative of the strongest fixed TabImpute/MatrixFormer+ comparator, and warm
p95 latency at least 30% lower than the fastest comparator meeting that bar.
Report original TabImpute separately, include MatrixFormer blend fitting, use
same device/sequence, and report cold start, p95, dimensions, peak memory,
per-pattern loss and dataset-paired uncertainty. Follow upstream numeric
standardization (complete matrix before masking), mask CRC32 seed with base 0,
repeat 0, and pinned metric; do not substitute global RMSE.

Mixed audit: declare all eligible TabArena v0.1 native categorical task IDs from
schema checks before scoring (CSV categorical flags are blank). Official repeat
0/fold 0; train-only state/encoders; fixed MCAR .10/.30 and observed-feature MAR
.30, initially observed predictor cells only. Targets remain intact and hidden.
Compare categorical macro-F1 against strongest mixed imputer (+.02 required),
downstream official test loss within 1% of same backend's native-missing route
where supported, and median/mode sanity control. Preflight held-out transform
support; report failures and denominators. Preserve all observed cells and fill
all supported masked cells. Repeat/report separately on pinned Causilo, Kumo
Tabular and TabPFN modes; no pooled result substitutes for backend evidence.

No full MissBench pairs or TabArena tasks have been scored yet. Baseline quality,
latency deltas, mixed eligibility and success remain unverified.
