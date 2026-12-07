# Per-Query Context Selection

Status: Reference implemented; GPU pilot measured. Full adoption evaluation pending.

Development branch: `codex/context-selection-tool`, based on
`7298e17a1b3a0b32458431c3c008e7572b51177f`. This branch adds a real GPU
regression pilot. It does **not** establish the Core2K adoption criterion.

### Mixed features and class coverage

```python
from tfm_toolkit.tools.context.per_query_context_selection import MixedFeatureContext

policy = MixedFeatureContext(1024, classification=True)
predictor = Predictor(backend=backend, context_policy=policy)
predictor.fit(X_context, y_context)
predictions = predictor.predict(X_query)
```

`MixedFeatureContext` uses train-only median imputation and interquartile
numerical scaling, plus categorical mismatch. Numerical squared distances and
categorical mismatches are averaged within each modality and weighted equally
by default. Tune the explicit modality weights only on inner training folds.
Missing categories match each other. Infinite numeric values are rejected.
Ties use original row position, so preserve ordered manifest row IDs. Each
query is selected independently of other queries and all test labels.
Classification reserves each class's best-ranked row, then fills remaining
slots by rank. A class count above the cap raises an explicit error. Pools
smaller than the cap return all rows. The current policy assumes every
training row is eligible; query-specific availability filtering and text
embedding cosine distance remain required before full-suite acceptance.

`FixedContext` implements seeded proportional stratification with one slot per
class and the same cap/coverage semantics. `LeafContext` is an optional
independent equal-weight CatBoost leaf-match implementation requiring
`catboost==1.2.10`; its model must be fitted freshly on each inner training fold
when tuning. Model-backed validation of that policy is pending.

### GPU regression pilot

Install the Causilo extra and run on an allocated GPU:

```sh
python -m tfm_toolkit.tools.context.per_query_context_selection.gpu_benchmark \
  --smoke --backend causilo --device cuda --pool-rows 512 --k 64 \
  --queries 32 --output /path/to/fresh/result-directory
```

The pilot compares resident global and fixed-budget contexts, numeric and
mixed retrieval through the existing `Predictor`, plus uniform kNN on the
identical mixed-neighbor sets. The fixed arm prepares its context once.
Retrieval timing includes selection, context materialization and backend
preparation for every single-query request. Predictions are saved in
`predictions.csv`; `result.json` records RMSE, warmed single-query p95,
batch-32 wall times, setup, versions, Git state, device and Slurm job ID.
These are development measurements, not the official quality gate.

The first Causilo Light smoke completed as Studio job **4524** on an H100 80GB,
seed 42, 512 generated training rows, K=64, 32 held-out queries, commit
`ecdb14f4c26c84ec09b4a7f921093180dd95986c`. Global RMSE was 0.047630 and p95
43.21 ms; fixed RMSE 0.047665 and p95 37.92 ms; mixed retrieval RMSE 0.049467
and p95 537.28 ms. This is a **negative performance result**. Numeric retrieval
RMSE was 0.050275 and p95 560.86 ms; matched mixed-neighbor kNN RMSE 0.891250.
The default adapter prepared fresh model instances for each context. Add
`--reuse-model` to test the opt-in serial resident-weight refit path. This mode
invalidates prior prepared prediction closures when a context is replaced;
use separate backend instances for simultaneously prepared contexts. Defaults
retain the previous independent-context behavior. Both global/fixed arms
reported batch-versus-single prediction differences, which remain disclosed.

For approved held-out regression data, replace `--smoke` with `--bundle DIR`.
The bundle contains `train.csv`, `test.csv`, and `metadata.json`. CSVs share
feature columns and contain the target (default `target`). Metadata must
contain `dataset`, pinned `revision`, `split_id`, `partition`, and `license`.
The runner preserves the supplied split, hashes the files, and requires at
least 30 query rows. Bundle identity alone does not verify official ordered
train/test hashes; the pilot explicitly marks it ineligible for gate claims.
Never use a resampled IID split to stand in for a grouped or temporal split.

The remote-only [split exporter](prepare_split.py) loads a named Data Foundry
BeyondArena task at the pinned collection revision, verifies its container,
and preserves an official repeat/fold. Supply the reviewed dataset license.
It saves original positions and explicitly declares its row-hash encoding;
matching the published manifest encoding remains a separate check.

```sh
python -m tfm_toolkit.tools.context.per_query_context_selection.prepare_split \
  --dataset concrete_compressive_strength --repeat 0 --fold 0 \
  --license https://doi.org/10.24432/C5PK67 --output /path/to/fresh/bundle
```

On node-05, read `/home/dooho/AGENTS.md` and activate
`/opt/gpu-studio/use.sh`. Current managed Studio policy rejects direct
`sbatch`; use `studio submit --dry-run` then `studio submit` with a wrapper
around [studio.sbatch](studio.sbatch). Set `TFM_CHECKOUT`, `TFM_PYTHON` and
`TFM_OUTPUT` in that wrapper, and write output under `$NUMS_RESULT_DIR`.
Check `squeue --me` before submission; keep one outstanding job from this
chat. Request one GPU and a time limit. Studio currently assigns six CPUs on
node-05. Preserve the job ID and asset lease and inspect `sacct` to completion.
Long/full sweeps belong on the documented NUMS Pool route.

### Frozen adoption protocol (Notion #38)

Source: [Per-Query Training Context Selection](https://app.notion.com/p/42f90e8b997381d7a4a0e98413ffcf87),
read 2026-12-08 KST. This supersedes the synthetic demonstration's adoption
scope; the synthetic acceptance check below remains a mechanism control only.

- All 142 BeyondArena Core2K tasks and 2,000 unique official partitions, with
  K=256, 512, 1,024. Resolve through Data Foundry; verify ordered train/test
  row hashes. Preserve IID/group/time boundaries and any per-query eligibility.
  Fit all preprocessing and retrieval on official training rows only.
- Pin Causilo 1.5 Light, seed 42, classifier/regressor checkpoints; repeat
  quality with Default. Global reference uses its published 200,000-row cap;
  retrieval uses the official full training fold. Also compare a matched
  source pool when the fold exceeds that cap.
- Same-backend global (fastest supported resident KV-cache path), matched-size
  stratified/static sample, exact mixed-feature kNN (including supplied text
  embeddings), and supervised CatBoost 1.2.10 leaf similarity. Select the
  strongest capped baseline using boundary-respecting inner validation and
  fresh fits, never outer-test error. TabDPT-1.3 is a separate external model;
  attention-guided TabPFN-3 is a resource/checkpoint-dependent reference.
- Official loss: 1-AUROC binary, log loss multiclass, RMSE regression. Within
  each dataset average paired log error ratios, then weight datasets equally
  and exponentiate. Clip zero errors at 1e-12. Report paired dataset-bootstrap
  95% intervals, wins, calibration, coverage, failures and exclusions.
- Global parity uses the full suite and requires upper CI <=1.01. On the
  predeclared >=8,192 eligible-row regime at K=1,024, matched-selector error
  ratio must be <=0.97 with upper CI <1; dataset-weighted p95 latency ratio
  against cached global must be <=0.70. Never silently discard failed models
  or substitute another predictor to pass the paired gate.
- At least 30 paired warmed raw-row-to-transferred-result single-query
  requests per split on the same hardware, including transforms, search,
  assembly and serialization/network time where applicable. Report index
  build, cache warm-up, peak memory, wall time amortized after 1,000 requests,
  batch-32 throughput and latency separately. Verify retrieval is independent
  of query order and batch peers.
- Run separately for Causilo, Kumo Tabular and TabPFN with pinned versions,
  modes, capabilities and exclusions. No aggregate result substitutes for
  separate backend evidence.

Pinned [dataset manifest](https://huggingface.co/nums-ai/causilo-1.5/blob/ec07168e1df86ba4b008ab6c11fdc2056f1f8ffb/benchmarks/beyondarena/dataset-results.csv)
and [split manifest](https://huggingface.co/nums-ai/causilo-1.5/blob/ec07168e1df86ba4b008ab6c11fdc2056f1f8ffb/benchmarks/beyondarena/split-results.csv);
data revision `2ecfe882ccfb814fc27c4de10a64ceefd5d7655c`.

The CPU-only [evaluator](evaluate.py) implements paired dataset-weighted ratios
and deterministic bootstrap intervals from saved split measurements. It
requires complete manifest coverage for a numerical pass, rejects mismatched
ordered row hashes, and retains attempted/failed counts. Its report always
states that numerical gates do not prove provenance, inner validation,
licensing, cache fairness or backend coverage. It is not a full-suite runner.

```sh
python -m tfm_toolkit.tools.context.per_query_context_selection.evaluate \
  --manifest split-results.csv --measurements measurements.csv --output gates.json
```

Measurement columns are `dataset`, `split_id`, `backend`, `mode`, `k`, `status`,
`eligible_rows`, `candidate_error`, `global_error`, `baseline_error`,
`candidate_p95_ms`, `global_p95_ms`, `query_requests`, `train_row_sha256`, and
`test_row_sha256`. Status `ok` means the model returned valid measurements;
record model failures with a different status rather than dropping the row.

## User workflow

- **When to use** — You have a labeled context table and unlabeled query rows,
  want a fixed row budget per query, and have finite numeric features where
  nearby rows are meaningful. Use full context when those distances are a
  poor guide or numeric values are missing.
- **Why use it** — Each query can draw different labeled examples from the
  same pool. A shared static sample can miss examples relevant to a query.
- **What to expect** — `Predictor(context_policy=NearestContext(n_neighbors=k), ...)`
  passes `k` labeled rows to the backend for each query and returns one
  prediction per query in input order. The offline evaluation shows lower
  error on a synthetic local signal and higher runtime. Quality and latency
  on a real TFM are pending.

The [example](example.py) compares full context with per-query selection.
Run it after installing the toolkit.

```sh
python -m tfm_toolkit.tools.context.per_query_context_selection.example
```

### Use your own data

Install the local Causilo backend with `python -m pip install -e '.[causilo]'`
from the repository root. Causilo downloads its checkpoint on first use.
See the [checkpoint terms](../../../../../docs/licensing.md#shared-registry).

Save labeled rows in `context.csv` and rows to predict in `queries.csv`.
Both files need the same feature columns. Include the target column, here
`outcome`, in the context file only. The output contains one prediction per
query, in the input order.

```python
import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.backends import Causilo
from tfm_toolkit.tools.context.per_query_context_selection import NearestContext

X_context = pd.read_csv("context.csv")
y_context = X_context.pop("outcome")
X_query = pd.read_csv("queries.csv")
predictor = Predictor(
    backend=Causilo("regression", device="cpu"),
    context_policy=NearestContext(n_neighbors=3),
)
predictor.fit(X_context, y_context)
predictions = predictor.predict(X_query)
print(X_query.assign(prediction=predictions).to_string(index=False))
```

Set the task to `"classification"` to return class labels. Set `n_neighbors`
between 1 and the number of labeled rows. For Causilo classification, the
selected rows must contain at least two classes. Use a larger budget or omit
the context policy for full-context prediction when needed.

## TFM mechanism

A TFM conditions predictions on labeled rows supplied at inference time.
`fit` stores the labeled context and prepares
[training-standardized numeric distance scales](__init__.py). Each
`predict` call chooses nearby rows separately for each query, keeps all
original feature columns, and batches queries with the same selected
context. The backend prepares one predictor per distinct context in that
call.

## Sources & license

New selectors, evaluator, exporter and GPU pilot are independent repository
implementations. No upstream implementation code or model weights are copied
into this tool. The optional supervised selector executes CatBoost 1.2.10
as a dependency ([source and terms](https://github.com/catboost/catboost/tree/v1.2.10)).
Data Foundry is an external benchmark dependency; record its exact installed
version and the pinned BeyondArena revision with each bundle. Dataset terms
must be checked per task before use/publication. Keep downloaded datasets,
weights and per-row real-data predictions out of the repository. The current
published-in-repo numbers use generated data only. Causilo checkpoint-backed
aggregate publication and all Kumo/TabPFN execution modes remain subject to
the maintainer's intended-use terms recorded in the shared registry; this
branch makes no full-suite publication claim.

The selector, synthetic tables, and offline label-mean backend are
implemented in this repository. The optional local adapter calls the installed
Causilo package. See `causilo-code` and `causilo-1.5-weights` in the
[shared registry](../../../../../docs/licensing.md#shared-registry). The recorded results use
generated data and the offline backend. Checkpoint-backed publication is
pending review of the intended use by the tool maintainer.

## Evaluation

Run the [reference benchmark](benchmark.py) after installation.

```sh
python -m tfm_toolkit.tools.context.per_query_context_selection.benchmark
```

The benchmark compares three policies on the same 32 held-out queries with
seed 42. It reports mean absolute error (MAE), rows per context, and median
batch runtime including fit, selection, and prediction. The offline gate requires at least 50%
lower MAE than the stronger full or static baseline on a synthetic local
signal and zero error within numerical tolerance on a constant-target control.

| Policy | Context rows per query | Local signal MAE | Constant target MAE |
| --- | ---: | ---: | ---: |
| Full context | 128 | 1.0907 | 0 |
| Static sample | 8 | 1.0721 | 0 |
| Per-query selection | 8 | 0.0665 | 0 |

The offline run passed with Python 3.12, NumPy 2.5.5, pandas 3.1.2, and five
repeats per policy. The test verifies that selection can exploit locality on a
task designed to have it. The per-query route took longer on this workload.

With the optional Causilo extra, append `--backend causilo --repeats 1` to run
the same synthetic cases on CPU. A model adoption benchmark still needs
representative held-out datasets, a strong matched-size retrieval baseline,
and a predeclared quality and latency target. Model-backed results are pending.
