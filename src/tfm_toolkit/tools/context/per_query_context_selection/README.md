# Per-Query Context Selection

Status: Reference implemented; GPU pilot measured. Full adoption evaluation pending.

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
  on official held-out TFM benchmarks remain pending; the generated-data GPU
  smoke above measures worse quality and latency than cached global context.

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
published-in-repo numbers use generated data only. Causilo's
[pinned model license](https://huggingface.co/nums-ai/causilo-1.5/blob/4ca2275bae85014a19422e8c18fcf8f24c5c14e1/LICENSE)
permits noncommercial research/benchmarking and scholarly communication of
compliant research outputs; commercial/production use and hosted model
services require a separate license. This branch uses local research inference
and distributes independent tool code and aggregate research measurements,
without model components. Kumo/TabPFN execution and output terms remain to be
verified for their actual selected modes; no full-suite publication is claimed.

The selector, synthetic tables, and offline label-mean backend are
implemented in this repository. The optional local adapter calls the installed
Causilo package. See `causilo-code` and `causilo-1.5-weights` in the
[shared registry](../../../../../docs/licensing.md#shared-registry). The original
table below uses generated data and the offline backend. The GPU pilot later
in this document also uses generated data and the pinned Causilo checkpoint.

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
smaller than the cap return all rows.

Pass `embedding_columns=(...)` for benchmark-provided embedding dimensions;
they use cosine distance, are excluded from numeric/categorical distances,
and must be finite. All-zero vectors match each other and have distance one
to a nonzero vector. `text_weight` is the third explicit modality weight.
All three new policies accept `eligibility=query_to_boolean_mask`: the
callback sees one query feature Series and returns one boolean per training
row. Apply the same metadata-derived rule to every arm, including global
context. No eligible rows raises an error. Full-suite metadata wiring remains
pending; the GPU pilot currently assumes every training row is eligible.

`FixedContext` implements seeded proportional stratification with one slot per
class and the same cap/coverage semantics. `LeafContext` is an optional
independent equal-weight CatBoost leaf-match implementation requiring
`catboost==1.2.10`; its model must be fitted freshly on each inner training fold
when tuning. Model-backed validation of that policy is pending.

### Explicit classification probabilities

`Causilo.prepare_proba` returns a prepared callback producing a DataFrame in
the model's actual `classes_` order and the exact query index. It validates
finite probabilities and shares the opt-in resident-reuse guard. It does not
change the ordinary point-Series backend contract.

For query-specific contexts, `ProbabilityPredictor` uses the existing shared
`Predictor` selection, grouping and materialization path, then returns the
declared class-column order:

```python
from tfm_toolkit.tools.context.per_query_context_selection import ProbabilityPredictor

predictor = ProbabilityPredictor(
    backend=Causilo("classification", device="cuda", mode="light"),
    classes=task_classes,
    context_policy=MixedFeatureContext(1024, classification=True),
).fit(X_context, y_context)
probabilities = predictor.predict_proba(X_query)
```

Declare classes from task metadata, independently of held-out labels. A class
absent from an eligible context receives explicit zero mass; unknown provider
classes, invalid probability rows, or index changes raise errors. Duplicate
query indices are preserved. `predict` returns class labels. Run the small
offline probability example with `python -m tfm_toolkit.tools.context.per_query_context_selection.example --task classification`.
This contract path is CPU tested; checkpoint-backed classification measurement
is still pending.

### GPU regression and classification pilot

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
Packed NUMS source and installed wheels may omit `.git`; pass the submission's
frozen commit via `--code-revision`. The runner requires that revision before
inference and hashes the actual imported package source tree. A checkout also
records tracked changes and rejects a conflicting declared revision.

Use `--task binary` or `--task multiclass` for a generated classification
smoke and an explicit classifier checkpoint with `--checkpoint`. Bundles
declare `task_type` and class codes in metadata; their actual task determines
the prediction path. All capped TFM arms use the same class-coverage rule.
Classification saves complete probability vectors for official 1-AUROC/log
loss and calibration rescoring, and matched-neighbor kNN uses class frequencies
on exactly the same selected rows. Pools fitting the budget use the resident
full-context path rather than refitting identical contexts per request.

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

For approved held-out data, replace `--smoke` with `--bundle DIR`.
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
Classification labels are encoded using task-declared class order before CSV
export; original classes remain in metadata, avoiding CSV type inference
changing class identity. The exporter also saves a source-derived inner plan
using Data Foundry's `validation_split`, preserving group/unit/time/gap rules.
It refuses random inner fallback when temporal/grouped role identities are
missing, and independently checks every group/unit boundary and time ordering.
With `--include-leaf --select-baseline`, the benchmark freshly fits fixed,
mixed-feature and supervised leaf selectors on that declared inner split,
scores single-query requests and saves `inner-selection.json` before outer
evaluation. It does not use outer-test error to choose the baseline. Modality
weight tuning beyond the default weights remains acceptance work.
It saves original positions and explicitly declares its row-hash encoding.
The manifest's pinned SHA256 and both ordered row hashes must match before
any bundle is written. The pinned manifest independently contains 4,000 rows
and 2,000 unique partitions across 142 datasets (1,037 binary, 409 multiclass,
554 regression partitions); duplicate modes have matching ordered hashes.

```sh
python -m tfm_toolkit.tools.context.per_query_context_selection.prepare_split \
  --dataset concrete_compressive_strength --repeat 0 --fold 0 \
  --manifest /path/to/split-results.csv \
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

The portable [NUMS smoke manifest](nums-smoke.yaml) uses the approved
`tabular-eval-runtime:v1` image and read-only
`causilo-1-5-checkpoints:v1` input. The measured image's TabArena environment
has torch 2.15.0/scikit-learn 1.9.1, but no Causilo SDK and Data Foundry 0.0.5.
[portable_smoke.py](portable_smoke.py) installs hash-verified Causilo 1.5.1 and
Data Foundry `0.0.6.dev20261130213201` wheels plus psutil 7.2.2 into a private
job overlay. It never mutates the shared environment. Data Foundry is an
Apache-2.0 runtime dependency; SDK wheel hashes are recorded in the receipt.
Only the two reviewed CC BY 4.0 pilot datasets are downloaded through the
pinned Data Foundry collection; model weights remain on the read-only input.
The driver attempts matched generated direct/resident runs and official
Concrete/Blood Transfusion K=256 runs, preserving phase failures and logs.
These runs still do not cover the complete adoption protocol.

From the isolated committed checkout, preview the exact frozen command, then
repeat it without `--dry-run`. The outer timeout bounds the job to 900 seconds
with a 30-second termination grace period. The source commit must match the
preview's committed source:

```sh
context_revision=$(git rev-parse HEAD)
nums submit --target studio --gpus 1 \
  --manifest src/tfm_toolkit/tools/context/per_query_context_selection/nums-smoke.yaml \
  --dry-run -- /usr/bin/timeout --kill-after=30 900 \
  /opt/tabular-eval/runtime/controller/bin/python -I \
  /workspace/src/tfm_toolkit/tools/context/per_query_context_selection/portable_smoke.py \
  --code-revision "$context_revision"
```

Check `squeue --me` before submitting and retain the returned request/job ID.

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

[inner_validation.py](inner_validation.py) selects the strongest baseline
using declared inner folds and fresh predictor factories. It validates
training-side positions, disjoint rows, group boundaries and strict temporal
ordering. Callers remain responsible for the benchmark's temporal gaps and
calendar policy. It records each candidate's inner-fold errors and resolves
ties by stable name; its score uses geometric mean official error across the
declared inner folds. It never receives outer-test labels. Model-backed
end-to-end integration is pending.

Recompute saved pilot measurements without a model or GPU:

```sh
python -m tfm_toolkit.tools.context.per_query_context_selection.rescore_pilot \
  predictions.csv --output cpu-rescore.json
```

This checks paired query identity, finite outputs, request completeness and
latency validity, and records the prediction artifact's SHA256. The original
job 4524 artifact contains the four TFM arms; later runner revisions also save
the matched-neighbor kNN control predictions (its timing is not measured).

[metrics.py](metrics.py) scores regression Series and classification
probability DataFrames whose columns exactly match explicit model classes.
It rejects misaligned rows, invalid probabilities and unknown labels. Binary
positive class is `classes[1]`; class codes are encoded explicitly before
calling scikit-learn so sorted-label conventions cannot silently reorder
columns. Binary one-class test folds are reported as undefined. Classification
uses `scikit-learn==1.9.1` for official AUROC/log loss and additionally reports
sum-over-classes Brier score and 15 equal-width confidence ECE. These helpers
have CPU contract evidence, not completed model/backend coverage.
Install that optional scorer with `python -m pip install scikit-learn==1.9.1`.

### Run ledger and remaining acceptance work

Checked 2026-12-08 KST. The implementation is isolated from PR #3; no merge
or deployment has been performed.

| Job/request | Terminal evidence or current state | Finding |
| --- | --- | --- |
| Direct `sbatch` attempt | Rejected before job creation | Managed Studio submission is required. |
| 4518 / `62250a136ad549dfad0f868d9c76f778` | Failed 1:0, 17 seconds | Fixed uppercase Causilo mode spelling. |
| 4524 / `c5fe099cf2ef4390aab636613a4ffe73` | Completed 0:0, 84 seconds | Generated-data H100 smoke; negative quality/latency result above. Saved predictions independently rescored on CPU. |
| 4536 / `e5f980886f204edeba132b309e34cbf2` | Failed 127:0, 15 seconds | Scheduler selected node-03; node-05 host-local checkout/runtime absent there. |
| `5a559ccbea174a138423b36733524f03` | Rejected, no job | Frozen portable preview changed; a fresh preview was reviewed before the next request. |
| 4552 / `65fd69aadb864884adcfbdf1c94992c3` | Failed 1:0, 42 seconds | Direct script launch let the tool's `selectors.py` shadow the Python standard-library module. Probe manifest now uses isolated Python mode (`-I`); a launch regression check covers this failure. No model inference attempted. |
| 4561 / `57f3380afa464c2281ec9fe208d214b6` | Completed 0:0, 41 seconds | Fixed portable CPU runtime probe at `1440dab`; measured the interpreter/dependency versions used above. |

The successful smoke used installed Causilo 1.5.1 from source commit
`5caa7c834fdd9ab3ceaf51d4bdb30d50b1b769f1`, torch 2.14.1 and the offline
cached Causilo 1.5 revision `4ca2275bae85014a19422e8c18fcf8f24c5c14e1`.
The cached regression weight SHA256 is
`0f4e40f1ca671dd5d85cbb159e7e638606274f02bc73cdf861265a10fedbf3be`;
config SHA256 is `489670f1c479fa4aa49e77cf1080ae9f8899cad1ecf9dac3215dca77f243da97`.
These cache checks supplement the original run receipt; the first runner
revision did not hash its auto-resolved checkpoint in-process. Later runner
revisions accept an explicit checkpoint and record both hashes.

The Concrete Compressive Strength official r0/f0 bundle is prepared through
Data Foundry `0.0.6.dev20261130213201`; no successful official model benchmark
has run yet. Attribution: Yeh, I. (1998),
[Concrete Compressive Strength](https://doi.org/10.24432/C5PK67), UCI Machine
Learning Repository, CC BY 4.0. No real-data per-row predictions or weights
are distributed in this repository.

Blood Transfusion official r0/f0 also exports successfully with both ordered
hashes matching, original classes `No/Yes` encoded as `0/1`, and a Data Foundry
inner plan of 398 fit / 100 validation rows. Attribution: Yeh, I. (2008),
[Blood Transfusion Service Center](https://doi.org/10.24432/C5GS39), UCI Machine
Learning Repository, CC BY 4.0. This is input/plan evidence, not model accuracy.

The pinned split manifest SHA256 is
`9d384edf87b010b02bd1317e30c2b88db378b9d8d73558256f5c651c5b855d84`.
Its concrete r0/f0 ordered train/test hashes match the Data Foundry export;
this proves that partition's identity, not the remaining 1,999 partitions.

Outstanding acceptance work includes a portable runnable Causilo environment,
resident-refit GPU measurement, ordered-hash verification and model evaluation
of all 2,000 partitions, integrated inner-selected baselines,
classification probabilities and calibration reporting, eligibility metadata,
Default sensitivity, 1,000-query amortization and per-regime memory/throughput,
and separately verified Kumo/TabPFN workflows and external references. The
current reference retrieval has not demonstrated any adoption threshold.
The Goal must remain active until the full criterion is supported by evidence.
