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
  for full-suite adoption remain unverified; the measured GPU/official pilots
  below do not establish the declared quality and latency thresholds.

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
weights and per-row real-data predictions out of the repository. Published aggregate numbers use generated data and the two explicitly
attributed CC BY 4.0 official pilot datasets below. Causilo's
[pinned model license](https://huggingface.co/nums-ai/causilo-1.5/blob/4ca2275bae85014a19422e8c18fcf8f24c5c14e1/LICENSE)
permits noncommercial research/benchmarking and scholarly communication of
compliant research outputs; commercial/production use and hosted model
services require a separate license. This branch uses local research inference
and distributes independent tool code and aggregate research measurements,
without model components. Kumo uses the pinned OpenMDW-1.1 model; TabPFN
uses the reviewed internal noncommercial research mode and retains its SDK
enforcement. Dataset-specific applicability still requires review before the
full suite; no full-suite publication is claimed.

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
and the full predeclared quality and latency target. Model-backed pilot results
are recorded later in this document; complete adoption evidence remains pending.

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
now exists for the Blood Transfusion pilot below. Full classification coverage
is still pending.

### Additional local backend providers

The same point/probability workflow can construct `Kumo` and `TabPFN` from
`tfm_toolkit.backends`. These providers are independently authored SDK adapters
with CPU contract evidence only; neither has a completed model benchmark yet.
They require explicit local approved checkpoints and do not ask their SDKs
to download weights. The benchmark requires a declared checkpoint SHA256 for
both, and records SDK versions, execution modes and output reductions.

| Provider | Pinned runtime/model | Execution |
| --- | --- | --- |
| Kumo | `structured-data-models==0.3.0`, Python >=3.11; Kumo Tabular v1.0.1 at `3c3e10bbdb590ace29e7026847f92db3c603096d` | Local cached fit; 8 estimators, batch size 1, seed 42; train-only schema inference. Native regression returns 999 quantiles; `mean` averages them as an approximate predictive mean, while `median` selects q500. |
| TabPFN | `tabpfn==10.3.0`; TabPFN-3.5 at `06bf2ba35c80a92a3b9abb436b99cf49e7a0365e` | Local `fit_with_cache` by default; 8 estimators with auto scaling disabled, one preprocessing worker, seed 42; regression uses the SDK mean. Preserve the official v3.5 checkpoint filename. |

TabPFN's standard checkpoint `tabpfn-v3.5-20260909.safetensors` has SHA256
`ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3`.
Its public repository is not gated, but availability does not remove its
[noncommercial/nonproduction model and output terms](https://huggingface.co/Prior-Labs/tabpfn_3_5/blob/06bf2ba35c80a92a3b9abb436b99cf49e7a0365e/LICENSE).
The SDK's license checks remain intact. The license's biometric-processing
restriction requires an applicability decision for ancestry/voice tasks
before full-suite coverage can be claimed; those cases remain unverified.
Kumo's SDK is [Apache-2.0 at the reviewed source](https://github.com/NVIDIA/structured-data-models/tree/c4e648505c09bbd54768618223b0b8f91b296313);
its weights use [OpenMDW-1.1](https://huggingface.co/nvidia/Kumo-Tabular/blob/3c3e10bbdb590ace29e7026847f92db3c603096d/LICENSE).
TabPFN's SDK is Apache-2.0; wheel SHA256 is
`dc49b759919214c3db55dfc4c4f6b13b475bbff7a45f52f3003eae4054fcef22`.

Use the same approved bundle and budget, for example:

```sh
python -m tfm_toolkit.tools.context.per_query_context_selection.gpu_benchmark \
  --bundle /path/to/approved/bundle --backend tabpfn --device cuda --k 1024 \
  --checkpoint /path/to/tabpfn-v3.5-20260909.safetensors \
  --checkpoint-sha256 ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3 \
  --reuse-model --skip-numeric --output /path/to/fresh/result
```

For Kumo, select `--backend kumo`, provide that checkpoint's declared hash,
and record `--kumo-size` and `--regression-summary`. Preserve unsupported
schema/input-limit cases and model failures rather than substituting another
predictor. Serial refit support does not establish resident-weight speed;
that benefit must be measured per SDK/backend.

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

Studio job **4566** completed 0:0 in 8m54 on the registered image (torch
2.15.0, Causilo 1.5.1, Data Foundry `0.0.6.dev20261130213201`), frozen source
`c4a0b766cfbe27c4983cfd8dc6209e34fb89d977`. It ran matched generated
direct/resident phases and two complete official test folds at K=256. Saved
predictions reproduce the primary errors and p95 values on CPU. Table entries
are **error / warmed p95 milliseconds**; kNN timing was not measured.

| Official split / metric | Pool / test rows | Global | Fixed K256 | Mixed K256 | Matched-neighbor kNN error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Concrete r0/f0 · RMSE | 686 / 344 | 3.28005 / 38.61 | 4.79441 / 36.03 | 3.36680 / 100.59 | 13.39113 |
| Blood Transfusion r0/f0 · 1-AUROC | 498 / 250 | 0.205789 / 35.96 | 0.225044 / 38.60 | 0.226711 / 99.86 | 0.202895 |

Mixed retrieval reduces error versus fixed sampling by 29.78% on Concrete,
but is 2.64% worse than global. On Blood it is 10.17% worse than global and
0.74% worse than fixed. Mixed p95 is 2.61x/2.78x global on these folds. On the
matched generated task, resident refits reduce mixed p95 from 1968.30 to
136.81 ms (93.05%), while global resident p95 is 38.64 ms. Weight reloads are
an avoidable cost, but this does not establish the cached-global latency gate.

This is **two of 2,000 official splits**, both below the >=8,192-row regime,
and K=256 rather than the primary K=1,024. Supervised-leaf/inner-selected
strongest-baseline comparisons, Default sensitivity and other backends were
not measured in this job. No adoption threshold is established. The raw
archive process did not expose `SLURM_JOB_ID`; job 4566's request/result
artifact hashes are bound in a separate provenance receipt rather than
rewriting original measurements.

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
declared inner folds. It never receives outer-test labels. The source-plan
integration is implemented; model-backed inner selection remains unmeasured.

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
Valid probability rows may differ from unit mass by float32 roundoff. Scoring
first rejects deviations above 1e-6, then explicitly normalizes in float64 for
all arms and reports `probability_normalization=float64_rows`. Saved vectors
remain raw and declare this scoring convention. Legacy artifacts without the
field replay with their original `none` convention, preserving job 4566's
published measurements; that binary pilot's primary metric is 1-AUROC.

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
| 4566 / `ebb2d248722e4c339622626564d7f3e4` | Completed 0:0, 8m54 | Generated direct/resident and full official Concrete/Blood r0/f0 pilots completed; measured results above. |

The earlier generated smoke (job 4524) used installed Causilo 1.5.1 from source commit
`5caa7c834fdd9ab3ceaf51d4bdb30d50b1b769f1`, torch 2.14.1 and the offline
cached Causilo 1.5 revision `4ca2275bae85014a19422e8c18fcf8f24c5c14e1`.
The cached regression weight SHA256 is
`0f4e40f1ca671dd5d85cbb159e7e638606274f02bc73cdf861265a10fedbf3be`;
config SHA256 is `489670f1c479fa4aa49e77cf1080ae9f8899cad1ecf9dac3215dca77f243da97`.
These cache checks supplement the original run receipt; the first runner
revision did not hash its auto-resolved checkpoint in-process. Later runner
revisions accept an explicit checkpoint and record both hashes.

The Concrete Compressive Strength official r0/f0 bundle is prepared through
Data Foundry `0.0.6.dev20261130213201` and evaluated in job 4566.
Attribution: Yeh, I. (1998),
[Concrete Compressive Strength](https://doi.org/10.24432/C5PK67), UCI Machine
Learning Repository, CC BY 4.0. No real-data per-row predictions or weights
are distributed in this repository.

Blood Transfusion official r0/f0 also exports successfully with both ordered
hashes matching, original classes `No/Yes` encoded as `0/1`, and a Data Foundry
inner plan of 398 fit / 100 validation rows. Attribution: Yeh, I. (2008),
[Blood Transfusion Service Center](https://doi.org/10.24432/C5GS39), UCI Machine
Learning Repository, CC BY 4.0. Its complete pilot model results are recorded
under job 4566 above.

The pinned split manifest SHA256 is
`9d384edf87b010b02bd1317e30c2b88db378b9d8d73558256f5c651c5b855d84`.
Its concrete r0/f0 ordered train/test hashes match the Data Foundry export;
this proves that partition's identity, not the remaining 1,999 partitions.

Outstanding acceptance work includes ordered-hash verification and model
evaluation of all 2,000 partitions, real tuned/inner-selected full baselines
and hybrid results, complete classification/calibration and eligibility
reporting, Default sensitivity, measured 1,000-query amortization and full
per-regime memory/throughput, and official Kumo/TabPFN workflows and external
references. The portable paths, probability contracts and inner tuning are
implemented; their complete benchmark evidence is still outstanding. The
current reference retrieval has not demonstrated any adoption threshold.
The Goal must remain active until the full criterion is supported by evidence.

### Hybrid candidate and portable Kumo pilot

`HybridContext` combines mixed-feature and supervised-leaf rankings using
reciprocal ranks `w/(60+rank_mixed) + (1-w)/(60+rank_leaf)`, with deterministic
source-row ties and the same eligible pool and class-coverage rules. Each
preparation owns a fresh training snapshot. `--include-hybrid --fusion-weight
0.5` measures this prespecified candidate separately from the required baseline
set. The default weight is not an outer-test-selected result; quality and
latency are unverified. Future tuning must use only source-derived inner folds.

`nums-kumo.yaml` runs a 900-second, one-GPU generated-data diagnostic through
`portable_kumo.py`: SDK 0.3.0 (wheel SHA256
`f7e397fd312be980dfcd4a6c7b30bd99ab588171e1f0b0bd4c7d74b5645e291c`),
small v1.0.1 classifier/regressor, eight cached estimators, batch size one,
seed 42, 128 training rows, K64 and 32 held-out single queries. It checks SDK
imports before downloading checksum-pinned weights into allocation scratch.
Weights use NVIDIA's OpenMDW-1.1 license at the pinned model revision; no
checkpoint redistribution or public input asset is performed. Pass the frozen
source commit with `--code-revision`; retain `portable-kumo.json`, phase logs,
result JSON and prediction CSV. This diagnostic supplies no official-split or
large-pool evidence and cannot satisfy the adoption gate.

GPU job 4579 (`05bda7f7176d4f6fb0d6f2e9b88b47ec`, source `8cafc37`)
failed after 60 seconds before predictions: SDM target FlipSign required a CUDA
generator for CUDA tensors. SDK imports (torch 2.15.0+cu132, pyarrow 24.0.0)
and the pinned regressor load succeeded. The adapter now creates its seeded
generator on the configured tensor device; this fix needs a real-model retry.
No quality or latency result is inferred from this failure.

`--tune-selectors --select-baseline --include-leaf --include-hybrid` runs the
prespecified modality grid `(1,1,1), (2,1,1), (1,2,1), (1,1,2)` and fusion grid
`0.25, 0.5, 0.75` using fresh predictors on source-derived inner folds. The
selected mixed geometry is shared by the mixed baseline, hybrid candidate and
matched-neighbor control. Every validation prediction is a single query;
invalid boundaries or any configuration failure stop the run. Full candidate
scores and configurations are saved in `inner-tuning.json`; baseline selection
is saved separately. This is implemented and CPU-contract tested, but no tuned
real-model quality result has yet been measured. Use NUMS Pool for these longer
runs and the full official suite.

New runs time the matched-neighbor CPU control from retrieval through label
assembly and reduction, reporting warmed single-query p95 and batch32 times.
Historical saved predictions retain their original timing and normalization
conventions. Static hybrid rankers are built during setup; dynamic eligibility
may defer training until the first query requiring retrieval, so its cold cost
must be retained separately before any adoption claim.

`nums-tabpfn.yaml` and `portable_tabpfn.py` provide the corresponding bounded
research diagnostic for SDK 10.3.0 and the original TabPFN 3.5 checkpoint at
revision `06bf2ba35c80a92a3b9abb436b99cf49e7a0365e` (SHA256
`ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3`).
It tests imports before downloading the 876,027,932-byte checkpoint into
allocation scratch. The SDK's license enforcement is unchanged. This path is
restricted to the previously reviewed internal noncommercial research mode;
it does not establish license applicability for every Core2K dataset. Any
missing dependency or license/account check is retained as a failed phase,
with no provider substitution. The path has not yet executed a real model.

Kumo retry job **4584** (`6470da87c5e84f399e530558609e5612`, source
`c7e13d1`) completed 0:0 in 120 seconds on H100 80GB. SDK 0.3.0 with a private
no-deps overlay used the registered PyTorch 2.15.0 runtime; no extra dependency
was needed. Both pinned small checkpoints executed. Generated data only:
128 training rows, K64, 32 queries; eight estimators, batch one, resident refits,
seed 42. Regression uses the declared approximate quantile mean.

| Task | Global error / p95 ms | Fixed error / p95 ms | Mixed error / p95 ms |
| --- | ---: | ---: | ---: |
| Regression RMSE | 0.0518132 / 201.92 | 0.0532972 / 225.15 | 0.0559170 / 439.97 |
| Binary 1-AUROC | 0 / 77.02 | 0 / 77.88 | 0 / 230.04 |

Saved predictions reproduce both official error definitions and recorded p95
on CPU. These generated diagnostics add zero official partitions and establish
no large-pool or adoption gate. Binary zero error supplies no improvement claim.
Full quantitative Kumo suite coverage remains unverified.

TabPFN job 4588 (`d35a0a75b8a1492c9ee67bbffd03a63c`, source `a5d3730`)
failed 1:0 after 49 seconds during SDK import: `pydantic_settings` was absent.
No checkpoint download, inference, or license/account check occurred. The next
private overlay adds pydantic-settings 2.16.4 and its exact hash-locked dependency
closure (`tabpfn-overlay.lock`); shared runtime packages remain untouched.

For provided embeddings, pass `--embedding-columns`; these columns use cosine
distance and are excluded from numeric geometry. No embedding model is silently
introduced. `--amortized-requests 1000` executes actual additional warmed
requests, cycling the declared test order when necessary, and saves a separate
`amortization-requests.csv`. Setup and warmup are included in amortized cost;
repeated timing requests do not change official error weighting. This mode
requires long-run Pool resources and has not yet supplied measured evidence.

TabPFN retry **4593** (`9a102884093749afa2c068f164a6f358`, source
`5dd738b`) completed 0:0 in 128 seconds on H100 80GB. SDK 10.3.0, PyTorch
2.15.0, original v3.5 checkpoint, eight explicit estimators, fit_with_cache,
seed 42; generated 128 training rows / K64 / 32 queries. The ordinary local
checkpoint API produced both tasks without an interactive account/license
prompt; no SDK enforcement was modified. This observation does not expand
the reviewed license scope or establish support for other SDK/model versions.

| Task | Global error / p95 ms | Fixed error / p95 ms | Mixed error / p95 ms |
| --- | ---: | ---: | ---: |
| Regression RMSE | 0.0576665 / 37.51 | 0.0731297 / 37.18 | 0.0643156 / 407.41 |
| Binary 1-AUROC | 0 / 28.10 | 0 / 30.07 | 0 / 378.05 |

CPU replay verifies saved errors and p95. The base image had skrub 0.10.1;
lightgbm/einops distribution metadata was absent, but these selected modes
completed. Reusing the estimator object does not establish internal weight
reuse: the measured repeated context fits remain much slower than cached
global inference. These generated diagnostics add no official partitions and
meet no adoption threshold. Binary zero error supplies no improvement claim.

### Finite resident context-bank candidate

`ContextBank` prepares up to eight contexts from seeded training anchors using
the hybrid selector. A query routes to its nearest training anchor using mixed
feature geometry fitted on anchors only. Each stored K-row context retains the
base selector's class coverage; small anchor banks use proportional allocation
without mandatory anchor coverage when classes exceed bank size. Dynamic
eligibility is explicitly unsupported by this candidate.

`BankPredictor` eagerly prepares independent resident providers during fit,
then reuses callbacks through the unchanged shared Predictor grouping path.
The cache fingerprints complete feature/label values, schema, order and row
identity, including duplicate indices. It never evicts or exceeds the explicit
bank bound. Every source fit creates a fresh cache; no outer labels or query
peers train anchors, geometry, leaves or models. Independent resident providers
may consume more GPU memory, which must be reported alongside latency.

Use `--include-bank --bank-size 8 --candidate-arm bank`. With selector tuning,
bank fusion weights are selected with actual freshly fitted bank predictors
on source inner folds; the matched-size baseline set remains fixed/mixed/leaf.
The bank is an unmeasured candidate, introduced because observed per-query
context refits remain slower than resident global inference. CPU contracts do
not establish quality or latency. `nums-bank-smoke.yaml` measures the mechanism
on generated 8,192-row / K1,024 / 32-query data under a 900-second Studio cap.
`nums-large-pool.yaml` uses NUMS Pool for a time-bounded full official split,
tuned baselines/candidates and 1,000 actual amortization requests. Its worker
requires a reviewed dataset license and exact row hashes, and rejects source
pools outside [8,192, 200,000] rather than omitting required pool comparisons.
No real-bank or full-suite result has yet been measured.

New source exports declare their training feature schema and encode categorical
scalars before CSV serialization. Numeric-looking categories, literal `N/A`,
empty strings and missing values remain distinct; numeric columns use floating
point round-trip reading. Encoding uses no learned test statistics. Legacy
pilot artifacts retain their original numeric-only inputs and scoring.

The first real bank diagnostic, job **4604**
(`b0b84ec397634f5aa28bacc4c742c151`, source `6350f58`), completed 0:0 in
130 seconds on H100 80GB. It used generated 8,192-row / K1,024 / 32-query
regression, Causilo Light E1, and the pinned CatBoost 1.2.10 runtime. Saved
errors and p95 replay exactly on CPU. These are negative candidate results:

| Arm | RMSE | p95 ms | Setup ms | Peak allocated bytes |
| --- | ---: | ---: | ---: | ---: |
| Cached global | 0.0467259 | 37.04 | 12,570 | 2,346,132,480 |
| Fixed | 0.0483278 | 43.46 | 186 | 2,027,236,352 |
| Mixed | 0.0474094 | 104.96 | 3 | 1,367,627,264 |
| Leaf | 0.0475311 | 119.70 | 152 | 1,367,627,264 |
| Hybrid | 0.0472201 | 106.03 | 86 | 1,367,627,264 |
| Pure bank, 8 contexts | 0.8384747 | 61.77 | 26,573 | 11,948,719,616 |

The pure local bank fails quality badly and establishes no adoption threshold.
`--bank-global-fraction` is an explicit new candidate parameter: reserve
`floor(K*fraction)` seeded global rows, then fill from the anchor-local context;
class coverage takes precedence and duplicate rows never consume budget.
Zero reproduces the pure bank algorithm, while one yields one fixed context.
The next diagnostic prespecifies 0.5 to test broader training support. This
method choice uses generated development data, never official outer labels.
It remains unverified. Actual index/model preparation and memory costs must
accompany any later latency claim.

The full-manifest planner/executor exposes these entry points:

```bash
python -m tfm_toolkit.tools.context.per_query_context_selection.suite plan --help
python -m tfm_toolkit.tools.context.per_query_context_selection.suite execute --help
```

It freezes backend versions,
checkpoints, candidate configuration, approved bundle hashes, budgets, shards
and optional pilot limits. `execute` is serial and time bounded; repeated
invocation resumes only complete matching receipts, actual full test-row
counts, saved prediction/1,000-request timing artifacts and CPU-rescored
measurements. Missing bundles, failed/timeout attempts and unconfirmed attempts
remain explicit. No scheduler submission or provenance/license approval is
inferred. The planner always reports `full_success_verified=False`; external
protocol audit and numerical gates remain separate.

Before official Pool measurement, pinned Diamonds metadata and ordered split
positions were inspected without loading its data on the control machine:
r0/f0 has 35,960 training and 17,980 test rows, nine features (three categorical),
and both ordered hashes match the pinned manifest. The pinned metadata declares
MIT and cites Wickham (2016), *ggplot2: Elegant Graphics for Data Analysis*;
[upstream license](https://github.com/tidyverse/ggplot2/blob/main/LICENSE.md).
BeyondArena log-scales price; use its curated target unchanged. The alternative
Houses task labels its license only “Public”; its exact source terms remain
unresolved and it is not selected for the next run. These inspections establish
input/setup readiness, not measured official large-pool quality.

### First official eight-GPU Pool cohort

Current NUMS Pool policy allocates whole eight-GPU nodes. A one-GPU Pool
preview returned HTTP 422; the eight-GPU preview succeeded with the approved
registered image and checkpoint cache ready on both sites. Do not run the
long benchmark on Studio or allocate eight GPUs to one serial case.

`nums-large-pool.yaml` launches `pool_cohort.py` with a 24-hour process cap.
The controller verifies exactly eight available CUDA GPUs, assigns one GPU to
each independent case, uses six numerical threads and at most 13 disjoint
allocated CPUs per worker, and retains each terminal outcome. Cases are:

- Causilo Light: Diamonds r0/f0 and r0/f1, each at K256, K512 and K1,024.
- Kumo small v1.0.1: Diamonds r0/f0 at K1,024, eight estimators / batch one.
- TabPFN v3.5: Diamonds r0/f0 at K1,024, eight estimators / fit_with_cache.

Each case has an 84,000-second lifetime including setup, separate scratch/logs,
exact source/split/model checks, all official test rows, freshly fitted inner
tuning, full matched-size baselines and actual 1,000-request timing. The bank
candidate prespecifies size eight and global fraction 0.5. CPU error/p95 replay
and full request counts are checked inside the allocated worker before its
receipt can be complete; artifact hashes are retained. No data/model is loaded
on the control machine. SDK default recipes can internally preprocess or
select rows; reported context counts denote rows passed to the pinned backend,
not an unaudited assertion about its internal effective context.

Use the documented Pool profile without CPU/memory/time submission flags. The
preview assigns VESSL 108 CPU / 1,738.28 GiB RAM or Nebius 124 CPU / 1,536 GiB;
process timeouts bound this tool's run. A fresh output directory is required;
failures are retained and never automatically restarted or replaced. The
controller cleans only its own process groups on interruption or timeout.
The first cohort does not cover all 142 datasets, 2,000 splits, Default
sensitivity, external references or all backend budgets. Even complete process
receipts explicitly keep full success unverified.

The pre-launch protocol review adds Causilo's actual SDK-native capped control,
`native_fixed`, through its public `max_context=K` option. This is separate from
the independently implemented proportional stratified `fixed` arm. It retains
one prepared cache, uses the pinned SDK's class-aware per-member sampler, and
participates in the inner strongest-baseline choice. Its input is the full
eligible training pool; `context_rows` denotes the SDK per-member cap and
`backend_input_rows` records the full pool. In Default, ensemble members may
sample different K-row subsets, so report this distinction. No SDK code is
copied or modified. Other backends retain their matched stratified control.

Official source bundles restore original row IDs as DataFrame indices after
checking their ordered hashes. Geometry, leaf and hybrid ties use these IDs;
generic library calls keep input-position ties unless `tie_by_index=True` is
requested. The leaf baseline searches `(iterations,depth)` values
`(64,4), (64,6), (128,4), (128,6)` using fresh source-inner fits, before shared
leaf parameters feed hybrid/bank fusion tuning. Fixed and SDK-native controls
keep their context caches resident during inner scoring too.

The official Pool cohort requests an inner validation target of 1,024 rows
through Data Foundry's own fraction-based splitter. Whole group/time units can
exceed that target; metadata records requested and actual sizes and the source
fraction. Outer partitions are never truncated. Batch-32 timing uses ten paired
full-size batches sampled with seed42; all official test rows still receive
single-query predictions and timings, and actual 1,000-request amortization is
separate. Each outer arm starts with a fresh model instance so earlier resident
models do not inflate later arm memory; serial weight reuse within each arm
remains enabled.

`portable_large_pool.py --preflight` is an explicit short diagnostic: the full
source pool, 32 inner validation target, first32 outer queries, one batch32 and
no amortization. Result metadata declares incomplete outer coverage, and the
suite verifier rejects it as a complete split. It is used to check the revised
source/native-control path on Studio before the long Pool allocation. Pool
scratch uses a unique session outside results; model downloads and source
bundles are not uploaded with score artifacts.


Small official folds retain every held-out row exactly once for quality scoring.
If a fold has fewer than 30 queries, the benchmark cycles its official query
order for additional timing requests only. `latency-requests.csv` records the
complete timing sequence; CPU replay verifies its first requests match the
quality artifact and recomputes p95 from all timed requests. Quality weights and
outer partitions are unchanged. This covers the 30 official garments-worker
folds with 17–24 test rows identified in the pinned source-plan audit.

The optional tool-local `external_tabdpt.TabDPTReference` and
`external_benchmark` measure TabDPT 1.3 as a separate external model. SDK 1.3.2
and the Apache-2.0 `Layer6/TabDPT` 1.3 checkpoint are pinned in the provider.
Native retrieval is explicitly enabled (`context_reduction="retrieval"`, L2);
its default subsampling mode is not used. The provider fits the full source
pool and accepts K at prediction, with training-only categorical encoding and
native scaling/PCA/large-class behavior. Native source-ID ties, class coverage
reservation and dynamic eligibility masks are unsupported and disclosed. This
path has CPU contracts and a generated GPU smoke (job4647, detailed below).
Official external-reference comparisons remain unmeasured.


`nums-tabdpt.yaml` / `portable_tabdpt.py` provide a 900-second, one-GPU Studio
smoke in `tabular-eval-runtime:v1`. The private hashed dependency overlay pins
FAISS 1.12, OmegaConf 2.3 and a compatible Hugging Face Hub; framework NumPy,
packaging and PyYAML come from the immutable registered image. No shared
installation is modified. This smoke runs generated 2,048-row training pools
with 32 queries: regression K256/512/1024 and binary/multiclass K1024, eight
estimators, seed42, compile disabled and flash enabled. One batch32 timing and
CPU score/p95 replay are saved per case. Actual1000 amortization is disabled
for this diagnostic. Pass the exact frozen commit with `--code-revision` when
launching the portable controller; archived sources have no `.git` directory.
Weights are checksum-verified and retained only in allocated scratch.


Studio job **4647**, request `201622674f0740f3abcb9f6edfa625da`, completed
with exit code `0:0` in 201 seconds on an H100 80GB using source
`f30c34734152f1a23444839990289621be54e9ef`. All five generated TabDPT cases
passed artifact hashes, independent CPU error/p95 replay, and query peer/order
checks. Each used 2,048 training rows and 32 held-out generated queries.

| Task | K | Official metric | Error | End-to-end p95 (ms) |
| --- | ---: | --- | ---: | ---: |
| Regression | 256 | RMSE | 0.0512794 | 206.827 |
| Regression | 512 | RMSE | 0.0507498 | 206.314 |
| Regression | 1,024 | RMSE | 0.0514729 | 207.191 |
| Binary | 1,024 | 1-AUROC | 0 | 192.709 |
| Multiclass | 1,024 | Log loss | 0.0106459 | 197.078 |

Native compilation was disabled and flash attention enabled, with eight
ensembles and seed 42. The immutable base supplied Torch 2.15.0 and NumPy 2.5.5;
private dependencies included TabDPT 1.3.2, FAISS CPU 1.12.0, OmegaConf 2.3.0,
ANTLR 4.9.3 and Hugging Face Hub 1.33.0. These are external-model operability
measurements. They do not compare against cached-global Causilo or evaluate an
official split. No weights or prediction artifacts are published in Git.


The same portable TabDPT controller accepts official datasets with `--dataset`,
`--repeat`, `--fold`, a reviewed `--license` URL and optional `--budgets`.
It exports the pinned DataFoundry partition, checks both ordered row hashes,
evaluates every held-out row once, saves at least 30 separate latency requests,
and runs ten paired batch32 samples plus exactly 1,000 actual amortization
requests per budget. No outer query limit or diagnostic subset is used. Large
cases belong on allocated Pool workers; choose one bounded budget for a short
Studio verification. External-model results remain separate from the controlled
selector comparison.

For example, the source temporal `garments_worker_productivity/r21f0` partition
has 749 training rows and 17 test rows. Its source is the UCI
[Productivity Prediction of Garment Employees dataset](https://archive.ics.uci.edu/dataset/597/productivity),
licensed CC BY 4.0 (Imran, Rahim and Ahmed, 2021;
[dataset DOI](https://doi.org/10.24432/C51S6D)). The pinned BeyondArena curation
uses lagged features and the original daily split; the worker does not rebuild
or randomize it. A bounded worker command adds:

```text
--dataset garments_worker_productivity --repeat 21 --fold 0 --budgets 1024
--license https://archive.ics.uci.edu/dataset/597/productivity
```

This is a temporal, small-fold verification, not evidence for the primary
large-pool adoption gate. Official results are pending until a checked run is
recorded here.
