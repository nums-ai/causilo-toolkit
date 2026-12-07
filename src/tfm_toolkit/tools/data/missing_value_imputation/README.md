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
  survive; a query categorical dtype gains training categories when needed for
  predicted labels. Missing integer columns can become floating point. Nonfinite
  numbers, unsupported outputs, and lossy numeric conversions fail. Observed
  query-only categories are preserved and are never added to training labels.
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
for numeric columns. It must return a fresh shared `Predictor`. Causilo 1.5.1, Kumo Tabular (structured-data-models 0.3.0), and TabPFN 3.5
(tabpfn 10.3.0) local adapters are wired. Offline adapter contracts pass;
Causilo model-backed pilot coverage is recorded below; Kumo/TabPFN remain pending. Kumo/TabPFN extras require
a Python version supported by those packages (use Python 3.12).
No shared Predictor or adapter contract changes are required by this tool.

## TFM mechanism

Training median/mode initializes missing predictors. In fixed input column order,
for each iteration, fit a fresh predictor on that column's originally observed
training labels, excluding the target column from features. Update only originally
missing training cells. Transform initializes with the same training defaults and
replays frozen training state in the same order, updating only originally missing query
cells. Query rows never enter context. Constant columns and single-column tables
use the training constant/median/mode without fitting a model. There is no silent
fallback on model failure. Fit stores the original training table, per-stage training updates, and a
completed training table. By default, transform reconstructs one predictor at a
time from exactly the frozen training context for that stage, then releases it.
Query rows never enter fitting. Set `cache_predictors=True` to retain all stage
models and avoid reconstruction only when they fit in memory. `fit_transform`
returns the training completion computed during fit without repeating inference.
All adaptation and reconstruction time is included in benchmark latency.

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
redistribution before incorporating source. External private research benchmarking
uses the separately fetched runtime; it does not imply redistribution rights.
Publish aggregate metrics and run metadata only pending asset/output review;
synthetic smoke predictions contain no user data.

## Evaluation

[Contract tests](../../../../../tests/test_missing_value_imputation.py):
`python -m unittest discover -s tests` (52 offline tests passed in bounded Studio job 4643, including optional adapter and bounded-residency contracts).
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

Full numeric coverage and adoption quality/latency gates remain unverified.
Official mixed pilot measurements and eligibility are recorded below.

### Managed Studio setup

The current node-05 scheduler rejects direct sbatch and requires managed submission.
Project previews using `nums-smoke.yaml` returned HTTP 422 `runtime_failed` in this
session. Treat that manifest route as unverified. The working submission interface
is the [source bundle builder](studio_bundle.py), which packages committed Python
source into a bounded batch; it uses worker scratch and retained NUMS output.
From a clean committed repository root:

```sh
python -m tfm_toolkit.tools.data.missing_value_imputation.studio_bundle --output /tmp/imputation.sbatch
# On node-05, after copying that file:
source /opt/gpu-studio/use.sh
studio submit --dry-run --input checkpoints=causilo-1-5-checkpoints:v1 /tmp/imputation.sbatch
squeue --me
studio submit --input checkpoints=causilo-1-5-checkpoints:v1 /tmp/imputation.sbatch
```

Check the exact ready/read-only asset hash before submission. This checkpoint
asset's manifest hash is `6aa9de3565cba6370c451a27c3f4ad3168e3b2f954ca66059d6f53c57be6e4d1`.
Managed GPU profiles select the worker and assign 6 or 10 CPUs. The current
batch requests one GPU, 32 GiB and a 15-minute limit, creates a private scratch
environment and records dependency versions and weight hashes. Use `--backend kumo`
for its pinned public local model (no Causilo input mount is required). Full
adoption runs must freeze runtime source as well as distribution version.

Initial setup failures: job 4525 used a node-local checkout and failed on node-03
before loading a model; job 4538 reached node-05 but failed while recording package
versions because the read-only environment has no pip module. Both failures were
terminal before retrying. They provide no model quality or latency measurement.

### Mixed mask operating point

`AuditMasker` in [masking.py](masking.py) independently implements MCAR 10/30%
and MAR 30%. MAR uses the first nonconstant numeric observed training predictor
as an anchor, falling back to a categorical predictor encoded in first-observed
training category order, leaves it synthetically unmasked, and calibrates a logistic intercept
on training observed-cell counts for an expected 30% overall mask rate. Freeze
mean/std/median/intercept before held-out masking. Originally missing cells are
never scored or remasked. A task without any usable nonconstant anchor fails explicitly;
record it in the audit denominator rather than substituting MCAR. Seeds for train
and test must be declared separately in the eventual audit runner. This operating
point is implemented and tested; full task scoring remains pending.

Studio retry reservation `b3247ef8b9e94c278f185d62f9937ff0` was rejected with
"needs reconciliation at begin" after its read-only dataset dry-run passed.
No new Slurm ID was returned; `nums status` rejected this lease and its retained
output directory was absent. Do not assume a model ran or create duplicate work
until the scheduler/reservation state is rechecked.

### Full numeric matrix runner

The [numeric runner](numeric_benchmark.py) consumes the pinned upstream
`openml/<dataset>/<PATTERN>_0.4/{missing,true}.npy` exports. It enumerates all 462
pairs from [missbench_manifest.json](missbench_manifest.json), records input hashes,
one cold sweep then repeated identical warm sweeps, finite completion and observed
preservation, per-column metric coverage, CUDA peak allocation and saved predictions.
It logs errors explicitly and never counts failed/unscorable pairs as completed.
It does not generate upstream masks or run the licensed comparators yet.

```sh
python -m tfm_toolkit.tools.data.missing_value_imputation.numeric_benchmark \
  --data-root /path/to/upstream/benchmark/data --backend causilo --device cuda \
  --repeats 20 --output /results/missbench-causilo
```

Use `--pilot-pairs N` only for development; its output always labels itself a pilot.
Cold sweep means first traversal in that process, not a fresh process per matrix.
No adoption pass is emitted without the separately matched comparators and mixed
backend audit. Final dataset-paired uncertainty and aggregate success evaluation
remain to be implemented. The source metadata inventory itself is factual; no
upstream mask/runtime source is incorporated.

Pinned backend preflight for the next integration: `causilo==1.5.1` local model1.5;
`structured-data-models==0.3.0` Kumo checkpoint v1.0.1;
`tabpfn==10.3.0` with explicit `ModelVersion.V3_5`, and
`tabpfn-extensions==0.6.3`. TabPFN model access requires accepted terms and provider
authentication. Kumo returns class probabilities or 999 regression quantiles,
requiring a declared point-estimate rule in its adapter. Exact checkpoint limits
and backend coverage still need model preflight. Extensions accepts encoded
float32 tables: fit categorical encoders only on training data and log unsupported
high-cardinality categorical targets rather than rounding regressor output.

### Backend input/output contracts

Install optional extras explicitly: `pip install -e '.[causilo]'`, `'.[kumo]'`
or `'.[tabpfn]'`. The example, smoke benchmark and numeric runner accept
`--backend causilo|kumo|tabpfn|demo`. Runtime construction uses identical column
order and one estimator with seed 42. See [runtime.py](runtime.py) for frozen
operating points. Shared adapter additions are additive; existing Predictor and
Causilo contracts are unchanged.

Kumo maps original target labels through explicit training-only string tokens,
then maps provider probability columns back by name; it never assumes probability
column order. Regression averages its 999 quantiles, an approximate mean fixed
before benchmarking. Its default recipe selects at most 500 columns per estimator;
this operating point uses one estimator and must report wide-table limitations.
TabPFN explicitly requests model V3_5 and numeric regression mean. Exact checkpoint
limits must be read during GPU preflight. These are local modes only.

Sources & license additions: independent wrappers call
[structured-data-models v0.3.0](https://github.com/NVIDIA/structured-data-models/tree/v0.3.0)
and [TabPFN v10.3.0](https://github.com/PriorLabs/TabPFN/tree/v10.3.0) as runtime
dependencies. Both code packages declare Apache-2.0. Model weights and outputs
follow `kumo-weights` and `tabpfn-3.5-weights` in the shared registry separately.
TabPFN model download requires provider authentication and accepted model terms;
the adapter does not bypass that gate. No provider source was copied into toolkit.

### Current evidence checkpoint

CPU suite: 52 tests passed in bounded Studio job 4643 at `31d37ef`, including preservation, training-only context, masks,
categorical round trips, model sessions, official scoring and data/split integrity.
A synthetic runner fixture and installed-wheel imports/manifests were also checked.

Numeric saved-prediction pilot coverage is **1/462 for Causilo, Kumo, original
TabImpute, MatrixFormer+ and the cold CPU HyperImpute reference**; TabPFN has zero.
Causilo and Kumo each have **3/102 mixed masks**, all three patterns on task
363612, independently reevaluated from saved predictions after Studio job 4620.
All observed values are preserved and supported cells filled. The MAR30 downstream
loss increase exceeds the 1% guard for both backends (Causilo +8.50%, Kumo +5.84%);
Kumo's mean normalized loss change across these three masks is +0.0662%.
The reporter exposes both aggregate and individual-mask interpretations.
Strongest pinned mixed comparators have not run. All 34 eligible input tasks
were prepared and verified in CPU Studio job 4614; this is data coverage, not model coverage.

In matched H100 job 4630, Kumo FP32 warm p95 was 0.3830 s and AMP FP16 0.4988 s,
versus 0.02849 s for the fastest quality-qualified comparator, MatrixFormer+.
Both Kumo operating points were within the diagnostic 2% quality bar on this
single pair, but neither meets the latency target. FP32 remains the default.
All 21 saved batches per route passed independent CPU reevaluation. The payload
reported exit 0 while Slurm reported FAILED/1; that outer-workflow discrepancy
remains unresolved and is not described as a successful batch.

NUMS Pool job 3320 (request `13bbaeec529e4af1a5d9731f3590689a`, source `e09a25f`)
is queued for the complete numeric sweep. No full quality or latency gate is verified.
The numeric reporter preserves the pinned empty-mean-zero metric convention,
counts completed predictions independently of metric scorability, and lists fallback
cases separately. Ten targeted numeric contracts pass after the subsequent
saved-score verification fix; the full remote suite above predates that follow-up.

An experimental numeric-only `--kumo-compile` option uses SDM 0.3.0's private
`_compile_predict` hook with torch 2.15.0, CUDA, `fullgraph=True` and `dynamic=False`.
It keeps one compiled callable per resident model, includes lazy compilation in
cold timing, and records compiler counters. Unsupported versions fail explicitly;
the wrapper requests a full graph without enabling error suppression. Eager FP32
remains the default. Studio job 4643 completed cleanly at `31d37ef` with payload
exit 0 and all 84 saved batches independently CPU verified across eager Kumo,
compiled Kumo and both fixed comparators. On the same H100 and single pinned pair,
compiled warm p95 was 0.230659 s versus eager 0.393508 s (41.38% lower), with
NRMSE 0.958373 versus 0.958344. Cold time rose from 5.785 s to 139.146 s;
peak allocated CUDA memory was 979,753,984 versus 913,434,624 bytes.
MatrixFormer+ p95 was 0.062749 s in this run: compiled Kumo is still 3.676 times
slower and misses the target. Compiler counters show four unique graphs and an
empty graph-break counter, but also internal unimplemented diagnostics; preserve
those raw counters rather than asserting every internal operation compiled.

Jobs 4549, 4575, 4580 and 4585 completed; failed setup attempts 4560 and 4563 are terminal.
None of those jobs remains outstanding. TabPFN real-model preflight,
full comparator execution, matched-device latency and paired uncertainty remain
open. TabPFN requires accepted model terms and authentication; no TabPFN runtime
credential was registered in NUMS at the current preflight.

## Mixed-type runnable audit

For the full Causilo/Kumo run on NUMS Pool, use `nums-mixed.yaml` and
`pool-mixed.sh`. The workload prepares and verifies all 34 official input tasks,
then dynamically assigns 68 backend/task units to eight device owners with four
disjoint CPU cores each. Every task keeps all three masks, all rows/features and
20 warm repeats. Methods run in the order native, median/mode, HyperImpute
unsupported preflight, toolkit; each completed method is flushed immediately.
Each backend/task child has a two-hour deadline and the whole application has a
six-hour deadline. Termination kills the child process group and retains partial
results. A global deadline stops model work three minutes before the application
cutoff to reserve aggregation time; execution journals use atomic replacement.
Expensive tasks start first; source rows, features and repeats are never
silently reduced to fit a deadline.

The aggregate binds each child's Git commit, input preparation, pinned manifest,
package versions and operating point. It keeps 102 expected masks per backend,
adds explicit failed/timed-out/not-started rows, preserves completed partial
records and rejects duplicate results. A killed child cannot inherit another
child's provenance validation. The separate reports distinguish accounted-for
work, completed reconstruction, paired downstream loss and adoption success.
Extensions is omitted from execution until accepted-provider access is verified,
and remains missing in the comparator report. This full two-backend run does not
substitute for the pending TabPFN and strongest-comparator work.

From a clean committed checkout, preview the exact full-workload command, then
repeat it without `--dry-run` after input readiness is confirmed:

```sh
TFM_SOURCE_COMMIT=$(git rev-parse HEAD)
nums submit --target pool --gpus 8 \
  --manifest src/tfm_toolkit/tools/data/missing_value_imputation/nums-mixed.yaml \
  --dry-run -- env TFM_TOOLKIT_COMMIT="$TFM_SOURCE_COMMIT" \
  timeout --kill-after=120 21600 bash \
  src/tfm_toolkit/tools/data/missing_value_imputation/pool-mixed.sh
```

The explicit `--pilot-task-id` controller option is for an orchestration smoke
only and keeps the aggregate marked partial; the full Pool launcher never sets it.

Install the isolated official-scoring environment with
`pip install -e '.[imputation-audit,causilo]'`. It pins OpenML 0.15.1,
AutoGluon core 1.6.4b20261109 and pandas 2.3.3; the ordinary pandas 3.x development
environment is not the official scorer environment. Optional comparator extra:
`'.[imputation-extensions]'`. Run dataset preparation on an approved isolated CPU
worker with declared resource bounds, after checking each dataset's recorded use
terms. The following defaults cover all 34 eligible tasks:

```sh
python -m tfm_toolkit.tools.data.missing_value_imputation.mixed_data \
  --output /results/tabarena-inputs --cache /scratch/openml
python -m tfm_toolkit.tools.data.missing_value_imputation.mixed_benchmark \
  --data-root /results/tabarena-inputs --output /results/mixed-causilo \
  --backend causilo --device cuda --repeats 20
```

Repeat the same inputs/masks on Kumo and TabPFN. `--task-id` and `--pattern` select
explicit pilots; defaults retain the full 102-mask denominator. The preparer
checks dataset ID/version/MD5 metadata, native schemas, target separation and
official repeat-0/fold-0 split positions. It hashes the actual downloaded source,
split vectors, row order and all prepared files. The audit verifies this bound
preparation before scoring. Train-only median/mode and the backend's native-missing
route accompany toolkit and scoped comparator routes. Imputers never receive
downstream targets. Predictions and completed tables are retained for CPU reuse.

The audit uses the official AutoGluon label cleaner fitted only on training targets
and `scorer.error`: ROC AUC loss is 1-AUC, alongside log loss and RMSE. Backend
probabilities carry explicit class labels and are reordered before scoring.
Categorical macro-F1 is averaged over masked held-out categorical columns, with
per-column denominators retained. Dataset-level and per-mask results remain
available; the final threshold aggregation is awaiting clarification.

### Pinned comparator preflight

- **HyperImpute 0.1.17:** its public plugin `_fit` is a no-op and `_transform`
  calls `fit_transform` on its argument. It cannot supply a frozen held-out mixed
  reference; the audit records `unsupported` without fitting test rows. It remains
  applicable to numeric full-matrix comparison. Exact code revision:
  [cbc4cc9](https://github.com/vanderschaarlab/hyperimpute/blob/cbc4cc9c5f7ab11eb2596d2e6331a7284dcfbe78/hyperimpute/plugins/imputers/plugin_hyperimpute.py),
  MIT; wheel SHA256 `a856fa2b07592e9edbf69d4370d426b10e75487e2f28923970b6f5bbf391429b`.
- **Extensions 0.6.3 / TabPFN V3_5:** the independent wrapper uses observed masked
  training categories encoded contiguously, stored training reference, fixed seeds,
  t=1e-9 and 10 permutations. It restores observed input scalars. Published routing
  counts NaNs differently before/after target filtering; affected categorical
  columns are recorded as unsupported. Categories routed to regression or invalid
  categorical outputs are never rounded into a claimed categorical success.
  [Pinned unsupervised runtime](https://github.com/PriorLabs/tabpfn-extensions/blob/v0.6.3/src/tabpfn_extensions/unsupervised/unsupervised.py)
  (Apache-2.0 code; underlying model terms apply). No runtime was silently patched.

The code and tiny CPU contracts do not prove full comparator coverage. Failures,
unsupported cases, reconstruction and downstream status are reported separately.

### Resolved backend identity

Benchmark factories enable opt-in provenance capture: actual checkpoint/config
file SHA256, installed Python-source tree SHA256, exact package version, resolved
model configuration and TabPFN inference guards. Hashes are cached by file path,
size and modification time within a run. Provider package pins are checked when
capturing; an unresolved checkpoint fails explicitly. This changes no ordinary
Series prediction contract. A prepared backend optionally exposes named class
probabilities through `PreparedPrediction.predict_proba` for downstream auditing.

### Studio milestone

Job 4549 completed on an H100 with source commit `76e621e`, Causilo 1.5.1,
checkpoint revision `4ca2275bae85014a19422e8c18fcf8f24c5c14e1`, torch 2.15.0,
Python 3.12.3. Synthetic smoke: all four saved prediction batches preserve every
observed query scalar and fill every supported missing cell. Re-evaluation from
saved predictions gives masked RMSE 0.589377 versus 1.557434 for train median/mode
on identical data/masks (62.16% lower). Cold call 14.073 s; warm p95 5.973 s over
three calls. This is a synthetic milestone, not a MissBench/TabArena result or a
matched-device comparative latency claim. Full adoption coverage remains zero.

The real official-scorer CPU preflight at `ace6aca` passed using AutoGluon
core/common/features 1.6.4b20261109 and pandas 2.3.3: 1-AUC=0, multiclass log
loss=0.22839300363692283, and RMSE=1 on explicit synthetic controls. The real
Parquet mixed runner completed toolkit/median/native control routes and correctly
excluded HyperImpute. CPU-only check used one thread, a 30-CPU-second/8-GiB virtual
memory cap, 1.42 seconds wall time and 193 MiB peak RSS. This is scorer and dataflow
verification, not an actual TabArena task result.

### Explicit weight-sharing sessions

The current benchmark operating point uses `BackendSession` to retain one model
per backend/task across a sweep. A prepared callback captures its copied training
reference and restores that reference with the provider's public `fit` before use
when another context has become active. Fitting and prediction share a lock;
previously prepared callbacks remain correct after later fits. All context refits
remain inside end-to-end timing. Causilo/Kumo reuse existing weights on repeated
fit; TabPFN's per-context categorical positions are explicitly refreshed.
`--no-weight-reuse` on numeric/synthetic runners selects the independent-estimator
mechanism control. Session instance/refit counts are recorded. CPU contracts cover
old-context restoration, input mutation, concurrent calls and option-profile
mismatches; real-model parity/timing validation is still required before claiming
an efficiency benefit.

Studio official-data pilot job 4560 stopped before model inference because the
worker lacked ensurepip. Retry 4563 successfully created the private uv environment,
loaded the GPU/checkpoint setup and passed 32 CPU contracts, then exposed an OpenML
0.15.1 cache API mismatch before any task was prepared. The loader now uses the
pinned public root-cache setter and configures scratch/cache locations before
OpenML import. Both failed jobs are terminal; neither contributes audit coverage.

The Studio generator now clones the exact pushed commit inside the allocation;
push the source before submission. It uses a private scratch environment, fixed
runtime packages, a 15-minute one-GPU/32-GiB request and records the installer and
resolved dependency versions. On workers without uv, it verifies the official
uv 0.12.23 Linux release archive before extracting its binary into scratch.
[uv release](https://github.com/astral-sh/uv/releases/tag/0.12.23) (MIT/Apache-2.0)
is an external bootstrap dependency, not incorporated source.

For entirely unobserved training columns, the public imputer still fails by default.
Callers may explicitly provide `empty_column_values={column: prior}`; no synthetic
labels or supervised fit are created for that column, and its use is recorded.
The numeric MissBench operating point declares zero as the empty-column prior
because that track uses complete-matrix upstream standardization; this also
matches the conventional reference's zero-column initialization. It uses only
the masked matrix to detect the empty column. Mixed auditing declares no such
prior and retains explicit unsupported-column failures.

The extended real CPU scorer/dataflow preflight at `533e621` also passed OpenML
0.15.1 scratch-cache initialization and the same official loss controls (1.29 s,
205 MiB peak RSS). The loader's root-cache API is now exercised against the real
pinned package before retrying an allocated model job.

Session hardening now requires integer seeds so reference restoration cannot
redraw mutable/random transforms. Kumo retains CPU labels in prepared callbacks
and creates target tensors only during activation. TabPFN 10.3's default built-model
cache is disabled; its explicit session binds public in-memory `ModelSpecs` after
the initial load, retains original checkpoint paths for provenance, and asserts
that subsequent fits preserve the loaded network objects. Per-context categorical
positions are copied and refreshed under the lock. These paths remain subject to
real-model parity preflight; ordinary adapters without a session keep their
independent-estimator behavior.

Official-data pilot job 4575 completed at `c0c4c21` on an H100 with one eligible
OpenML task 363612 (airfoil, dataset 46904 v9), official repeat 0/fold 0 and MCAR10.
All toolkit, median/mode and native routes completed. Saved records report
categorical macro-F1 0.824444 versus 0.018182 for median/mode; toolkit downstream
RMSE 2.444367 versus native 2.378362 (about 2.78% higher), exceeding the 1% guard
on this pilot. Stronger pinned comparator results remain absent. This is one of
102 required masks for Causilo only, not full adoption success. Use
`evaluate_saved_mixed` to recheck the bound inputs, regenerated masks, observed
preservation, reconstruction and official loss from retained predictions on CPU.

### External numeric comparator bindings

`numeric_benchmark --comparator tabimpute --external-source /external/tabular-original
--checkpoint /external/tabimpute_001.ckpt` uses the original published checkpoint.
`--comparator matrixformer_plus --external-source /external/tabular-plus
--checkpoint /external/pinned-hf-bundle` uses both expert weights and the published
observed-blend/column-normalization policy. Set PYTHONPATH to the corresponding
external checkout's `mcpfn/src` as well as this toolkit source. Each requires a
clean exact source revision and matching checkpoint SHA256. Run separate provider
environments to avoid upstream TabPFN 6.0 versus mixed-audit 10.3 conflicts.
The original uses four published permutation preprocessors; MatrixFormer+ uses
full-context new_stable BF16 predictive means, disables cuDNN SDPA and calls the
two-pass `impute` API. Seed 0 resets Python/NumPy/Torch per matrix. All loading,
preprocessing, inference and blend adaptation are inside cold/warm timing; the
model persists across warm calls. Raw observed preservation is recorded separately
from the explicitly declared export restoration. Actual model preflight remains
required; CPU contracts alone do not establish runtime parity. Numeric CUDA runs
record the physical GPU UUID for later matched-device comparison.

Kumo synthetic Studio job 4580 completed at `73fa51e` on an H100, package 0.3.0,
large model v1.0.1. All four saved prediction batches independently preserve every
observed query scalar and fill every supported masked cell. Masked RMSE 0.503742
versus train median/mode 1.557434 (67.66% lower). Cold 9.570 s, warm p95 0.504 s
across three calls. This is synthetic evidence only; no comparative latency or
full benchmark success is claimed. Official Kumo mixed pilot job 4585 completed on the same bound airfoil split and
MCAR10 mask as the Causilo pilot. Independent CPU reevaluation verifies observed
preservation and completion, categorical macro-F1 0.827302 versus median/mode
0.018182, downstream RMSE 2.498086 versus native 2.620610 (-4.6754%). This passes
the downstream guard for one pilot mask only. Strongest named mixed comparators
and the remaining 101 masks have not been evaluated.

`python -m tfm_toolkit.tools.data.missing_value_imputation.numeric_report
--toolkit /runs/backend --tabimpute /runs/original
--matrixformer-plus /runs/blend --output /runs/comparison.json` checks matching
matrix hashes, manifests, physical GPU UUIDs and full sweep order. It reports
dataset-weighted NRMSE, per-pattern means, dataset-paired bootstrap intervals,
strongest fixed comparator and fastest quality-qualified comparator. Partial
coverage or fewer than 20 warm sweeps cannot verify the numeric latency gate.
Its numeric gate does not claim the separate mixed/all-backend success criterion.

Numeric preflight jobs 4592/4596 produced independently rechecked predictions on
EgyptianSkulls/MCAR: Causilo NRMSE 0.962414, original TabImpute 0.966200,
MatrixFormer+ 0.978810. Different setup attempts are not a completed matched run:
4592 lacked original TabImpute's required TabPFN runtime; 4594 had a dependency
resolver conflict; 4596 completed both comparator routes but Causilo cache discovery
failed with that older huggingface-hub dependency profile. All are terminal failed
jobs, even where individual saved routes verify. Current numeric CLI supports an
explicit approved Causilo checkpoint root to avoid remote cache discovery. Job
4598 ran all three on one allocation with 20 warm sweeps for the pilot pair.
Use `evaluate_saved_numeric` on retained inputs/predictions to independently
reproduce NRMSE, matrix identity, observed preservation and completion. The helper
is limited to one pair and caps CPU time and address space; full reevaluation
belongs in an isolated scheduled CPU allocation.

The matched job 4598 pilot at `e38fa87` has 21 independently CPU-verified saved
batches for each numeric method, identical matrix hashes, physical GPU UUID and
sequence. Causilo / original TabImpute / MatrixFormer+ NRMSE:
0.962414 / 0.966200 / 0.978810. Warm p95:
0.556902 / 0.358962 / 0.029520 seconds. Causilo's diagnostic NRMSE change versus
the strongest fixed comparator is -0.3919%; MatrixFormer+ is also within that
comparator's 2% quality bar and is fastest. Causilo is 18.865 times slower on this
pair, missing the requested 30%-lower-latency target. Full numeric gates remain
unverified at 1/462 coverage. Slurm reports the overall batch FAILED, exit 1,
despite every retained numeric route and CPU recheck succeeding; this end-state
discrepancy is unresolved and must not be presented as a clean job success.
No job from this chat remains outstanding at this checkpoint. Complete evaluation
and an efficiency improvement remain required. The verified checkpoint is saved
in the Notion source item; the implementation remains a draft and the Goal active.

### Full numeric Pool workflow

The [Pool manifest](nums-numeric.yaml) and [launcher](pool-numeric.sh) run the
full 462-pair matrix for Causilo, Kumo Tabular, original TabImpute and
MatrixFormer+. TabPFN 3.5 remains a separate authenticated-access preflight.
[Preparation](prepare_numeric.py) calls the clean pinned upstream downloader
and mask generator, verifies dataset IDs/patterns, and saves exact data versions,
licenses, metadata/source/input hashes and runtime versions. It uses eight
independent CPU preparation workers with four numerical threads each. Data and
predictions remain private retained inputs; publish aggregate metrics and
provenance only.

NUMS Pool reserves one whole eight-GPU node. The published profile supplies
108 CPUs/1738.3 GiB on VESSL or 124 CPUs/1536 GiB on Nebius. The workload uses
eight device owners, each bound to four disjoint CPU IDs before numerical-library
imports, with intraop=4 and interop=1. An application timeout caps the entire
workload at three hours; workspace allowance is 64 GiB. Each owner runs all four
methods serially on its own physical GPU and deterministic dataset shard. Every
dataset retains all 11 patterns and 20 warm sweeps. Sharded reports reject missing,
duplicate or inconsistent shards and verify matching physical devices per pair;
no pooled result substitutes for each backend's quantitative report.

From a clean committed submission checkout with NUMS access:

```sh
TFM_SOURCE_COMMIT=$(git rev-parse HEAD)
nums submit --target pool --gpus 8 \
  --manifest src/tfm_toolkit/tools/data/missing_value_imputation/nums-numeric.yaml \
  --dry-run -- env TFM_TOOLKIT_COMMIT="$TFM_SOURCE_COMMIT" timeout 10800 bash \
  src/tfm_toolkit/tools/data/missing_value_imputation/pool-numeric.sh
# Inspect exact source, image/input identities, site readiness and allocation.
# Then submit the identical command with --dry-run removed and retain its Request ID.
```

The explicit commit environment argument records the submitted source even when
NUMS's source archive omits `.git`. The committed manifest pins the prepared image
and Causilo input version. Private scratch contains downloaded public runtimes and
weights; retained output contains frozen data preparation, predictions, records,
comparisons, dependency/installer versions and payload exit status. Setup failures
and incomplete coverage are execution failures; a fully measured negative
adoption result is preserved as such.

### Fixed-profile provenance timing

Causilo/Kumo sessions now capture context-independent code/weight/config identity
once, then revalidate it after the sweep. Per-context fitting and inference remain
inside timing. TabPFN context-dependent configurations retain their existing
capture path. `--no-provenance-cache` selects per-prepare instrumentation as a
mechanism control. Code/asset changes during a run invalidate the provenance gate.

Studio job 4603 at `86d99dc` completed cleanly with payload exit 0. On the same
EgyptianSkulls/MCAR input/GPU and 20 warm calls, Causilo p95 was 0.410597 s with
per-prepare capture and 0.316022 s with fixed-profile capture (23.0% lower).
Independent CPU reevaluation reproduced NRMSE 0.962414 and verified preservation
and completion for all 21 batches in both runs. Post-run code/weight validation
passed. This removes measurement overhead; it does not establish the full adoption
latency target. The batched public Causilo API still executes neural passes
sequentially, so merely switching to it is not a demonstrated speedup.

The full mixed-input preflight job 4611 prepared and verified 33/34 eligible tasks.
Task 363691 exposed a disagreement between OpenML's dtype-derived categorical
indicator and its declared feature metadata. The loader now checks native roles
against the frozen declared feature schema, records omitted SDK indicators and
fits categorical dtype vocabularies only on observed training values after the
official split. Query-only observed values remain intact as objects. The mixed
runner repeats vocabulary fitting after artificial masking so hidden training
categories cannot leak through unused pandas category levels. Existing input
verification rejects unused training levels. CPU contracts exercise boolean
nominal storage, query-only categories and masked-only category removal.
`studio_bundle --track mixed-data` requests a 4-CPU/32-GiB, 45-minute CPU-only job,
prepares every eligible task and verifies every bound input/split without loading
foundation models. It does not count as model or adoption coverage.

The corrected CPU preparation job 4614 at `f0418ac` completed and verified all
34/34 eligible tasks, with no model fitting. Task 363691's omitted SDK indicator
was `Weekend`; declared OpenML feature metadata correctly retains it as nominal.
Training category levels, source files, row order, all five bound input files and
official split hashes passed verification.

[Mixed reporting](mixed_report.py) reports reconstruction/downstream coverage
separately for all 102 masks per backend, retains failure/unsupported records,
checks common mask/split identities and reports both aggregate and per-mask
interpretations of the guards. Median/mode never replaces a named mixed baseline.
HyperImpute's strict held-out exclusion records inspected source/wheel identity and
explicitly states that the runtime was not executed on held-out rows.

The standalone [HyperImpute numeric pilot](hyperimpute_numeric.py) runs by file
path in a separate older-runtime environment without installing the toolkit.
It preserves the published default search and preprocessing, uses seed/hash seed
0, a CPU-only device and two-core affinity, and declares its process-local
`multiprocessing.cpu_count` cap because RF plugins otherwise choose host-wide
joblib workers. It caps model CPU time at 600 seconds and address space at 16 GiB;
the CPU Studio job requests 8 GiB physical memory and a 15-minute wall limit.
It saves raw/exported predictions, model-search trace, code/input/version identity
and exceptions. No exception-to-zero fallback is allowed. One cold pilot is an
intermediate preflight, not complete conventional-reference coverage or p95 evidence.

HyperImpute CPU pilot job 4618 at `79dfa08` completed cleanly. Its independently
rechecked masked NRMSE is 0.969345 on the same EgyptianSkulls/MCAR input hashes;
raw observed preservation and finite completion pass. Cold call 5.594 seconds,
CPU-only, two-core affinity; no warm p95 or cross-device latency claim is made.
The [cold-reference sweep](hyperimpute_sweep.py) applies this unchanged reference
to every pinned pair in three private two-core subprocesses, with per-call
CPU/wall caps and a streaming failure-aware journal. Full reference quality and
warm timing are separate milestones; the sweep cannot certify the adoption goal.

Full conventional-reference scoring requires `hyperimpute_sweep --paired-preparation`
with the canonical Pool preparation manifest. Every missing/true array hash must
match across all 462 pairs before model execution; matching package versions or
GPU visibility alone do not prove bitwise identity. The upstream neural masks'
internal seed-42 behavior is preserved. The complete reference is pending those
canonical full-run inputs, not silently evaluated on independently sampled masks.

### Kumo precision operating points

`KumoTabular(..., device="cuda", precision="amp_fp16")` wraps both public `fit`
and `predict` in CUDA FP16 autocast, as in the
[official pinned example](https://github.com/NVIDIA/structured-data-models/blob/v0.3.0/examples/tabular/quickstart.py).
The existing `fp32` default remains explicit and separate. Numeric and mixed
benchmark CLIs expose `--kumo-precision fp32|amp_fp16`; precision is included in
session guards, operating-point metadata and checkpoint provenance. This changes
no target-column contexts or chained update order. CPU contracts verify autocast
coverage during fit, prediction and old-context restoration. No AMP quality or
latency benefit is claimed before its model-backed paired preflight.
