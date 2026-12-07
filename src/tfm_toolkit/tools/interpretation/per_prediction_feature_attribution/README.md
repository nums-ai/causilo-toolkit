# Per-Prediction Feature Attribution

Status: Exact and sampled implementations; full benchmark acceptance pending

## User workflow

- **When to use** — You need to explain one existing regression prediction
  or class probability from a fitted TFM. The explainer needs access to the
  same predictor, labeled context, and a background table for masking.
- **Why use it** — Reusing context across masked queries could make repeated
  predictions cheaper than the usual SHAP or shapiq workflow.
- **What to expect** — The output is one signed contribution per
  original input feature, plus a baseline value. The latency and fidelity
  targets are in [Evaluation](#evaluation). The exact implementation is callable; it has exponential cost and defaults
  to at most ten features. `PermutationShapley` supports wider tables; its
  accuracy and adoption measurements remain pending.

## TFM mechanism

Score batches of masked versions of the query against the same labeled context
as the original prediction. Reuse the context state when the backend exposes
it. Return signed contributions and a baseline prediction on the original
output scale. Target local Causilo 1.5, Kumo Tabular, and TabPFN 3.5 through
adapters that produce batch regression values or class probabilities. Check
that batched inference preserves the prediction used for attribution.

## Sources & license

- **Method** — [Lundberg and Lee](https://arxiv.org/abs/1705.07874) define the
  explanation target. [Covert and Lee](https://proceedings.mlr.press/v130/covert21a.html)
  inform the regression baseline. [Rundel et al.](https://arxiv.org/abs/2403.10923)
  and [their implementation](https://github.com/david-rundel/tabpfn_iml/blob/7bd39bc2e6b2f7a16602983c01086e962db45c37/tabpfniml/methods/kernel_shap.py)
  ([MIT](https://github.com/david-rundel/tabpfn_iml/blob/7bd39bc2e6b2f7a16602983c01086e962db45c37/LICENSE))
  are a related TFM reference whose game changes the context for each coalition.
  The toolkit implementation independently enumerates subsets; no upstream code is incorporated.
- **Benchmark code** — Run [SHAP 0.54.1 PermutationExplainer](https://github.com/shap/shap/blob/4f8a9c97fb0ea4ce4b3c023f7aa6e86f4780610d/shap/explainers/_permutation.py)
  ([MIT](https://github.com/shap/shap/blob/4f8a9c97fb0ea4ce4b3c023f7aa6e86f4780610d/LICENSE))
  and [shapiq 1.9.0 KernelSHAP](https://github.com/mmschlk/shapiq/blob/fc94eab6e4fe59e9e298d3e6eb6c59cb61c1c9a5/src/shapiq/approximator/regression/kernelshap.py)
  ([MIT](https://github.com/mmschlk/shapiq/blob/fc94eab6e4fe59e9e298d3e6eb6c59cb61c1c9a5/LICENSE))
  as external baselines.
- **Models, data, and outputs** — Use the [shared license registry](../../../../../docs/licensing.md#shared-registry)
  for backend terms. The tool implementer will confirm checkpoint and
  dataset-version terms before a full run and publication of aggregate
  fidelity, coverage, and latency.

## Evaluation

- **Workload** — Use all 51 [TabArena v0.1 datasets](https://github.com/autogluon/tabarena/blob/34e00135ce99d9cfd53275319a1855a40b14e43d/packages/tabarena/src/tabarena/benchmark/task/metadata/sources/data/TabArena-v0.1_tasks_metadata.csv)
  at repeat 0/fold 0, with 32 held-out queries and 32 training background rows
  per dataset. Enumerate exact Shapley values on the 18 datasets with at most
  10 original features and on small synthetic games. Use a converged
  higher-budget reference for wider tables.
- **Comparison** — Give all methods the same fitted model, context, background
  rows, and scalar output. Replace masked columns with values from the same
  donor row before preprocessing and average over donors. Compare with SHAP,
  shapiq, and the toolkit with its optimization disabled.
- **Success** — On the exact audit, reach median normalized L1 error ≤0.10,
  top-3 nDCG ≥0.95, and L1 error within 0.02 of the strongest qualifying
  baseline. At matched fidelity, reduce warm single-query p95 by at least
  30% versus the fastest qualifying baseline. Report results and completion
  against all 51 datasets per backend. Measurements are pending.

## Python usage

```python
from tfm_toolkit.tools.interpretation.per_prediction_feature_attribution import ExactShapley

# predictor is fitted. Its callable returns a finite pandas Series aligned to X.
explainer = ExactShapley(predictor.predict, X_background)
explanation = explainer.explain(X_query.iloc[[0]])
print(explanation.values, explanation.baseline, explanation.residual)
```

Pass 32 fixed training donor rows as `X_background`. The query must have one
row and identical ordered columns and dtypes (including categorical levels).
Columns are players before preprocessing;
categorical dtypes and donor-row dependence are preserved. The explainer owns
a background snapshot. Each request starts with fresh state and reports
endpoint requests and scored rows. The baseline is the mean background
prediction, and contributions sum to prediction minus baseline.

Regression works with the existing fitted `Predictor.predict`. Classification
requires a caller-bound probability callable for the class predicted on the
unmodified query, with that class fixed across every mask. The current shared
classification adapter returns labels and does not satisfy this contract.
Batching is valid only for a deterministic, row-independent scalar callable;
verify singleton/batch parity for each backend and execution mode. The default
`batch_size=1` preserves native singleton scoring. Explicit larger batches need
validation. Pass `expected_prediction=received_scalar` to `explain` to reject a
different received prediction or a changed full-coalition score.

```sh
python -m tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.example
python -m unittest discover -s tests -p test_prediction_attribution.py
python -m pip install shap==0.54.1 shapiq==1.9.0  # Python >=3.12
python -m tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.benchmark --output synthetic.json
```

The benchmark runs independent linear, interaction and near-zero fixtures with
correlated and categorical inputs, including a three-way interaction. The
primary `shap` baseline masks original columns directly and preserves SHAP
invariant donor-row and column reuse. `shap_game` is a separate Boolean
coalition control: it preserves attribution values but hides raw donor
invariants, so it cannot support the practical latency claim. All methods use
the same original-column donor game. The predeclared
budget grid is 32, 128, 500 (SHAP default), 2048; shapiq has no default budget.
Normalized L1 uses a 1e-8 floor; near-zero vectors also retain absolute L1.
Top-3 nDCG uses absolute oracle contributions as linear relevance and stable
feature-order tie breaking. Primary nDCG is the mean of dataset means;
normalized L1 is the median of dataset medians. Direction agreement uses material values >1e-8.
Each timed call includes construction, masking, prediction and attribution,
following one untimed warmup. The live workload rebinds the class for each
warm request and measures that cost, reporting `binding_ms`, `attribution_ms`
and end-to-end `elapsed_ms` separately. Request/row counts include binding;
`game_requests` and `game_scored_rows` isolate the masking game. No per-query
coalition cache survives a request.
The one-query development smoke is not a p95 or full-coverage acceptance result.

Model smoke (verified managed Studio GPU job only):

```sh
python -m tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.model_smoke --output model-smoke.json --commit FULL_SOURCE_COMMIT --source-sha256 PYTHON_SOURCE_SHA256 --execution-id NUMS_REQUEST_ID
```

### Remaining acceptance work

The pinned manifest hash and 51/18 inventory are verified. Run all
18 exact datasets, all 51 finite/coverage checks, and a separately converged
full-width reference with independent seeds and a predeclared convergence rule.
Measure warm p95, setup and memory, report by dataset and backend, and compare
the fastest qualifying baseline against the candidate. Validate all optional
backend integrations on live models, including classification and dtype parity.
Synthetic results alone cannot establish the 30% latency improvement.

Research benchmark model terms: `causilo-code` 1.5.1 and Causilo 1.5 weights
permit noncommercial research benchmarking; Kumo weights use OpenMDW-1.1;
TabPFN 3.5 permits noncommercial research/internal evaluation. See the shared
registry. Do not redistribute checkpoints or raw benchmark datasets. Dataset
permissions and toolkit source distribution licensing remain pending, owned by
the implementation lead/project maintainer respectively.

## Sampled and classification workflows

`PermutationShapley` averages explicitly seeded forward/reverse permutation
paths. It evaluates each unique coalition once per request. Set `reuse=False`
for the mechanism control; it follows identical paths and scores every visit.
This requires a deterministic, row-independent callable.

```python
from tfm_toolkit.backends.attribution import prepare_attribution_backend
from tfm_toolkit.tools.interpretation.per_prediction_feature_attribution import PermutationShapley

model = prepare_attribution_backend(
    "causilo", "classification", X_context, y_context, device="cuda", seed=42,
    use_kv_cache=True, retain_preprocessing=True,
)
query = X_query.iloc[[0]]
scalar = model.scalar_for(query)  # Bind the model's predicted class once.
result = PermutationShapley(scalar, X_background, permutations=32, seed=42).explain(query)
print(scalar.class_label, result.values)
```

The optional factory is additive and leaves `Predictor` and existing adapters
unchanged. Causilo 1.5.1 defaults to checkpoint revision
`4ca2275bae85014a19422e8c18fcf8f24c5c14e1`. TabPFN 10.3.0 requires explicit
`model_path` for an approved 3.5 checkpoint plus `checkpoint_revision`;
`fit_mode="fit_with_cache"` is an available execution mode. Kumo uses
`structured-data-models==0.3.0`, checkpoint tag v1.0.1 (resolved
`3c3e10bbdb590ace29e7026847f92db3c603096d`), and an explicit `size`
(`small` for a pilot; runtime default is `large`). Kumo regression explains
`q500`, the returned median; its `regression_output` may select q001..q999.
Do not compare this with a mean-output predictor. Kumo's recipe uses at most
500 columns per estimator; record effective coverage rather than assuming
all original columns affect each estimator. Package pins and offline contracts
do not establish live model compatibility.

## Remote full-workload reproduction

Use [tabarena_benchmark.py](tabarena_benchmark.py) in an authorized GPU Slurm
allocation, with Python >=3.12, the chosen backend pin above,
`shap==0.54.1 shapiq==1.9.0 openml==0.15.1`. It defaults to all 51 datasets,
32 official held-out queries and 20 warm repeats per operating point. A
`--dataset`, smaller `--queries` or fewer repeats labels the run as a pilot.

```sh
python -m tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.tabarena_benchmark \
  --backend causilo --backend-options '{"use_kv_cache": true, "retain_preprocessing": true}' \
  --commit FULL_SOURCE_COMMIT --source-sha256 PYTHON_SOURCE_SHA256 --execution-id NUMS_REQUEST_ID \
  --output /results/attribution-causilo.json
```

[workload.py](workload.py) verifies manifest SHA256
`856b1b73ee64d11567b965c85adb5faeadd4ad4bec346f3fe6fb8a428ee968e7`,
uses OpenML official repeat 0/fold 0/sample 0 and hashes the ordered train/test
positions as named little-endian int64 arrays. Independent sampling streams
`SeedSequence([42, task_id, purpose])` use purpose 0 for 32 train donors and 1
for 32 test queries, without replacement. Full training context is passed to
the backend; there is no silent toolkit truncation. Backend-side limits and
preprocessing belong in its recorded config.

The TabArena grid adds `2*n+1`, `2*(n+1)`, and SHAP's `20*n` auto budget to
32/128/500/2048. Infeasible budgets remain visible as method exclusions. Full
width references use independent seeds 1701/2903/4517 and coalition budgets
4096/16384/65536. At a budget, all pairs must have normalized L1 <=0.05 and
top-3 nDCG >=0.98; otherwise increase the budget. Retain nonconverged rows in
coverage and do not score them as exact fidelity. Reference agreement is an
estimate, distinct from the exact <=10-feature audit.

Results retain every one of the 51 coverage cells per backend from launch,
including failures and unselected pilot datasets. Each completed row is saved
atomically. Dataset-balanced fidelity and matched latency comparison helpers
are in [evaluation.py](evaluation.py); incomplete/unpaired coverage must not
support an acceptance claim. One-query smoke measurements are insufficient
for p95. Separate model setup, class binding, reference computation, warm
request timings, scored rows, requests and process/GPU memory.

### Studio submission

On node-05, activate `/opt/gpu-studio/use.sh` and check `squeue --me`. Current
Studio requires managed submission, not direct `sbatch`. Bash submissions
start on any eligible worker and do not see node-05 home paths. The committed
[nums-smoke.yaml](nums-smoke.yaml) uses the immutable `ts-eval-runtime:v1`
environment and packages source for workers. From the repository root:

```sh
nums submit --target studio --gpus 1 \
  --manifest src/tfm_toolkit/tools/interpretation/per_prediction_feature_attribution/nums-smoke.yaml \
  --dry-run -- timeout 900 bash src/tfm_toolkit/tools/interpretation/per_prediction_feature_attribution/studio_smoke.sh FULL_SOURCE_COMMIT PYTHON_SOURCE_SHA256 NUMS_REQUEST_ID
```

Submit once ready, omit `--dry-run`, retain the request/job IDs and monitor to
termination. The 900-second command timeout bounds model work; Studio chooses
a 6-CPU or 10-CPU profile under the shared account limits. Keep at most one
outstanding job for this chat. Use NUMS Pool for the long full sweep. Write
outputs under `NUMS_RESULT_DIR` (with `/results/output` fallback) and caches
under `TMPDIR`. Do not mutate shared environments or running research work.

## Evidence and execution checks

`validate_batch_game` compares 16 fixed mixed donor/mask rows with singleton
scoring before enabling batching/reuse. It includes empty/full masks and seeded
mixed masks; it is an empirical check, not proof for arbitrary batches. Its
requests and scored rows are recorded separately from interactive timing.

The optional backend factory verifies Causilo and TabPFN local checkpoint bytes
against immutable Hub SHA256 metadata, with explicit architecture/task checks
for Causilo. Kumo's actual v1.0.1 tag-cached weight bytes are checked against
the frozen resolved revision. Unavailable metadata or mismatched bytes stops
setup rather than substituting a checkpoint. Configured and effective model
options are retained. `--regression-options` and `--classification-options`
can override common `--backend-options` when task-specific paths/modes are needed.
TabPFN 3.5 base checkpoints are multitask and can serve both task types.

Before submission from the clean committed checkout, obtain the Python source
fingerprint with the installed toolkit:

```sh
python -c 'from tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.execution import python_source_identity; print(python_source_identity()["python_source_sha256"])'
```

Pass its SHA256, full 40-character Git commit and the exact preselected NUMS
request ID as shown above; submit with the same `nums submit --request-id ID`.
Staged source is checked against the fingerprint. Local Git, when available,
must be clean and match the declared commit. NUMS containers may omit Slurm
environment variables; their authenticated submission/status receipts remain
the job identity authority. The smoke prints CUDA availability/device count
separately and requires a CUDA device. Pool runs use `--execution-target pool`
and the exact request ID; join their actual scheduler job ID from the receipt.

Complete exact coalition tables are saved for CPU-only fidelity replay:

```sh
python -m tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.replay \
  --input /results/attribution-causilo.json --output /results/replayed-fidelity.json
python -m tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.report \  --input /results/causilo-shard.json /results/kumo-shard.json /results/tabpfn-shard.json \  --output /results/attribution-report.json
```

Replay omits latency and inference-count claims. The report recomputes exact
oracles and seeded full-width reference agreement from saved numerical values,
retains all 153 backend/dataset cells, and rejects overlapping fitted shards.
Exact and full-width summaries stay separate; nonconverged rows keep their
cost/coverage evidence. Full-width convergence is reported rather than assumed
for all rows. Exact matched comparison requires all 18 x 32 x 20 timed tuples
at a common qualifying operating point. Passing pilot comparisons cannot
satisfy full-scope gates. Runtime/checkpoint/hardware/source and synthetic
fixture receipts still require manual evidence audit before any acceptance claim.

The managed smoke installs [pinned tabular dependencies](requirements-benchmark.txt)
into `TMPDIR`, leaving the immutable environment's CUDA Torch unchanged. It
runs regression and categorical classification at one estimator with KV caching
and retained preprocessing, audits one exact game per task, then records five
fresh requests for each method at budget 32. These are explicitly pilot results,
not default-ensemble or full-dataset adoption claims. Partial games/results are
saved if a later case or method fails.

## Measured CUDA parity and bounded diagnosis

Managed Studio job 4574 (source `8b628323d0654810826936fbbac6e3a0ce4267b9`)
passed all 64 remote tests, fitted both Causilo 1.5.1 task models on CUDA, then
failed the unchanged mixed-mask parity guard. Maximum absolute differences
from native singleton predictions were 0.0055164523 (regression) and
0.0006820560 (classification), at rtol=1e-5 and atol=1e-6. Both used one
estimator, KV caching and retained preprocessing. No exact explanations or
latency comparisons were produced. These are prediction differences, not
attribution errors.

The launcher accepts a fourth argument `precision` for a bounded diagnostic:
12 fresh, sequential subprocess configurations cross both tasks, cache on/off,
and native/public strict-GEMM/public math-SDPA controls. Each has a 65-second
limit; the internal total is 780 seconds under the external 900-second cap.
Effective public precision flags are saved before and after fit/predict.
Causilo's own FP16/BF16 policy is not patched. Negative parity is a completed
experiment, never a compatibility or speed pass.

Native/cache-on configurations additionally audit fixed native shapes 32 and
256, comparing mixed/reversed padded dispatches with repeated-row canonical
predictions. This is an explicitly different dispatch game; its differences
from native singleton predictions and all padding costs are retained. Passing
this diagnostic alone does not authorize a fidelity or latency claim.

Job 4601 (request `52763e8338f341e29db18215d2c3bc68`, source `078eb254`)
passed all 76 remote tests. All four native task/cache configurations measured
failed mixed-batch parity; repeated singletons were stable. Eight strict
configurations failed fitting because disabling split-K requires cuBLASLt in
the installed Torch configuration. Their parity remains unmeasured.
The native/cache-on fixed-shape probes passed their own-game checks for both
tasks at N=32 and N=256. Maximum mixed/reversed errors were 2.34e-7 for
regression and zero for classification. Original singleton prediction deltas
remain nonzero and are retained in the diagnostic.

An optional `native_batch_rows=N` backend-factory option selects that explicit
fixed-shape execution mode. It pads every partial native call with its last
row, trims returned padding, and applies the mode before original class and
probability binding. All native calls and padding rows are counted. Default
`None` retains native SDK dispatch. `fixed32` and `fixed256` launcher modes
exercise actual exact games and pinned baselines within the selected mode;
they do not explain an earlier prediction obtained with native singleton
dispatch. The residual guard uses the same numerical endpoint tolerance as
parity, and retains the measured residual. Every live workload must still
validate mixed masks for its fitted model and queries.

## Actual-model pilot and remaining scope

Managed Studio job 4607 (source `1bc6bd796734771d3f5d12470caf89518f6604d9`)
passed all 88 remote tests and completed two exact Causilo fixed-native256
games plus 40 timed requests on an NVIDIA H100 80GB. Each task used one query,
32 donors, 64 synthetic context rows, one estimator, budget32 and five repeats.
Candidate normalized L1 was zero and nDCG was1 on both queries. Its measured
p95 was 75.70ms versus shapiq77.37ms for regression, and157.20ms versus
shapiq155.65ms for classification. Thus this pilot did not meet the30% target;
five repeats cannot support full-workload p95 acceptance. No TabArena result
is implied. Raw games, native counts, model/source and scheduler receipts are
retained in the implementation chat's outputs.

The common smoke accepts `--backend`, JSON `--backend-options`, `--batch-size`,
`--native-batch-rows`, `--budget` and `--repeats`. Launcher modes `kumo` and
`tabpfn` start with native singleton calls, budget16 and one timed repeat;
these bound initial compatibility work rather than estimating p95. Kumo uses
small/one-estimator/q500. TabPFN uses one estimator and fit_with_cache, with
auto ensemble scaling and Torch compilation disabled. Its approved multitask
base checkpoint is fetched at the immutable revision above only after CUDA,
source, allocation and package checks. Causilo batching results do not establish
other backends' conformance.

Linux Python3.12 non-Torch dependencies are frozen in
[requirements-benchmark.lock](requirements-benchmark.lock) and
[requirements-tabpfn.lock](requirements-tabpfn.lock); their input roots remain
separate for review. The launcher resolves no Torch dependency and installs
the pinned selected SDK with --no-deps, preserving image CUDA Torch. The
TabPFN runtime pins skrub0.10.1 to satisfy its <0.11 constraint. Record actual
installed versions as well as these locks. Models and outputs are used for
noncommercial research evaluation under the pinned model terms; no checkpoint
or raw TabArena data is included in this implementation.

## Bounded Pool collection and full timing runs

[pool_benchmark.py](pool_benchmark.py) runs eight separate one-GPU children,
each pinned to four disjoint CPU cores with four numerical-library threads.
It requires exactly eight allocated whole-GPU UUIDs and at least32 CPU cores.
Each child has a48GiB physical-RSS watchdog and a3600-second dataset deadline;
the parent stops at14100 seconds under an external14400-second limit. RSS is
sampled once per second, not enforced through a cgroup hard cap. Cleanup
signals only process groups created by this job. The fresh worker bootstrap
sets affinity and restores signal masks before exec; no preexec hooks inherit
NumPy/BLAS threads. Dataset shards, logs, resource receipts and all51 coverage
cells are retained atomically. Exit zero does not override a failed dataset.

The `--oracle-only` child mode saves exact/reference evidence and skips every
method warmup/timing. The Pool `--exact-only` selection schedules all18 exact
datasets and marks33 full-width cells not_selected. Neither option is a full
benchmark acceptance result. Default Pool mode requests all51 datasets,32
queries and20 repeats over the unchanged budget grid. Exact datasets run first.

From the clean committed remote checkout, dry-run and inspect the receipt:

```sh
nums submit --target pool --gpus 8 --request-id NUMS_REQUEST_ID \
  --manifest src/tfm_toolkit/tools/interpretation/per_prediction_feature_attribution/nums-pool.yaml \
  --dry-run -- timeout --kill-after=30 14400 bash \
  src/tfm_toolkit/tools/interpretation/per_prediction_feature_attribution/studio_smoke.sh \
  FULL_SOURCE_COMMIT PYTHON_SOURCE_SHA256 NUMS_REQUEST_ID pool-causilo-exact
```

Remove --dry-run only after readiness is confirmed; monitor the accepted
request through termination. `pool-causilo-exact` collects18x32 exact games
for CPU fidelity evaluation; `pool-causilo` requests full live measurements.
Both explicitly use Causilo one-estimator/KV-cache/retained-preprocessing and
fixed-native256 mode, with per-query game validation. Unsupported input limits,
setup failures, nonconvergence and resource timeouts remain visible. Choose a
fresh result directory for every request; do not overwrite or silently retry.

Kumo initial Studio job4612 completed two native-singleton synthetic games and
eight requests with105 remote tests passing (source22ebe9f, small/one estimator,
q500, budget16, one repeat). Candidate L1=0/nDCG=1 on both queries. This proves
initial compatibility for that mode only; other modes and all TabArena coverage
remain unverified.

TabPFN setup job4616 passed112 remote tests but produced no games: SDK10.3.0
resolved the approved safetensors snapshot symlink to an extensionless HF blob,
then dispatched to the Torch reader. The factory now stages verified bytes as
a regular file with the exact repository basename, using a hardlink or an
EXDEV copy fallback. It verifies staged SHA256/size and retains the private
staging owner through lazy predictions. Regular safetensors paths are unchanged;
no SDK code or deserialization policy is modified. The correction requires a
new actual-model smoke. After a successful TabPFN pilot, the launcher also
runs four synthetic queries/three repeats remotely with source/execution
receipts. Those fixture timings cannot establish full-workload p95.

Additional launcher modes: `synthetic` runs the four-query/three-repeat fixture
audit without a model SDK, suitable for an approved isolated Studio CPU job
(`--gpus 0`). `kumo-fixed256` and `tabpfn-fixed256` run explicit batched pilots.
`fast-backends` runs those two backends sequentially in fresh processes and
retains both outcomes if one fails; it is still a pilot, not a full benchmark.

Kumo provenance now includes passive public fit-callback column observations
for each preprocessed member, mapped to original names and their __count
derivatives. Callback returns preserve identical tensor objects. These are
observations only: no feature elimination or certified-null claim is applied.

Replacement masking groups identical native NumPy dtypes for vectorized numeric
replacement. Extension, categorical, object and timezone columns retain the
original path. Contract tests compare all small subsets and exact bit patterns,
including uint64 above2**53; scorer calls, masks and games are unchanged.
The optimization also applies to the shared KernelSHAP/reference masker. No
latency improvement is claimed before actual remote measurement.

CPU-only Studio job4628 (source42d2a37) passed127 tests and saved756 synthetic
measurements in4m03s. Candidate budget128 matched every exact fixture/query
(L1=0, nDCG=1); budget32 failed the interaction fixture, median L1=.75147 and
mean nDCG=.93899. Keep that failure visible. These function-only measurements
do not establish a TFM latency result. Synthetic outputs now also retain raw
attribution vectors and exact coalition tables for independent recomputation.

Full-scope reporting additionally requires complete dataset-local full-width
operating points (32queries x20 repeats for candidate and each baseline),
completed reference protocols and positive oracle/live cost evidence. A single
wide timing per query cannot pass. Nonconverged references remain unscored
coverage, without invented full-width accuracy targets. Declared oracle-only
shards cannot contain timed records. Native parity padding costs, initial
prediction, warmups and post-fit endpoint totals are reported separately.

The official workload runner records schedule version `interleaved_rounds_v1`.
Every eligible operating point first receives a fresh-binding warmup. Each
measured round uses a seeded permutation of all points; attribution seeds remain
`42 + repeat`. Planned point identities and ordinals are saved before timing.
A failed point retains its exact phase/repeat and costs, then skips its remaining
repeats while other points continue. Historical fixed-block pilots have a different
schedule and should not be pooled into an interleaved latency estimate.

Long timing runs also append fsynced events to `<output>.journal.jsonl`,
including fitted state, exact query evidence, warmups and completed requests.
This retains finished work if a dataset deadline interrupts a query, without
rewriting the full accumulated JSON after every timing. Recover to a new file:

```sh
python -m tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.journal \
  --journal run.json.journal.jsonl --output recovered.json
```

Recovery does no inference and does not invent completion. It rejects duplicate
or conflicting events, tolerates only a truncated final line, and marks unclosed
datasets interrupted. Original and recovered evidence still require full report
coverage and external receipt verification. The `tabarena-pilot` launcher mode
checks two official tasks with one query/repeat before larger runs; it cannot
pass adoption gates.

Job4633 completed Kumo and TabPFN fixed-native256 pilots on H10080GB in1m36s:139
remote tests, four exact games,80 timed requests, no failures. Both tasks on each
backend had candidate median L1=0/nDCG=1. The approved TabPFN3.5 base loaded via
verified hardlinks; Kumo captured one preprocessing footprint per fit. Against
fastest qualifying shapiq, five-repeat p95 reductions were5.77%/-3.72% for
Kumo regression/classification and5.81%/1.22% for TabPFN. These pilots do not meet
the30% target or full51-dataset criterion.

`data-preflight` and `data-preflight-all` are model-free modes for an isolated
Studio zero-GPU job under900s. They validate two smoke tasks or all51 official
inputs using the unchanged workload loader. The process is restricted to four
allowed CPUs and at most48GiB address space, including existing library threads.
Only metadata, shapes, dtypes, aggregate label counts and official sample indices
are retained; raw frames/cache stay outside results. Every selected task records
a completed or exact failed input check; this is not model/explanation coverage.

Official input validation uses the pinned manifest's exact total rows and original
feature count. Its train/test counts are fold averages (`N*2/3`, `N/3`), as shown
in the pinned metadata generator. The loader verifies declared and actual
three-fold crossvalidation, legitimate floor/ceiling sizes and a complete,
disjoint, unique, in-bounds integer partition. It preserves the supplied official
indices, their order, split hash and deterministic donor/query samples. Actual
integer sizes and the manifest averages are both recorded. No rows or constant
columns are dropped. Preflight 4642 exposed the prior truncation bug; rerunning
all 51 inputs against this correction is required before a larger model run.

The `tabarena-fast-backends` managed Studio mode runs Kumo and TabPFN sequentially
on Airfoil Self Noise and Maternal Health Risk with full official train context,
32 donors, one test query and one timed repeat per dataset. It uses the pinned
synthetic-pilot backend profiles and explicit fixed-native256 dispatch, verifies
source/allocation/version before resolving the approved TabPFN 3.5 checkpoint,
and writes separate backend results and journals. Each backend runs in a fresh
process; failure of one retains the other's evidence. Use a one-GPU 900s job.
The workload runner's interleaved schedule applies. This mode cannot establish
full 32-query coverage or p95 acceptance.

Corrected input preflight 4648 completed all 51 official tasks (including all 18
exact-audit inputs), passed all 166 tests and exited 0:0 in 3m29s. The prior 21
passing tasks retain identical split/sample/schema metadata. This establishes the
loader contract only; model/backend and full attribution coverage remain pending.
