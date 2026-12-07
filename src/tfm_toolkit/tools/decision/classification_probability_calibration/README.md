# Classification Probability Calibration

Status: Implemented saved-probability workflow. Full Core2K quality and backend
support criteria remain unverified. A pilot is not an adoption result.

## User workflow

- **When to use** — A classifier is already fitted, you have separate labeled
  calibration rows, and the provider exposes probabilities with known classes.
  Keep the official test partition untouched. Keep raw probabilities when class
  support is low or the train-only selection favors raw.
- **Why use it** — Reuse expensive TFM predictions while comparing or fitting
  small probability mappings on a limited label budget.
- **What to expect** — A DataFrame of finite probabilities in the declared class
  order, plus label counts, class support, selection weights and fallback reason.
  Better log loss at 128 labels is a proposed target, not a guarantee. No
  distribution-shift or out-of-distribution guarantee is made.

## Python usage

The calibration extra pins the comparison implementation. It requires Python
3.12 or later with the pinned SciPy release.

```sh
python -m pip install -e '.[calibration]'
python -m tfm_toolkit.tools.decision.classification_probability_calibration.example
python -m unittest discover -s tests
```

The [example](example.py) is a deterministic saved-score fixture, with two
query rows and two probability columns. It downloads no model and supports no
comparative quality claim.

```python
from tfm_toolkit.tools.decision.classification_probability_calibration import ProbabilityCalibrator

calibrator = ProbabilityCalibrator(method="blend", seed=19)
calibrator.fit(p_calibration, y_calibration, model_fit_ids=original_fit_row_ids)
p_calibrated = calibrator.transform(p_query)
```

`p_calibration` and `p_query` are pandas DataFrames of shape `(rows, classes)`.
Columns are actual class labels in the provider's declared order, including
classes absent from calibration/test labels. Values must be finite, in `[0,1]`,
and sum to one within `1e-6`. Valid rows normalize in float64 for the raw
comparator and every calibrator, accepting native FP32 rounding without
repairing invalid rows. No class is silently dropped. Query columns can
be reordered but must contain the identical class set. Query row order and
duplicate query indices are preserved. Calibration indices must be unique,
stable original dataset row IDs, disjoint from `model_fit_ids`. Resetting both
partitions to independent positional indices loses the provenance needed for
this check. `y_calibration` is a Series with exactly the calibration index.
The caller must supply truthful fit-row provenance; scores alone cannot prove
that a model never saw a label.

`CalibratedPredictor(prepared_provider, model_fit_ids=..., method="blend")`
supports `.fit(X_calibration, y_calibration, regime="iid", cv_splits=None)` and
`.predict_proba(X_query)`. The prepared provider must return a DataFrame whose
index equals its query index and whose columns identify classes. The wrapper
also accepts a prepared probability callable with the same output contract,
such as a coordinated backend's `prepare_proba(...)` result. It never fits or
changes the provider. This is a capability contract, not a claim
that the pinned shared `Predictor` implements `predict_proba`: at the backbone
commit, that API returns point predictions only. Shared API changes must be
coordinated with the backbone owner.

## TFM mechanism and policy

TFMs supply reusable class probabilities. This tool adds a train-only mapping
around those outputs, without updating TFM weights or inference context.
All algorithms and label budgets reuse one base-model fit and the same saved
calibration/test probabilities.

Methods are `raw`, scikit-learn 1.9.1 `sigmoid`, `isotonic`, `temperature`, binary
`beta`, multiclass `dirichlet`, `conventional_policy`, and proposed `blend`.
The sklearn adapter uses `FrozenEstimator` on saved probabilities, exposes no
decision function, and encodes labels to their declared column positions before
calling sklearn. Thus string sorting cannot reverse scores.

Beta uses nonnegative log-probability/log-complement slopes. Dirichlet uses a
full log-probability mapping with identity-centered L2 regularization of 1 on
mean negative log likelihood. Both are independent implementations. Numerical
clipping epsilon is `1e-12`, followed by row normalization. Optimization failure
is an explicit failed method, not silently hidden behind a raw result.

Freeze these settings before comparative evaluation:

- Fewer than three calibration labels in any declared class causes raw fallback
  for all methods, with `insufficient_class_support`. Keep every output column.
- `conventional_policy` selects the lowest three-fold out-of-fold log loss among
  raw, sigmoid, isotonic, temperature and the applicable beta/Dirichlet mapping.
- `blend` fits nonnegative weights summing to one using the same out-of-fold
  outputs, with a fixed `0.02 * squared_distance(weights, raw_weights)` penalty.
  If this objective does not improve on raw, retain raw. Refit constituent
  mappings on the entire eligible label budget after selection.
- IID folds use stratified shuffled three-fold CV, seed 19. For grouped or
  temporal selection, supply `cv_splits=[(train_positions, validation_positions),
  ...]` local to the selected budget. These must use intact disjoint groups or
  past-only chronological validation. Initial temporal rows need not be scored.
  The core checks bounds, row disjointness, unique validation rows, and at least
  two labels per class in each fold's train; callers must verify the group/time
  semantics. Without supplied folds, non-IID selection uses explicit raw fallback
  (`selection_folds_unavailable`) and is not evidence of calibrated support.
  A source-verified, predeclared low-support raw fallback still counts in the
  operational aggregate and coverage. Safe-fold availability is reported
  separately from the measured quality thresholds.

Inspect `.selection_`, `.fallback_reason_`, `.class_support_`, and
`.n_calibration_labels_`. The operational aggregate must retain fallback cases.

## Saved probabilities and reproduction

[capture.py](capture.py) captures one model fit with a caller-supplied frozen
partition plan. It accepts an authorized parquet table, target, generic
`module:constructor`, JSON constructor options and provenance. The constructor
must implement sklearn-compatible `fit`, `predict_proba`, and `classes_`.
Alternatively it may expose the coordinated toolkit `prepare_proba(X_context,
y_context)` capability returning a class-declaring probability DataFrame
callable. Capture prepares that backend once, derives class identity from the
calibration score columns, and checks the identical class set on test scores.
Provider-specific setup remains external; no provider is downloaded implicitly.

```sh
python -m tfm_toolkit.tools.decision.classification_probability_calibration.capture \
  --data data.parquet --target target --plan plan.json \
  --factory my_backend:Classifier --model-options model-options.json \
  --provenance provenance.json --output probabilities.json
python -m tfm_toolkit.tools.decision.classification_probability_calibration.benchmark \
  --input probabilities.json --official-splits split-results.csv --output results
```

The capture plan contains `backend`, `dataset`, `split_id` (for example
`churn/r0f0`), `regime`, `official_train_ids`, `model_fit_ids`, `calibration_ids`,
`test_ids`, and `budgets` with `128`, `512`, and `full` arrays of local
calibration positions. IDs here are original table row positions. Fit and
calibration must partition official train. Budget sets are nested. Full must
contain the entire pool. `grouped` plans require `group_column` and intact
groups; `temporal` plans require `time_column` with strictly ordered partitions.
Metadata-only columns may be listed in `exclude_columns`.

The benchmark consumes schema version 1 JSON containing `metadata` and
`records`. Each record adds `classes`, `p_calibration`, `y_calibration`, `p_test`,
`y_test`, and `provenance` to the capture fields. Required provenance includes
`git_commit`, `seed`, `model_version`, `execution_mode`, `device`, and `job_id`.
Record exact dataset revision, checkpoint revision/hash, model options and
dependency versions as well. Unsupported budgets need `budget_exclusions` with
an explicit reason. A failed/ineligible official attempt has `status`, `reason`,
backend/dataset/split/regime and provenance. Never substitute a successful split
for a failure after observing scores.

The benchmark emits per-split scores, reliability bins/plots, failures, coverage,
and dataset-paired summaries. It refuses a passing full-criterion claim without
the exact pinned manifest and applicable backend coverage. Reuse saved
predictions for CPU evaluation, inside a bounded remote CPU allocation for full
runs. Do not run a full dataset sweep on the control Mac.

### Full inventory capture

[core2k.py](core2k.py) attempts the complete pinned inventory for one backend
through the same generic estimator factory. It validates receipt hashes for
authorized published `X.pkl`, `y.pkl` and `splits.json`, and checks the **ordered**
official train/test row hashes against the pinned export before reserving any
calibration data. The hash convention is SHA256 over little-endian int64
original row positions. Replay with `--official-splits` verifies these hashes
again; matching split names alone cannot certify the full criterion.

Supply the official BeyondArena task metadata CSV as a separate benchmark
dependency, with its SHA256 and Git revision. It identifies the group/time
columns and task regime. Do not infer regimes from dataset names. The loader
understands published source receipts with original names or a unique framework
alias. An ambiguous source is a recorded failure. Original group/time metadata
columns are excluded from inference, as in official task preparation.

```sh
python -m tfm_toolkit.tools.decision.classification_probability_calibration.core2k \
  --asset-root /inputs/beyondarena/data --official-splits split-results.csv \
  --metadata BeyondArena_tasks_metadata.csv --metadata-sha256 METADATA_SHA256 \
  --metadata-revision TABARENA_GIT_SHA --backend causilo \
  --factory causilo:CausiloClassifier --model-options causilo-options.json \
  --provenance provenance.json --cpus 3 --output /results/causilo-capture
python -m tfm_toolkit.tools.decision.classification_probability_calibration.benchmark \
  --capture-dir /results/causilo-capture \
  --official-splits split-results.csv --asset-root /inputs/beyondarena/data \
  --metadata BeyondArena_tasks_metadata.csv --metadata-sha256 METADATA_SHA256 \
  --metadata-revision TABARENA_GIT_SHA --output /results/causilo-calibration
```

Use time-limited Studio jobs for smoke tests; use the documented NUMS Pool
route for long sweeps. Bound memory and CPU in the allocation as well as native
CPU thread pools. The runner saves each split atomically, preserves explicit
failures, and resumes completed records only with an identical frozen config.
It writes `record-index.json` and individually hashed files under `records/`.
Replay reads one split at a time and streams reliability output. Prediction
arrays from the complete inventory are never assembled in memory. An optional
`--write-bundle` capture flag exports `probabilities.json` by streaming record
bytes; the ordinary small-bundle replay path remains available with `--input`.
Tool source files and the estimator factory source are hashed in that config,
so uncommitted code changes cannot silently reuse old records. The config is
created atomically and is never rewritten on an identical resume.
Compute identity is recorded per split rather than frozen with model settings.
A continuation request can resume the same capture directory with an unchanged
source, provider, model, data and protocol. Earlier records keep their original
job/request identity; current records use the active request. Supply current run
provenance explicitly when the container omits scheduler/request variables.
`--dataset`, `--max-splits` and `--time-budget-seconds` are explicit partial-run
controls; they do not redefine the full inventory. The time budget is checked
between splits, so the scheduler must still enforce the overall time limit.

Full-criterion certification also requires replay's source verification options
above. Replay reconstructs the frozen train-only plan from the verified source
and metadata, checks the official regime, group/time boundaries, nested budgets,
folds, labels and receipt, without repeating model inference. Imported scores
without this source evidence can be scored quantitatively but remain unverified
for the full criterion. Numeric time values retain their original numeric scale;
timestamp values normalize to UTC. Dataset and model versions, invocation logs
and probability provenance still need independent review before adoption.

### Registered Studio smoke

The committed [Studio manifest](studio_smoke.yaml) uses the approved
`tabular-eval-runtime:v1`, `beyondarena-inputs:v1`, and
`causilo-1-5-checkpoints:v1` assets. It reads the runtime's registered Python,
uses a 15-minute command envelope including setup, bounds CPU thread pools to
three, and captures/replays one official `churn` split. Submit from node-05:

```sh
source /opt/gpu-studio/use.sh
calibration_project=/path/to/isolated/tfm-toolkit
calibration_revision="$(git -C "$calibration_project" rev-parse HEAD)"
calibration_request="$(python3 -c 'import uuid; print(uuid.uuid4().hex)')"
nums submit --project "$calibration_project" --target studio \
  --manifest src/tfm_toolkit/tools/decision/classification_probability_calibration/studio_smoke.yaml \
  --gpus 1 --name tfm-calibration-smoke --request-id "$calibration_request" --dry-run -- \
  timeout --signal=TERM --kill-after=30s 15m bash \
  src/tfm_toolkit/tools/decision/classification_probability_calibration/studio_smoke.sh \
  --source-commit "$calibration_revision" --request-id "$calibration_request"
squeue --me
# Repeat the same submission without --dry-run only after reviewing its pins/resources.
```

Record and monitor the returned request/job ID. An unconfirmed submission must
be inspected by its existing request ID before retrying. This manifest is a
reference Causilo pilot, not evidence of full coverage or Kumo/TabPFN support.
See [checked results and outstanding evidence](RESULTS.md).

The manifest uploads a source archive, so the command explicitly passes its
submitted Git revision; capture rejects a mismatched revision in a checkout.
Managed containers may omit Slurm environment variables. Pass the same explicit
request ID to submission and the smoke command. Provenance then records
`request:<id>` as its job identity and preserves the request ID separately;
retain the CLI receipt mapping that request to its numeric scheduler job ID.
The SDK wheel is installed in a temporary directory with a fixed SHA256, without
replacing the registered runtime's inference stack. Host-global Python is not
the registered runtime and need not contain pip or the provider SDK.

The additive [Kumo smoke manifest](kumo_studio_smoke.yaml) uses the same official
split and canonical calibration budgets. Substitute `kumo_studio_smoke.yaml` and
`kumo_studio_smoke.sh` in the submission above and keep the matching source and
request arguments. Its command bounds the full run to 15 minutes including
forced termination. It installs hash-pinned SDM 0.3.0 into private scratch,
downloads only the approved v1.0.1 small classifier, and loads the separately
owned provider at `c7e13d1` as a hash-verified external source dependency.
No common adapter file is copied into this implementation branch. The generic
capture retains that source hash and replay verifies the official source plan.
This workflow has completed one source-verified official Kumo IID split; see
[measured evidence](RESULTS.md). Full coverage and the complete quality criterion
remain unverified.

The [TabPFN pilot](tabpfn_studio_smoke.yaml) uses the same one-GPU command pattern
with `tabpfn_studio_smoke.sh`. It installs only the pinned SDK 10.3.0 and external
hash-locked dependencies in private scratch, verifies the original v3.5
checkpoint/provider, and requires all 21 method/budget score rows plus source
proof. Its 885-second timeout and 15-second kill allowance bound the full pilot.
The approved noncommercial research mode and private-output restrictions apply.

For Causilo, [the private-download manifest](causilo_download_studio_smoke.yaml)
uses only the dataset cache and `studio_smoke.sh --download-checkpoint`. It fetches
the identical approved classifier from the immutable public snapshot into
private scratch, verifies SHA256 `b378d856…99bf2`, and preserves its filename.
This is an alternative input path, not a diagnosis of the intermittent Studio
admission failure. Keep the explicit source/request arguments and the same
885-second timeout plus 15-second kill allowance. The full Pool benchmark keeps
its original mounted checkpoint mode.

[partition.py](partition.py) freezes train-only reservation and nested budgets:

- IID reserves `ceil(0.25 * official_train_rows)`, capped to leave at least one
  base-fit row per training class. Seeded classwise sampling and proportional
  deficit ordering give nested stratified prefixes. Singleton classes stay in
  base fit and cause the documented missing-calibration-class raw fallback.
- Grouped uses a seeded permutation of intact groups and reserves the nonempty
  prefix nearest the 25% target while leaving a fit group; ties choose fewer
  labels. Budgets are longest whole-group prefixes within 128/512 labels.
- Temporal reserves the chronological suffix of intact timestamp blocks nearest
  the 25% target, leaving a fit timestamp block. Budgets are chronological whole
  timestamp prefixes; ties never cross the fit/calibration/test boundary.
- A pool smaller than the requested budget is ineligible for that comparison.
  A first whole group/timestamp block exceeding the budget is also ineligible,
  even when a later smaller block could fit. Report the explicit reason and
  full-pool result; do not substitute a different block after seeing scores.
- Grouped selection balances three validation folds by group row counts and
  requires two training labels per declared class in every fold. Temporal
  selection uses forward folds over four consecutive timestamp blocks and
  skips unsupported folds. Missing safe folds trigger explicit raw selection
  fallback. No test label is read by the planner.

Group/time reservation can leave the model's fit without a required class.
Report that capability/coverage failure rather than repairing it with test
labels. Missing-class calibration fallback is distinct from a provider unable
to score an official target class.

### Eight-GPU Pool capture

Pool reserves at least eight GPUs per job. The prepared [manifest](nums-pool.yaml)
keeps the registered runtime and directory cache mounts above.
[pool.py](pool.py) freezes 294 whole-dataset tasks across the three backends,
orders them using metadata only, and permits one child per allocated GPU.
It requires a measured allocation of at least 32 CPUs and 256 GiB RAM, pins four
CPUs per child and bounds native thread pools. NUMS selects its allocation
profile; the manifest does not invent CPU/RAM scheduler overrides.

The concrete [runtime bootstrap](pool_runtime.py) prepares all three private
SDKs and external providers with hash-locked dependencies. It verifies the
allocated runtime and tool contracts, then captures and source-verifies fresh
official churn probabilities for every backend at 128/512/full. A failed check
stops before the full sweep. The launcher bounds setup, pilots, capture and
CPU replay together to eight hours including forced termination. It reserves
two hours for CPU replay, so setup/pilots/capture share a six-hour ceiling.
Submit the concrete path:

```sh
calibration_revision="$(git -C "$calibration_project" rev-parse HEAD)"
calibration_request="$(python3 -c 'import uuid; print(uuid.uuid4().hex)')"
nums submit --project "$calibration_project" --target pool --gpus 8 --site vessl \
  --manifest src/tfm_toolkit/tools/decision/classification_probability_calibration/nums-pool.yaml \
  --request-id "$calibration_request" --dry-run -- \
  bash src/tfm_toolkit/tools/decision/classification_probability_calibration/pool_runtime.sh \
  --source-commit "$calibration_revision" --request-id "$calibration_request"
```

Review the pins/profile and repeat without `--dry-run`. SDKs, model weights and
predictions remain private under `/results/calibration-pool`; no shared image
is modified. Live phase/task events and retained receipts support monitoring.
After GPU children finish, [CPU replay](pool_cpu_replay.py) uses three parallel
CPU-only workers with four disjoint CPUs each. This keeps private capture trees
in the same approved allocation; no team asset is published. Immutable index
snapshots and per-backend source verification bind the reports. The combined
criterion stays unverified unless every backend has complete checked evidence.

Supply prepared, approved backend runtimes and stable model/provenance JSON
paths using the module's documented config schema. Freeze the plan before
launching model work:

```sh
python -m tfm_toolkit.tools.decision.classification_probability_calibration.pool \
  plan --config pool-config.json --output pool-plan.json
nums submit --project "$calibration_project" --target pool --gpus 8 --site vessl \
  --manifest src/tfm_toolkit/tools/decision/classification_probability_calibration/nums-pool.yaml \
  --dry-run -- bash src/tfm_toolkit/tools/decision/classification_probability_calibration/pool.sh \
  --config pool-config.json --plan pool-plan.json
```

Review the preview and omit `--dry-run` for the authorized full sweep. The
launcher has an eight-hour envelope plus termination grace; `--seconds` can pass
the smaller remaining budget after an enclosing setup stage. Dispatch stops
launching new datasets 15 minutes before its deadline. Receipts retain GPU/CPU
assignment, command, request, exit status, coverage and original index hash.
Failures remain immutable on continuation. An interrupted process can leave a
fail-closed lease; verify its actual process/job termination before recovering
an owned copy. Never remove another worker's lease.

[pool_merge.py](pool_merge.py) combines chosen original capture directories under
one root. It requires each original index hash from dispatch receipts, checks
record hashes/identity and consistent frozen backend settings, and streams over
probability arrays. Full attempted coverage is exactly 4,338 backend/split
identities, including explicit failures. `--allow-partial` retains missing
coverage. Source trees and alternative attempts remain intact. Use the combined
root with the existing source-verified `benchmark --capture-dir` command in a
bounded approved CPU environment. The concrete Pool bootstrap performs this
privately in the same allocation; attempted coverage alone cannot satisfy the
quality criterion. Keep large prediction artifacts remote.

## Evaluation

Source of truth: [Notion #19](https://app.notion.com/p/42f90e8b99738147872ac66a19c1ab05).
Attempt all 98 classification datasets and 1,446 official splits from
[the pinned split export](https://huggingface.co/nums-ai/causilo-1.5/blob/ec07168e1df86ba4b008ab6c11fdc2056f1f8ffb/benchmarks/beyondarena/split-results.csv).
Revision: `ec07168e1df86ba4b008ab6c11fdc2056f1f8ffb`.
CSV SHA256: `9d384edf87b010b02bd1317e30c2b88db378b9d8d73558256f5c651c5b855d84`.
Deduplicate classification rows by dataset/split, not by model configuration.

Reserve calibration from official train before fitting the provider. Use the
same fit rows for 128, 512 and full eligible calibration labels. IID reservation
and nested budgets must freeze stratification and seed. Grouped/temporal plans
must freeze intact-group or chronological-block rules and realized counts.
Do not impute 512-label outcomes when that budget is infeasible.

Compare each backend separately against raw same-backend probabilities,
scikit-learn 1.9.1 sigmoid/isotonic/temperature, beta for binary and regularized
Dirichlet for multiclass, plus a common train-only conventional selection policy.
Select the strongest *fixed* conventional policy on the matched aggregate,
never a per-dataset test oracle. The proposed candidate is `blend`.

Use log loss and Brier defined as the row mean of the **sum** of squared
class errors for binary and multiclass alike. Relative denominators are bounded
below by `1e-12`; explicitly report near-zero reference cases. Average official
splits within each dataset and weight datasets equally. Report paired bootstrap
uncertainty by dataset, separate IID/grouped/temporal results, accuracy,
classwise reliability in 10 fixed-width probability bins with class support,
fit latency and warm per-batch recalibration latency. Zero-test-support classes
remain in probability scores and reliability counts.

Complete success requires, at 128 labels, at least 2% lower macro relative log
loss than the strongest fixed conventional policy, Brier degradation at most
1%, and no regime-level log-loss degradation above 2% relative to raw. On the
paired cohort where 512 labels are feasible, the 128-label candidate must match
the 512-label reference within 1% relative log loss. Report quantitative results
independently for Causilo, Kumo Tabular and TabPFN with aligned class scores and
pinned approved execution modes. Track every failure/exclusion and fallback.
Backend adapter availability, licensing, and dataset capability limits are
coverage evidence, never grounds to silently reduce this criterion.

## Sources & license

- **Method references** — [Beta calibration](https://proceedings.mlr.press/v54/kull17a.html)
  and [Dirichlet calibration](https://dirichletcal.github.io/) inform independent
  implementations in `calibration.py`. No companion code, fixtures or figures
  are incorporated. Cross-fitted regularized blending is implemented locally.
- **Runtime and baseline dependencies** — scikit-learn 1.9.1
  ([BSD-3-Clause](https://github.com/scikit-learn/scikit-learn/blob/1.9.1/COPYING)),
  SciPy 1.18.1 ([BSD-3-Clause](https://github.com/scipy/scipy/blob/v1.18.1/LICENSE.txt)),
  and the toolkit's numpy/pandas dependencies. Run dependencies; do not vendor them.
- **Models/services** — Reuse the [shared license registry](../../../../../docs/licensing.md#shared-registry)
  for `causilo-code`, `causilo-1.5-weights`, `kumo-code`, `kumo-weights`,
  `tabpfn-code`, `tabpfn-3.5-weights` or the selected hosted mode. Pin actual
  source/checkpoint revisions and execution modes per run. Model and service
  terms apply independently from the calibration source. TabPFN 3.5 local terms
  restrict use and outputs to permitted noncommercial purposes; a commercial
  benchmark or distributed learned calibration artifact requires verified rights.
- **Benchmark assets/output** — Pinned BeyondArena exports define the inventory,
  not permission to redistribute every dataset. Use approved versioned shared
  assets and verify receipts and individual dataset terms before public outputs.
  Keep row predictions, labels, learned mappings and checkpoints private.
  Proposed publication is source, reproducible configs and aggregate scores;
  project owner must resolve any dataset/model-specific publication permission.
  No third-party dataset or model weights are bundled. Toolkit source licensing
  remains the separate project decision noted in the shared guide.
  Full capture also consumes the caller-pinned
  [TabArena BeyondArena metadata](https://github.com/autogluon/tabarena/tree/main/packages/tabarena/src/tabarena/benchmark/task/metadata/sources/data)
  as an external benchmark dependency; record its exact commit and checksum in
  `capture-config.json`. No copy of that metadata is distributed with the tool.
