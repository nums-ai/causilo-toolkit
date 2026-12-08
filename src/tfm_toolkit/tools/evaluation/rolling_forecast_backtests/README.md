# Rolling Forecast Backtests

Status: Replay implementation; full adoption benchmark pending.

## User workflow

- **When to use** — Compare forecasts across several historical cutoffs or
  rerun an evaluation after changing one forecast configuration.
- **Why use it** — Fix the windows and reuse completed forecasts so a small
  change does not require repeating the full evaluation.
- **What to expect** — Per-window predictions, aggregate scores, and replay
  counts. Report which windows were reused or recomputed.

## TFM mechanism

Use the same forecasting setup and backend per run. Restrict the labeled input context at
each cutoff and persist predictions using keys that include the backend and
configuration, input snapshot, and forecast window. Resume from validated
completed results after an interruption.

## Python usage

```sh
python -m pip install -e .
python -m tfm_toolkit.tools.evaluation.rolling_forecast_backtests.example
python -m unittest discover -s tests
python -m tfm_toolkit.tools.evaluation.rolling_forecast_backtests.benchmark --output pilot.json
```

The example produces 120 output rows: ten cold forecast calls, then zero
forecast calls and ten cache hits on replay. The benchmark is a synthetic
contract pilot, not a measured adoption claim against FEV.

```python
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests import (
    ArtifactCache, Forecast, ForecastSpec, Observation, Window, backtest,
)

window = Window.from_observations(
    configuration="own-data/daily/short", series_id="A", target="sales",
    origin=2, timestamps=(3, 4), targets=(12., 13.),
    observations=[Observation(1, 10., 1), Observation(2, 11., 2)],
)
result = backtest(
    [window], spec=ForecastSpec("local:my-model", "checkpoint-sha", "code-sha"),
    forecast=lambda x: Forecast((x.history[-1].value,) * len(x.timestamps)),
    cache=ArtifactCache("forecast-cache"),
)
```

Normalize timestamps to comparable integer positions or UTC nanoseconds.
Pass explicit target timestamps; irregular spacing and missing values (`None`)
are preserved, and duplicate observation timestamps per feature are rejected.
`Observation.available_at` is its release time. Targets cannot be released
before their timestamp. Non-target features released before the cutoff may
include known future values; later releases are filtered out. The forecaster
receives only `ForecastInput`, never scoring targets. A callback with an external
data reference can bypass this contract: callers must not close over future data.

`Forecast` returns one finite point value per timestamp and optionally sorted
`(quantile, values)` pairs. Output rows carry backend, configuration, series,
target, origin, timestamp, quantile (`None` for point), prediction, and actual.
Rows include a `forecast_id` digest of the full forecast specification so that
multiple settings under one backend retain distinct output identities.
The result also carries immutable forecast tensors in canonical window order,
per-window scorer output, call counts, hits and elapsed
time. Official aggregation and undefined-metric policy belong to the supplied
evaluator; this engine does not average per-window metrics implicitly.

`ForecastSpec` requires a provider-qualified backend plus explicit model/code
revisions. Include all inference settings, seeds, context builder revisions,
checkpoint versions and execution modes in this identity. Each forecast cache
key hashes that spec and the complete observable input. Scorer and target-only
changes reuse predictions; history, settings, backend and implementation changes
invalidate them. Reopen the cache after failure and regenerate canonical rows
without appending to previous output. A corrupt completed artifact fails visibly.
Temporary files never count as complete. The single-process workflow commits
with replace plus file/directory fsync; concurrent writers may duplicate calls.
Use a local filesystem supporting atomic replace and directory fsync.

The `predictor.PredictorForecast` bridge accepts a fresh `Predictor` factory
and a context builder returning `(X_context, y_context, X_query)` in forecast
timestamp order. It supports the current point-only shared prediction API.
The forecasting-context tool at the starting commit is a proposal; its eventual
public builder can be passed here without changing replay or shared adapters.
The Studio `model_smoke` module exercises a small direct lag/horizon reduction
through Causilo on synthetic data. It does not establish quantile capability.

When the forecasting-context builder is available, pass its public object to
`ForecastContextAdapter`. No sibling source is bundled or merged by this tool.

```python
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests import (
    ForecastContextAdapter, QuantileBackendForecast,
)

context = ForecastContextAdapter(builder, period_frequency="M", missing="ffill_zero")
forecast = QuantileBackendForecast(backend_factory, context)
```

The adapter translates official Period ordinals to period-start timestamps and
checks exact series/origin/target dates before inference, including anchored
monthly, quarterly and weekly dates. `missing="raise"` is the default;
`"ffill_zero"` uses only earlier released values and zero for leading gaps.
This route is target-only and requires a regular consecutive horizon; unsupported
covariates fail explicitly. Record the builder revision, lags, row budgets,
frequency, missing policy and runtime/model settings in `ForecastSpec`.

`QuantileBackendForecast` calls the provider-neutral capability
`backend.prepare_quantiles(X_context, y_context, levels) -> callable(X_query)`.
It requires finite `(quantiles, horizon)` output and uses native 0.5 as the point
statistic. A cache hit skips both context construction and backend preparation.
This bridge is an integration contract; it does not establish measured Kumo or
TabPFN coverage.

## Reference execution

Install `reference-requirements.txt` from this directory in a separate CPU
environment. `official.py` uses the external GluonTS 0.15.1 evaluator; the tiny
`tests/test_rolling_official.py` fixture covers mixed lengths, constant series,
missing labels and exact restored point/quantile tensors. `fev_workflow.py`
provides the pinned native FEV iterator and a separately implemented atomic
artifact-cache control. Its target-only bridge counts native versus explicitly
serialized windows; unsupported release semantics never silently become native.

The full correctness runner consumes an original Arrow dataset snapshot and an
external GIFT checkout at the required pin:

```sh
python -m tfm_toolkit.tools.evaluation.rolling_forecast_backtests.gift_replay \
  --gift-checkout /path/to/pinned-gift-eval --data-root /path/to/GiftEval \
  --data-revision <resolved-HF-commit> --data-manifest /path/to/staged.json \
  --cache /path/to/replay-cache \
  --output /path/to/correctness.json
```

It verifies the 97-entry committed CSV and imported loader source, hashes local
Arrow files, streams one forecast window at a time, compares original saved
tensors with rehydrated replay rows, and scores both through the official global
evaluator. It records complete per-configuration output digests and rejects
duplicate windows. By default it uses deterministic last-value/quantile fixtures.
For real backend artifacts, supply `--spec spec.json --saved-forecast-cache DIR`;
missing saved predictions fail rather than silently substituting a forecaster.
`--configuration ID` is an explicitly reported development subset. This runner
does not establish FEV speed or model-backed coverage.

`stage_data` stages the pinned public snapshot anonymously on an approved worker.
It resolves all 97 configurations to the 55 original source directories, checks
downloaded LFS SHA-256 or Git blob hashes against pinned Hub metadata, and emits
the manifest consumed by `--data-manifest`. A plain local hash without that
evidence is reported as diagnostic, not verified revision identity. The exact
source paths follow the [pinned official notebook](https://github.com/SalesforceAIResearch/gift-eval/blob/c81dada87a38be2eae3b01042944204c8f949acf/notebooks/naive.ipynb);
unqualified Hub directories are not substituted for frequency-qualified sources.
Use `--list` for a metadata-only staging plan. Keep the full dataset on the worker.

CPU validation can run through `cpu_audit` in a time-limited Linux cgroup. It
refuses unbounded CPU/RAM/task execution and records actual limits, exit status
and cgroup peak memory. Run GPU inference only in the approved scheduler allocation.

`workflow_benchmark --output pilot-workflow.json` runs a five-repeat synthetic
native-FEV pilot with cold, warm, one-model-change, scorer-only, interrupted,
resumed and combined restart workloads. Both sources are preloaded; slicing,
context conversion, prediction, common scoring and cache I/O are measured.
This is a native FEV iterator/common-scorer harness rather than its evaluation
summary. The current toolkit emits rows while the control returns
tensors; those provisional timing gates are not adoption evidence. The required
full benchmark still needs matched complete output boundaries and process-peak
RAM per backend/scenario.

The committed Studio source manifest is `studio/nums-smoke.yaml`. It uses
`ts-eval-runtime:v1` and read-only `causilo-1-5-checkpoints:v1`, a disposable
package overlay, four computation threads, and a 900-second command timeout.
Submit with `nums submit --target studio --gpus 1 --manifest PATH` after checking
`squeue --me` and dry-run placement. Record the full source revision using the
`run-smoke.sh --source-revision SHA` command override. This avoids relying on
node-local checkout/runtime paths on managed workers. Write outputs to `/results`.

The native model pilot uses `model_workload.run_model_workload`: three same-backend
forecast configurations, five repetitions, four explicit untimed warmups, rotating
arm order, GPU synchronization, and the same canonical rows/tensors/scores with
fsynced output writes for completed scenarios. Both cached arms use the same
window factory; stock FEV uses its native iterator. The common scorer is not
FEV's aggregate evaluator. Interrupted and combined timings are diagnostic:
partial row construction differs between the arms. `evidence.json` checkpoints
completed measurements outside timers, including when later work fails. Caches
and outputs remain available for a separate clean-process replay.

For the bounded Causilo native-decile pilot, override the Studio command with
`timeout 1800 bash src/tfm_toolkit/tools/evaluation/rolling_forecast_backtests/studio/run-native.sh COMMIT_SHA`.
The runner verifies the pinned model SHA and external context/provider file SHAs;
it fetches that runtime dependency at an immutable Git commit without merging it.
It retains five synthetic official windows with native FEV parity, fixed seed42,
three row budgets and one changed budget. This checks model integration and
workflow behavior only. Full97 coverage, official metrics, peak RAM, and genuine
new-process recovery remain separate acceptance checks.

`SynchronousQuantileBackendForecast` supports an explicit backend exposing
`forecast_quantiles(X_context,y_context,X_query,levels)`. It validates provenance
before invocation, then snapshots native quantiles immediately. This lets a
caller keep weights resident while the provider refits context each window.
All paired arms must use the same residency and warmup policy.

Run the committed native launcher first with CPU Studio (`--gpus 0`) and arguments
`COMMIT_SHA --preflight` under `timeout 300`; it verifies imports and exact
synthetic official/native-FEV window parity without inference. Then use the same
committed source for the one-GPU pilot with `COMMIT_SHA` under `timeout 1800`.
The job writes exact window JSON and resolved overlay versions alongside results.
`verify_saved_pilot --report REPORT --windows WINDOWS_JSON --output-root CACHE_ROOT
--output RECEIPT` reopens both cache implementations in a fresh CPU process with
inference forbidden. It requires every cold row/tensor/score and report digest to
match. This is bounded pilot verification, not full97 recovery evidence.

`merge_audits` combines disjoint configuration reports only after checking pinned
sources, raw-file identity, allowed toolkit commits, metrics and zero unavailable
inputs. Missing coverage fails by default; `--allow-partial` produces explicitly
incomplete fixture-only evidence. Never merge overlapping configuration results.

## Sources & license

The [GIFT-Eval window generator](https://github.com/SalesforceAIResearch/gift-eval/blob/c81dada87a38be2eae3b01042944204c8f949acf/src/gift_eval/data.py)
is the window reference ([Apache-2.0 code](https://github.com/SalesforceAIResearch/gift-eval/blob/c81dada87a38be2eae3b01042944204c8f949acf/LICENSE.txt)).
Use [FEV v0.10.0](https://github.com/autogluon/fev/releases/tag/v0.10.0) as an
external workflow baseline ([Apache-2.0](https://github.com/autogluon/fev/blob/v0.10.0/LICENSE)).
Confirm dataset-specific terms for [GIFT-Eval](https://huggingface.co/datasets/Salesforce/GiftEval)
and the model terms for each backend before running or publishing results.

Replay, example, and synthetic fixtures are independent implementations; no
upstream source or dataset values are incorporated. GIFT-Eval and FEV are
external benchmark dependencies. The point bridge uses the shared backend
adapters and their [registry terms](../../../../../docs/licensing.md#shared-registry).
The synthetic Causilo smoke uses `causilo==1.5.1`, local `causilo-1.5` weights,
and publishes synthetic predictions and run metadata only. No hosted service
receives data. Dataset-specific publication permissions and TabPFN professional
license eligibility must be established before the full benchmark.

## Evaluation

Replay all 97 GIFT-Eval configurations with the same forecast outputs as the
official evaluator. Require exact window and target parity, MASE and CRPS
within an absolute tolerance of 1e-6 where defined, and zero future reads.
After a configuration change, target a rerun at least 30% faster than standard
FEV and within 10% of a per-window cached comparator on the same backend.
Require zero forecast calls for unchanged completed windows and verify that an
interrupted run resumes to the same result as a clean run.

The frozen source is [Notion #7](https://app.notion.com/p/42f90e8b9973810fa739ca364ed9fb7d).
The full workload uses three deterministic configurations, changes one model's
code/settings identity, changes scoring separately, preempts after 40% of stable
windows, and repeats timing five times. Include preparation, prediction, scoring
and cache I/O on the same host, storage and worker budget. Report per-backend
coverage, cache hits, calls, elapsed times, peak RAM and exclusions. Run identical
saved point/quantile tensors through GluonTS 0.15.1 with global aggregation and
the upstream missing-target/undefined-metric policy. FEV v0.10.0 is the workflow
baseline, not the correctness aggregation reference. Also compare against a
separate simple per-window atomic artifact-cache script. Report native FEV versus
serialized-window adapter counts. Require exact history membership and full
output key sets independently of aggregate scores.

Remaining acceptance evidence: all 97 configurations and dataset revision/hash;
official MASE/CRPS and NaN-population parity; same-backend FEV and cache-control
timings; Causilo, Kumo Tabular and TabPFN model-backed coverage; clean-restart
and zero-future-read evidence across that full workload. A passing pilot does
not satisfy these gates. Specialist forecasters must remain separate arms.

## Bounded streaming execution

`GiftWindowSource.from_pinned` binds the official loader and selected Arrow bytes
to the verified data manifest. It streams official windows and exports native
FEV inputs with lossless float32 widening. `SQLiteWindowManifest.build` records
canonical ranks, input and target digests without retaining all histories.
`run_stream_arm` executes one scenario using those ranks and the same forecasting
callable for toolkit, native FEV and independent per-window cache arms. Outputs
are bounded Parquet parts and a read-only indexed forecast tensor store. A final
`COMMITTED` marker distinguishes complete outputs from interrupted directories.
Use a fresh output directory after a crash and retain completed forecast caches.

Supply `score_gift_output` through the execution primitive's `output_scorer`
callback to include official global MASE/CRPS evaluation inside elapsed time.
The primitive is not itself the full97/five-repeat benchmark orchestrator.

Two synthetic native-model pilots completed on node05/H100: Causilo4600 and
Kumo4613. Their changed-model reruns were63.39% and65.97% faster than the paired
native-FEV/common-scorer arm, respectively. Toolkit versus independent-cache
latency was1.07% faster for Causilo and0.07% slower for Kumo. Each uses only five
synthetic windows; no model-backed GIFT coverage or full adoption pass is claimed.
Fresh CPU processes verified saved outputs with zero inference calls and exact
official metrics. See STATE.md for sources, measurements and remaining gaps.

## Size and global interruption planning

Before a sweep, run the metadata-only census on the approved remote CPU worker:

```sh
python -m tfm_toolkit.tools.evaluation.rolling_forecast_backtests.gift_census \
  --gift-checkout GIFT_CHECKOUT --data-root VERIFIED_ARROW_ROOT \
  --data-revision 30841734ac5cfddbd0c3bad6d09d2b6b32becbb0 \
  --data-manifest VERIFIED_STAGE_JSON --output census.json
```

This counts the actual official processed series and upstream test pairs without
constructing Observation histories or making predictions. It preserves partial
reports on failure. Canonical offsets become available after the requested
selection completes; subset reports explicitly remain subsets. Optional
`--scan-missing` scans source targets and labels, without rescanning every history.

The verified all97 census at526a9b3 counted371,330 windows,1,113,990 three-profile
combinations and6,507,952,801 history observations per complete pass. The largest
horizon is900 and maximum history length140,208. Runtime52.52s on one bounded
remote CPU; cgroup peak206,696,448bytes. These are sizing measurements, not forecast
correctness or latency qualification.

`GlobalWorkloadPlan.build(counts, original_three_specs,
required_configurations=official_manifest)` fixes one global spec/window order.
Its `local_selection_end(configuration)` maps the single floor40% global prefix
to a per-configuration streaming prefix without changing membership when execution
is sharded. For this census, the global prefix contains445,596 combinations.
Do not apply an independent40% cutoff to each dataset in a full workload.
