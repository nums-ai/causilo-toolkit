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
The result also carries per-window scorer output, call counts, hits and elapsed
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
