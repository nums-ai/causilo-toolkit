# Time-Series Forecasting Context

Status: Context construction implemented. Full model evaluation in progress.

## User workflow

- **When to use** — You have a regularly spaced numeric time series and want
  to run the same forecasting reduction through different tabular models.
- **Why use it** — The builder applies one availability rule to every training
  label and can reuse lag and calendar features across rolling cutoffs.
- **What to expect** — Aligned labeled context, one query row per future step,
  and separate tables mapping the rows to series, origins and timestamps.

```sh
python -m pip install -e .
python -m tfm_toolkit.tools.context.time_series_forecasting_context.example
```

The [example](example.py) prints four dated forecasts from the shared
`Predictor` using a small offline regression backend. With your own data:

```python
import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.tools.context.time_series_forecasting_context import ForecastContextBuilder

history = pd.read_csv("history.csv", parse_dates=["timestamp"]).set_index("timestamp")["value"]
builder = ForecastContextBuilder(lags=(0, 1, 7), max_rows_per_horizon=128)
batch = builder.build(history, cutoff=history.index[-1], horizon=7, freq="D", series_id="sales")

# Supply your own regression backend implementing the toolkit Backend contract.
prediction = Predictor(backend=backend).fit(batch.X_context, batch.y_context).predict(batch.X_query)
result = batch.query_keys.assign(prediction=prediction)
```

Pass a Series with unique, increasing timestamps on the declared frequency.
The observed prefix must contain the cutoff, have finite values and have enough
observations to provide a labeled row for every horizon. For rolling forecasts,
keep one builder per series. `max_rows_per_horizon` counts the most recent
labeled rows per step. The default uses every eligible row. With a row budget, the builder computes
features only for the history suffix that can enter the output tables. It
still validates the complete observed prefix and reads earlier observations
if a selected row needs those lags. With `pad_initial_lags=True`, leading
lags before the first timestamp take the first observed value. The GIFT-Eval
reduction enables this option for short histories.

## TFM mechanism

A single regression context pools direct forecast horizons. Each training
origin uses its own observed lags, the requested horizon and calendar fields
at the corresponding target date. A training label enters only once its
timestamp is at or before the forecast cutoff. Lag 0 is the value observed at
the row's origin. Query rows use the lags at the cutoff and future timestamps
generated from the declared frequency. Series and timestamp keys are
separate from the model features.

The builder reuses toolkit lag and calendar arrays. In the Causilo benchmark,
the reuse arm also keeps loaded checkpoint weights resident through the
estimator's public refit API. Each fit replaces the labeled context with all
selected rows. The no-reuse arm uses a fresh estimator for each fit. The builder validates the observed prefix before
reusing it and rebuilds after a revision or a shorter cutoff. Set `reuse=False`
for the matched control.

## Sources & license

[From Tables to Time](https://arxiv.org/abs/2501.02945) informs the independent
tabular reduction. [TabPFN-TS v1.4.0](https://github.com/PriorLabs/tabpfn-time-series/releases/tag/v1.4.0)
is an external specialist dependency with Apache-2.0 pipeline code. Check local
model terms for Causilo, Kumo and TabPFN v3.5 in the
[shared registry](../../../../../docs/licensing.md#shared-registry). The synthetic
example and smoke data are generated in this repository. The full workload uses
the research [GIFT-Eval dataset](https://huggingface.co/datasets/Salesforce/GiftEval).
The tool maintainer must verify model, dataset and output terms for the intended
run and publication. Keep checkpoint and individual benchmark output files out
of the repository.

## Evaluation

```sh
python -m unittest discover -s tests -p 'test_time_series_forecasting_context.py'
python -m tfm_toolkit.tools.context.time_series_forecasting_context.benchmark --repeats 15
```

The contract tests check leakage at the cutoff, rolling reuse parity, and rejection
of an irregular observed prefix. The example and benchmark use the same public
context API. The synthetic replay times feature preparation through point and
quantile prediction. Each point-only backend uses the same historical
persistence errors per horizon to supply centered quantile offsets.

The evaluation protocol requires all rolling origins in the 97
[pinned GIFT-Eval configurations](https://github.com/SalesforceAIResearch/gift-eval/blob/c81dada87a38be2eae3b01042944204c8f949acf/scripts/dataset_configurations.csv).
Compare Causilo, Kumo Tabular and TabPFN, holding origin, horizon, available data,
quantiles, batch composition and processing budget fixed. Report the TabPFN-TS
v1.4.0 LOCAL specialist with TabPFN v3.5 separately. A recommendation requires
official aggregate MASE and CRPS each within +2% of the specialist and warm
repeated-batch p95 at least 30% lower than the same backend with reuse disabled.
Report cold initialization and compilation separately from warm replay.

On the synthetic pilot, Causilo 1.5.1 produced matching forecast values and
keys on an H100 with three repeats of three consecutive origins. Warm p95 was
533.7 ms without reuse and 495.7 ms with reuse, a 7.1% reduction. The pilot
used toolkit commit `a9d424c5e30162ee3ccd8224d4ebc126dacc4667`,
seed 42 and 16 context rows per step. The verified regression checkpoint was
`nums-ai/causilo-1.5@4ca2275bae85014a19422e8c18fcf8f24c5c14e1`, SHA-256
`0f4e40f1ca671dd5d85cbb159e7e638606274f02bc73cdf861265a10fedbf3be`.
The first batch took 7.22 s for the first arm and 0.39 s for the second in
one process, so this run supplies one process-cold observation. The pilot
did not score GIFT-Eval quality.

### Reproduce the GIFT-Eval run

Prepare the official Hugging Face save-to-disk directories at snapshot
`30841734ac5cfddbd0c3bad6d09d2b6b32becbb0` and check out the GIFT-Eval
repository at `c81dada87a38be2eae3b01042944204c8f949acf`. The benchmark verifies
the official manifest, Seasonal Naive reference and loader bytes. For the
official CPU evaluator, install the toolkit and the tested dependencies:

```sh
python -m pip install -e . 'numpy==1.26.4' 'pandas==2.2.3' 'pyarrow==20.0.0' \
  'gluonts==0.15.1' 'datasets==3.6.0' 'python-dotenv==1.1.1' 'toolz==0.12.1' packaging
```

Run each model arm in its own process on equivalent hardware with the same
CPU and batch budgets. The default includes all 97 configurations. Add
`--configuration saugeen/D/short` for a pilot. A private output directory
must be new, so a rerun cannot silently overwrite forecasts.

```sh
module=tfm_toolkit.tools.context.time_series_forecasting_context
python -m "$module.experiment" --gift-repo "$GIFT_REPO" --data-root "$GIFT_DATA" \
  --data-revision 30841734ac5cfddbd0c3bad6d09d2b6b32becbb0 --arm causilo \
  --reuse --output "$PRIVATE_RUNS/causilo-reuse"
python -m "$module.gift_eval" --gift-repo "$GIFT_REPO" --data-root "$GIFT_DATA" \
  --run "$PRIVATE_RUNS/causilo-reuse" > "$PRIVATE_RUNS/causilo-reuse.json"
python -m "$module.results" --gift-repo "$GIFT_REPO" \
  --reuse "$PRIVATE_RUNS/causilo-reuse.json" --control "$PRIVATE_RUNS/causilo-control.json" \
  --specialist "$PRIVATE_RUNS/tabpfn-ts.json"
```

For Causilo, install the pinned source:
`python -m pip install git+https://github.com/nums-ai/causilo.git@9507adc1a700b8f39a80355f7e18be3eb232b85c`.
When reproducing an earlier run from editable source, pass its commit with
`--causilo-code-revision`. If installing the NumPy 1.26 scorer into an existing
Causilo runtime, install a compatible SciPy in the same environment
(`scipy==1.15.3` verified). Combining the scorer overlay with SciPy 1.18
fails before inference because that SciPy requires NumPy 2.

Use `--no-reuse` for each backend's control. For `--arm tabpfn` and
`--arm tabpfn-ts`, install TabPFN 9.2.0 and pass the authorized local v3.5
checkpoint via `--tabpfn-checkpoint`. For the specialist also install
TabPFN-TS 1.4.0 into a separate inference environment. Its published
requirements need `datasets>=4` and `gluonts>=0.16.0`; the compatible
inference loader pair is `datasets==4.0.0` and `gluonts==0.16.2`.
Use the pinned CPU scoring environment above for every arm's saved forecasts.
The scorer verifies the observed targets, split, and batch-plan hash against
the official loader regardless of the inference environment.

For `--arm kumo`, use the pinned [provider source and weights](provider_arms.py).
The benchmark uses native quantiles when the provider exposes them.
Missing values on the shared route are filled forward using only earlier
values, with zero for leading gaps.

To stage an exact Arrow snapshot directly on an approved worker, use
`python -m "$module.stage_gift" --gift-repo "$GIFT_REPO" --data-root "$GIFT_DATA"`.
Repeat `--configuration` to stage only a pilot or a Pool shard. Use `--list`
to inspect the planned source directories without downloading. Source data
shared across multiple horizon tracks is downloaded once. Keep data staging
outside timed forecasts and avoid downloading the full snapshot on a control
machine.

The scorer verifies all saved keys against official rolling windows. Official
aggregates are geometric means of configuration scores normalized by Seasonal
Naive. The gate reports paired quality changes with dataset-cluster bootstrap
intervals and latency reduction with matched replay-block intervals. Partial
scores and timings are diagnostic and the gate refuses incomplete coverage.
The first forecast in each worker's actual execution order is reported
separately from model initialization and warm replay. Later configurations
retain their first-batch and warmup times.

For Pool runs, shard by assigning distinct configurations through repeated
`--configuration` arguments. Score each finished shard on CPU. Combine one
arm's scored shards with `python -m "$module.results" --gift-repo "$GIFT_REPO"
--merge shard-a.json shard-b.json`. Use the merged report in the gate command.
Shard merging rejects duplicate configurations or changes to the recorded
execution settings and retains the job IDs.

For configurations too large for one Pool job, keep the same batch size and
split whole groups of series with `--group-shard-count N` and
`--group-shard-index I` for each zero-based index. Pass every raw shard to the
CPU scorer with repeated `--run` arguments. It validates that every official
window appears exactly once and restores replay timings in official group
order before computing p95. Use separate CPU scoring invocations for separate
sets of configurations, then merge their scored reports.

### Portable Studio pilot

The [managed batch script](studio_native_causilo.sbatch) fetches the exact
toolkit commit on the assigned worker. It uses the registered runtime when
available and otherwise bootstraps pinned CUDA PyTorch into job scratch.
The pilot stages only its pinned Arrow inputs and the selected model's public
regression checkpoint. Staging and verification happen before timing.

On the linked Studio submission host, from a checkout of the published
commit, render and preview a Kumo pilot:

```sh
revision=$(git rev-parse HEAD)
sed -e "s/REPLACE_WITH_TOOLKIT_COMMIT/$revision/" \
    -e 's/^pilot_arm=causilo$/pilot_arm=kumo/' \
    -e 's/tfm-causilo-portable/tfm-kumo-portable/' \
    src/tfm_toolkit/tools/context/time_series_forecasting_context/studio_native_causilo.sbatch \
    > /tmp/tfm-kumo-pilot.sbatch
source /opt/gpu-studio/use.sh
studio submit --dry-run /tmp/tfm-kumo-pilot.sbatch
squeue --me
studio submit /tmp/tfm-kumo-pilot.sbatch
```

Omit the two Kumo substitutions for Causilo. Both arms of a model run
sequentially on the same GPU and store their score reports in the Studio
result lease. The Causilo pilot covers saugeen daily. The Kumo pilot also
checks the 900-step bizitobs application configuration. Full evaluation uses
the sharding and scoring steps above.

### NUMS Pool sweep

The [Pool manifest](nums-pool-causilo.yaml) uses eight GPUs on one node.
It stages the data and verified checkpoint once, then places each
series-group shard on the same GPU for both timing arms. Each CUDA worker
uses three runtime CPU threads. The sweep retains forecast shards and raw
timings in the run's result directory for scoring outside the GPU job.

Preview a bounded configuration tranche by overriding the manifest
command with exact configuration keys:

```sh
tool=src/tfm_toolkit/tools/context/time_series_forecasting_context
commit=$(git rev-parse HEAD)
nums submit --target pool --gpus 8 --site vessl \
  --manifest "$tool/nums-pool-causilo.yaml" --dry-run -- \
  env TFM_COMMIT="$commit" timeout 2h bash "$tool/nums_native_causilo.sh" /results causilo pool \
  hospital/M/short restaurant/D/short saugeen/D/short ett1/15T/short \
  bizitobs_application/10S/long solar/10T/long
```

The preview should show the same commit in the source snapshot and the
command. The explicit variable lets the forecast workers record that
revision without depending on Git metadata in the staged checkout. Use
this command override when submitting with the manifest.

Without the configuration arguments, the manifest requests all 97.
Long runs can use disjoint configuration tranches to keep time bounds
and resume from completed reports. If a worker rejects a configuration,
the launcher still starts the other arm and keeps complete forecasts.
The job exits nonzero if either arm loses a shard. Score each arm from
its retained shards in the CPU evaluator, using the same pinned raw data
revision. The scorer includes configurations marked predicted by every
shard, and the recommendation gate still requires all 97:

```sh
module=tfm_toolkit.tools.context.time_series_forecasting_context
for mode in reuse no-reuse; do
  shards=()
  for directory in "$RUN_DIR/$mode"/shard-*/; do
    shards+=(--run "$directory")
  done
  python -m "$module.gift_eval" --gift-repo "$RUN_DIR/official" \
    --pool-receipt "$POOL_JOB_ID" "$POOL_REQUEST_ID" \
    --data-root "$GIFT_DATA" "${shards[@]}" > "$RUN_DIR/$mode.json"
done
```

Get the job and request IDs from `nums status` for the fetched run. The
scorer records the receipt alongside the worker metadata and forecast
metrics. Merge completed scored tranches into one report per arm before
applying the full gate.

If one configuration exceeds the wall-clock budget, run disjoint groups
of eight shards. Set `TFM_POOL_SHARD_COUNT` to the total number of shards
and `TFM_POOL_SHARD_OFFSET` to the first shard in this job in the same
`env` command that sets `TFM_COMMIT`. For example, use a total of 16
and offsets 0 and 8 in two jobs. Keep the same configuration selection
and settings across all offsets. Score each arm with all 16 raw
`--run` paths and both `--pool-receipt JOB_ID REQUEST_ID` pairs.
The scorer accepts every shard exactly once and combines the raw
times into the original batch order.
