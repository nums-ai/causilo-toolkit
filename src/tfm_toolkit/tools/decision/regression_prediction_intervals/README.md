# Regression Prediction Intervals

Status: Development — correctness implemented; adoption unverified

## User workflow

- **When to use** — You have a fitted regressor and separate labeled calibration
  rows, and need bounds around future predictions.
- **Why use it** — An interval can support decisions that depend on how wide
  the plausible range is, with calibration adapted to the selected backend.
- **What to expect** — Lower and upper bounds at a requested nominal coverage.
  Coverage is evaluated over held-out rows and reported by split regime.

## TFM mechanism

Calibrate residuals from each backend's point predictions using a held-out
subset of the official training split. When the backend can supply matching
native quantiles, evaluate a conformalized quantile path using the same split.
Use past-only calibration for temporal tasks.

## Sources & license

[Conformalized Quantile Regression](https://papers.neurips.cc/paper_files/paper/2019/hash/5103c3584b063c431bd1268e9b5e76fb-Abstract.html)
defines the quantile calibration method. Use [MAPIE 1.6.0](https://pypi.org/project/MAPIE/1.6.0/)
as an external baseline ([BSD-3-Clause](https://github.com/scikit-learn-contrib/MAPIE/blob/v1.6.0/LICENSE)).
Verify the applicable backend and individual dataset terms before running or
publishing the evaluation. See the [shared registry](../../../../../docs/licensing.md#shared-registry).

## Evaluation

Use the pinned [BeyondArena Core2K split inventory](https://huggingface.co/nums-ai/causilo-1.5/blob/ec07168e1df86ba4b008ab6c11fdc2056f1f8ffb/benchmarks/beyondarena/split-results.csv)
for all 44 regression datasets and 554 splits. Pair comparisons on identical
backend outputs and calibration rows. At nominal 90% coverage, target 87–93%
empirical coverage per supported regime and at least 5% lower scaled interval
score and mean width versus the strongest matched-coverage MAPIE baseline.
Limit serving p95 overhead to 10% and report subgroup coverage.

## First implementation (development)

The Python-first calibration API is implemented; the adoption target above is
**unverified**. Point and symmetric CQR routes reproduce MAPIE bounds on identical
saved outputs. They cannot by themselves provide a 5% improvement over the same
algorithm. No backend/route is yet recommended on quality evidence.

```python
from tfm_toolkit.tools.decision.regression_prediction_intervals import RegressionIntervals

# predictor is already fitted on proper train, excluding calibration rows.
intervals = RegressionIntervals(predictor, coverage=0.9)
intervals.calibrate(X_calibration, y_calibration)
bounds = intervals.predict(X_query)  # DataFrame: lower, upper; query index/order
```

Inputs are pandas DataFrames and aligned numeric label Series. Duplicate query
indices are supported. Caller must keep the fitted predictor frozen and ensure
calibration is disjoint from proper train and official test. The tool does not
refit a predictor, infer a regression task from labels, or verify row provenance.
Nonfinite outputs, crossed native quantiles, insufficient finite-rank support,
and empty CQR intervals are rejected. Failed calibration leaves prior state intact.

For CQR, supply `quantiles=callable` returning an aligned DataFrame with columns
`lower`, `upper`, at the fixed native 5% and 95% quantiles for 90% coverage.
It must use the same proper-train fitted model as point predictions. This is an
explicit capability contract; the tool does not synthesize native quantiles.
The current shared Causilo adapter exposes points only. Causilo-native CQR can be
replayed from saved quantiles; live quantile integration remains pending.
Kumo and TabPFN adapter integration is pending. The common point route works
with any prepared `Predictor` exposing finite numeric regression outputs.

`protocol.calibration_partition` reserves 20% inside official train with IID,
whole-group, whole-timestamp, or disjoint-group chronological rules. Minimum
support is 50 calibration rows and two calibration groups. Group-time overlap
is rejected explicitly. Record every rejection before scoring test outcomes.

Run the offline example and correctness checks:

```sh
python -m tfm_toolkit.tools.decision.regression_prediction_intervals.example
python -m unittest discover -s tests
```

For baseline parity, install `MAPIE==1.6.0`, then replay a single saved split:

```sh
python -m tfm_toolkit.tools.decision.regression_prediction_intervals.benchmark \
  predictions.csv --metadata metadata.json
```

The CSV has `partition` (`proper_train`, `calibration`, `test`), `y`, and
`prediction`; optional `lower`, `upper` provide native quantiles. Metadata must
record Git revision, model/checkpoint, config, seed, official split hashes,
execution mode, device and job ID. The evaluator reports coverage, scaled width,
90% interval score, misses, exact MAPIE parity and measured deltas. It reports
MAPIE's default asymmetric CQR separately from symmetric CQR parity. Scale is
proper-train IQR, falling back to proper-train standard deviation then 1 when
below 1e-12. Test data never fits a correction or selects deployment coverage.

This replay is a correctness benchmark, not the full adoption evaluation.
Dataset-equal aggregation, paired uncertainty, prespecified supported slices,
matched-coverage curves, and all-backend serving measurements remain required.
The final comparison must include the strongest qualifying fixed comparator,
including asymmetric MAPIE CQR, rather than selecting symmetric CQR for a win.

### Implementation sources and output terms

The order statistic and CQR correction are independently implemented from the
methods; no upstream code or fixtures are incorporated. MAPIE 1.6.0 is an
optional external benchmark dependency under BSD-3-Clause. The offline example
and tests generate synthetic data with NumPy and use no model weights.
Research pilots may report aggregate metrics and provenance, excluding model
weights and raw source datasets. Dataset and model permissions must be verified
for each pilot and for the full inventory. The shared model registry above does
not grant a blanket license for all datasets or execution modes.

### Locally scaled research candidates

An optional `scale=callable` returns a strictly positive, finite, aligned Series.
The callable must be fixed using proper train or frozen model outputs before
calibration labels are examined. Scores divide by scale and query corrections
multiply by scale. The replay benchmark prespecifies native P95-minus-P05 width
as this scale, floored at 1e-6 times proper-train target scale, for point and CQR
candidates. These are native uncertainty routes, separately labeled from plain
point conformal. They remain experimental and have no measured adoption claim.
Serving measurements must include any inference needed to compute scale; a
callable that predicts native bands again can exceed the overhead budget.

## Pinned inventory preflight and measured pilot

Build the inventory before execution (both inputs are hash-checked):

```sh
python -m tfm_toolkit.tools.decision.regression_prediction_intervals.manifest \
  split-results.csv BeyondArena_tasks_metadata.csv > manifest.json
```

The official export is pinned above. Metadata is from TabArena/BeyondArena
revision `51f76f86f6d9550560d315da80d3f805b2c6697e`, path
`packages/tabarena/src/tabarena/benchmark/task/metadata/sources/data/BeyondArena_tasks_metadata.csv`.
The manifest preserves all 44 datasets and 554 splits, including 98 IID splits
that cannot provide 50 calibration rows at the fixed 20% holdout. Metadata
supplies group-time constraints on 39 splits; those constraints take precedence
over a grouped-only label. Dataset access, group support and chronological
eligibility still need data-level checks before execution.

[Studio pilot 4528](results/pilot-4528.json) used Causilo 1.5.1 light mode on
concrete-strength r0f0 with an H100, 548 proper-train rows, 138 calibration rows
and 344 official test rows. The cached official train/test hashes were reconciled
with the pinned export. Point coverage was 93.90%, scaled width 0.55005 and
scaled score 0.78666; symmetric CQR coverage was 92.15%, width 0.42365 and score
0.60861. Both exactly reproduced MAPIE, so their improvement was **0%**.
MAPIE default asymmetric CQR is separately reported. A single split does not
establish a regime coverage gate or paired dataset uncertainty.

Warm batch-32 p95 was 48.21 ms point-only versus 49.34 ms point interval (+2.34%).
Native bands were 52.69 ms versus 51.16 ms CQR interval; the apparent negative
overhead is timing noise, not a speedup claim. There were 3 warmups and 30 paired
measurements. These measurements cover the unscaled routes only.

The full adoption rule remains unchanged: each recommended backend/route must
improve both scaled 90% interval score and width by at least 5% against the
strongest same-backend comparator at matched coverage, cover 87–93% per supported
regime with sufficient independent units, have no >=5 percentage-point slice
coverage drop, and add at most 10% serving p95 overhead. Required coverage is all
44 datasets / 554 splits with explicit exclusions, all three available backend
routes, dataset-equal aggregation, dataset-level paired uncertainty and
within-dataset groups/temporal blocks. Keep TabPFN 10.3.0/v3.5 CQR separate as an
external adoption reference. No current result establishes these requirements.

For normalized CQR, `scale="native_width"` reuses the already computed native
bands in each request. Set `scale_floor` using proper train (the benchmark uses
1e-6 times its target scale). This avoids a second model call. A contract test
verifies one native inference per request; actual serving p95 still needs a
model measurement. Point intervals using a native scale need both point and
uncertainty outputs, so account for that full serving path separately.

For a declared cohort, run:

```sh
python -m tfm_toolkit.tools.decision.regression_prediction_intervals.cohort ledger.json
```
The ledger contains a `runs` list; each entry records `backend`, `dataset`,
`split_id`, `regime`, `status`, and relative `predictions` / `metadata` paths for
`ready` entries, or a `reason` for rejected/unrun entries. Aggregate metrics
weight splits equally within dataset and datasets equally within regime. Each
route retains its dataset/split/row denominators; missing cases are not successes.
A fixed-grid interpolation reports width at 90% attained coverage only where
operating points bracket 90%, without extrapolation or changing deployment.
This descriptive report still does not perform a full adoption decision.

The CQR replay also independently verifies MAPIE's default asymmetric tail
corrections. If a saved `median` column is provided, it supplies the third prefit
estimator. Older point-only-center captures use the frozen point estimator for
that unused center and disclose this in the result; native median capture is
required for a full documented prefit-quantile contract. It does not affect the
interval bounds used in the reported pilot parity check.

### Strict provenance replay

Set ledger `provenance_policy` to `strict`, `inventory` to the generated pinned
manifest path, and `backends` to the complete declared backend list. Strict
replay checks the canonical inventory hash and reports missing backend/split
pairs. Saved CSVs must include globally unique `row_position` and
`train_ordinal` (the row's ordinal in original official train). Reconstructing
that original order must reproduce the pinned official train hash; test row
order must reproduce the pinned test hash. Metadata row hashes and required
model/Git/config/seed/device/job provenance are checked as well.

Grouped or temporal CSVs must also carry aligned `calibration_group` and/or
`calibration_time` values for train rows. Replay recomputes the prespecified
partition from those values and seed 42. Dataset source receipts still need
independent validation in the capture job; row identity verification does not
prove the saved labels match a source file. Legacy captures without these
proof fields remain explicitly `descriptive` and cannot establish full
benchmark provenance.

### Isolated Studio capture

The tool-owned `backends/causilo.py` research adapter exposes point and native
P05/P50/P95 from the same fitted Causilo model. Shared Predictor/adapters remain
unchanged. `capture.py` supports development Concrete captures with tool-owned
backend adapters and preserves all other inventory entries as unrun/ineligible. It verifies
source receipts and checkpoint SHA-256, records native medians/train ordinals,
checks strict provenance, and measures batches 1/32/128 on the first split.

Use the committed `benchmarks/nums.yaml` with a fresh 32-character UUID request
ID. From a clean isolated checkout on the submission host, activate Studio and
check `squeue --me`, then preview with `nums submit --target studio --gpus 1
--manifest <tool>/benchmarks/nums.yaml --request-id <id> --dry-run -- bash
<tool>/benchmarks/run.sh <full-source-commit> <id>`. Inspect the archived commit,
prepared environment and both immutable input hashes. Submit identical arguments
without `--dry-run`; retain and monitor that request through completion. This
stages committed source at `/workspace`; no submission-host `/home` path is used.

The wrapper bounds its process group to four CPU affinities, a sampled 24 GiB
RSS budget, and 840 seconds, with a private resource audit. Managed Studio's
actual scheduler profile is recorded separately; these are application guards,
not invented scheduler resource reservations. The prepared runtime remains read
only; benchmark packages install into private scratch outside retained outputs. The Linux worker
requires `/proc` for resource monitoring. Results retain raw predictions privately
and produce a strict dataset-equal evaluation; publish only approved aggregate
metrics and provenance. This is a development capture, not full-goal completion.

The checked 18-split Causilo cohort is recorded in
[`results/cohort-4606.json`](results/cohort-4606.json). It reproduces point MAPIE
bounds on 18/18 splits and symmetric CQR on 16/18, with two empty-band rejections
retained. Native-scaled CQR does not meet the 5% score/width target; its width is
0.70% worse than symmetric CQR at matched 90% on the 16 common diagnostic splits.
Five of nine measured p95 cells exceed 10% overhead. No recommendation follows.

For Kumo or the separate TabPFN v3.5 external research reference, pass
`capture kumo` or `capture tabpfn` as the third/fourth arguments of `run.sh`.
These use the frozen `concrete-<backend>.json` one-split smoke configurations,
install pinned SDKs privately, download/checksum the pinned model into worker
scratch, then disable Hub network access for inference. The TabPFN arm is for
user-confirmed permitted professional noncommercial/internal research. Models
and dataset rows are not redistributed. CPU-only preflight uses arguments
`preflight all` with `nums-preflight.yaml` and zero GPUs. A preflight/import pass
is not model validation; record completed capture evidence separately.

The one-split Kumo smoke is checked in
[`results/kumo-4622.json`](results/kumo-4622.json): point and CQR reproduce MAPIE
exactly, and all nine measured p95 cells are within 10%. Native-scaled CQR has
only 0.24% nominal score and 4.03% nominal width gains. Its strongest CQR baseline
grid does not bracket 90%, so no extrapolated matched-coverage win is reported.
This does not establish backend adoption or full benchmark coverage.

`source_data.py` verifies published source receipts, original official positions
and complete feature/label alignment. It preserves policy columns and validates
groups/times only inside the selected official train. `capture.py` derives the
separation policy from the checksum-pinned inventory; expanded datasets must
record their existing approved research permission basis. Group/time values are
saved for strict replay; group-time clocks never trigger an IID fallback.

For a bounded CPU-only source audit, use `benchmarks/nums-data-preflight.yaml` with zero
GPUs and `run.sh <commit> <request> data_preflight causilo`. The committed
`permission-decisions.json` records 33 inspected research bases and 11 pending
permission/access evidence cases; pending means missing evidence, not a ban.
The audit declares all 554 entries before loading source outcomes, checks only
approved cases, and retains source failures and partition exclusions. It fits
no model and cannot establish any quality target. Apply the same job/resource
and monitoring rules as model captures.

`nested.NestedQuantileIntervals` is an experimental fixed-grid alternative:
calibration uses native quantiles .001 through .999 and selects one central
band by the exact finite rank; serving requests its selected endpoints once.
It rejects the unbounded sentinel explicitly. Its IID marginal coverage
construction assumes a frozen, monotone quantile family coherent across full
grid/pair requests, batches and calls; successful finite returns have no
conditional guarantee. Real backend coherence, benchmark quality and serving
cost remain unverified. Saved q001..q999 columns enable its benchmark route,
fixed diagnostic grid and slices. It carries no 5% improvement claim.

Captures now save verified predictions, metadata and a ready ledger entry before
starting serving measurements. A timeout can therefore leave reusable outputs
with an explicit pending/running timing status; it cannot establish a latency
pass. Completed timing failures likewise remain separate from valid predictions.
The optional balanced serving follow-up reports total interval/point cost as
well as incremental interval/native cost, and retains its original observations
and block uncertainty. Original pilot latency failures remain in the evidence.

The committed `grid <backend>` profile captures a development grid and checks
observed full-grid/native, selected-level, batch and reversed-order agreement.
It caps total rows at 2,000 as an explicit development guard, not a provider
prohibition. Failed or incomplete live audits reject only the nested route;
valid point/CQR outputs remain usable. `serving <backend>` selects the frozen
300-sample, twelve-cell protocol v2. Neither profile has completed real-model
verification yet. Concrete is development data; retain that provenance when
reporting the complete inventory and any held-out-dataset sensitivity analysis.

For expanded captures, all three providers receive the same caller-selected
context: every proper-train row up to 200,000, otherwise a seeded uniform
no-replacement subset in original proper-pool order. This matches the pinned
export's **budget**, while making the caller selection explicit; it is not a
claim that native provider sampling policies coincide. Record context hashes
separately from the full proper-training pool, which continues to define target
scale and slice cutpoints. Strict replay verifies the optional context proof.

Shared benchmark feature preparation fits typed datetime origins on the full
proper-training features only, converts them to float64 UTC days, and preserves
every column. Raw group/time vectors remain separate for split proofs. Native
SDK preprocessing is recorded separately; TabPFN captures checkpoint-resolved
input limits. Kumo's default wrapper rejects more than 500 features. An explicit
`kumo_native_feature_selection` capture option permits its SDK-native
ShuffleColumns/SelectColumns(500) profile, records its cap and unexposed internal
selection, and never claims every feature was used. These expanded input/context
profiles require new real-model verification; historical smoke results retain
their original source/configuration.
