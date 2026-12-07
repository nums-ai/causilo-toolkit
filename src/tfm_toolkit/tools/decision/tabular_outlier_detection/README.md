# Tabular Outlier Detection

Status: Implementation in progress; adoption criterion unverified.

## User workflow

- **When to use** — Rank held-out numeric rows for review using a fixed, unlabeled
  training table. At least two numeric columns and two training rows are required.
  Use PyOD kNN or Isolation Forest when a CPU fit-once detector suffices.
- **Why use it** — A foundation model can predict each column from the others;
  dependency violations may reveal anomalies missed by marginal distance rules.
  This is a proposed benefit until the full benchmark passes.
- **What to expect** — A Series of mean absolute residuals divided by train-only
  interquartile scales, with larger scores indicating less predictable rows.
  Scores are rankings, not calibrated anomaly probabilities. Prepared predictors
  can reduce repeated context preparation at the cost of one model/cache per
  target. Wide tables can consume substantial memory.

## Python API and input contract

```python
from tfm_toolkit.backends import Causilo
from tfm_toolkit.tools.decision.tabular_outlier_detection import ResidualOutlierDetector

# X_train and X_held_out are separate numeric pandas DataFrames with the same columns.
detector = ResidualOutlierDetector(
    lambda: Causilo("regression", device="cuda"),
    reuse=True,
)
detector.fit(X_train)                  # no anomaly labels accepted
scores = detector.score_samples(X_held_out)
```

Query order and duplicate index labels are preserved. Column order may differ;
columns must be unique and match training exactly. Missing values use train
medians. Entirely missing train columns and infinities raise an error. Constant
train columns use their constant value; zero IQR falls back to train standard
deviation, then one. Categorical probabilities are not yet implemented. Numeric
category codes remain numeric regression targets and are not silently labeled as
categorical probability scoring.

`max_targets=None` predicts every column. A positive target budget selects a
fixed seed-controlled subset without labels; all other columns remain available
as predictors. Report the target budget whenever used. `reuse=False` re-prepares
identical full train contexts for every batch as the mechanism control.

Run the offline example:

```sh
python -m tfm_toolkit.tools.decision.tabular_outlier_detection.example
```

It demonstrates a dependency break with synthetic data and least squares, and
makes no foundation-model performance claim.

## TFM mechanism and backend modes

The tool converts each selected feature into a regression target and withholds
that feature from its predictors. It invokes the shared `Predictor`; model
weights stay fixed. Training anomaly labels are never used. Scaling, missing
value handling and target selection use train data only.

| Backend | Local path | Current verification |
| --- | --- | --- |
| Causilo 1.5.1 | Shared Causilo regression adapter | Detector GPU validation pending |
| Kumo Tabular | `structured-data-models==0.3.0`, v1.0.1 weights, numeric default recipe, q500 median | GPU smoke pending; separate model/cache per target |
| TabPFN 3.5 | `tabpfn==10.3.0`, explicit licensed checkpoint path, regression | Permission and compatibility preflight pending |
| Official TabPFN density | Extensions 0.6.3, three estimators, permutations 1/3/10 | Separate specialist arm; not a residual route |

Hosted endpoints are not part of this implementation. Kumo requires Python 3.11 or newer. Its default recipe can limit a wide table
to 500 predictor columns per estimator; report this input exclusion.
Kumo uses its train-fitted default recipe and a fresh seeded generator per
target, with separate model/cache ownership. No external ensemble is added. TabPFN requires an explicit
checkpoint rather than following a moving default. The benchmark enforces SHA256
`ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3`
for the standard unified 3.5 checkpoint; a different checkpoint is a different arm. More backend/mode coverage
must be demonstrated before claiming support.

## Evaluation

Source of truth: [Notion #2](https://app.notion.com/p/42f90e8b99738158adabc026d511d7b1).
Frozen ADBench revision: `3dac8221081e190f157d78e93bfa8867f90d0965`.
`adbench-manifest.json` records 57 source datasets, 121 files, 215 runs with
Git blob hashes. Classical uses seeds 1/2/3; embedding class variants use seed 1.
Average seeds and class variants within source, then weight each source equally.
Report Classical 47, embeddings 10 and full 57 separately, including failures.

The runner independently reproduces upstream label-free sampling: duplicate to
1000 rows when smaller, sample to 10000 when larger, then a 70/30 stratified split
using the RNG state after sampling. Fit MinMax preprocessing on train. This
upstream duplication can put copies of a source row on both sides of the split;
the split record explicitly counts this overlap. The toolkit does not describe
that as unique-source separation. An optional deterministic train-only cap uses
a separate RNG and must be identical across foundation-model arms.

Anomaly labels stay with the evaluator. Use upstream sklearn AP, AUROC and the
fraction of positives in the top `ceil(.01 * test_rows)` scores. Ties break by
stable query order. Keep every final partial batch of 256. Warm first, then time
three complete scoring passes, synchronizing CUDA and including query transforms
and scoring-time refits. Report preprocessing, initial fit, peak RSS/CUDA memory,
per-batch p95 and total batch time separately. Save predictions for CPU reporting.

Practical references are pinned PyOD 3.6.9 KNN and IForest defaults (seeded),
choosing the single fixed method with best Classical macro AP, never a per-dataset
oracle. The official density specialist uses the pinned Extensions example with
3 estimators and 10 permutations, plus a prespecified frontier at 1 and 3. Its
negative log-density scores and any unrelated-query sensitivity must be reported
without patching the upstream method.

The complete adoption target for each recommended detector is Classical macro
AP at least 0.02 above the fixed PyOD reference with no Precision@1% loss;
full-57 macro AP within 0.01 of official TabPFN density; and at matched scores,
warm p95 at least 30% lower than the same-backend reprepare control. Report
source-paired bootstrap intervals, wins/losses, all exclusions/caps/timeouts and
backend/version/device/mode. Compare Causilo and TabPFN on the same accelerator.
Uncertain results or missing/failed baselines are inconclusive. A pilot cannot
satisfy this target.

### Reproduction

```sh
python -m pip install -e '.[outlier-benchmark]'
python -m unittest discover -s tests
python -m tfm_toolkit.tools.decision.tabular_outlier_detection.benchmark \
  --synthetic --route pyod-knn --output results/knn.json
# For approved local ADBench files (bytes checked against pinned Git blob):
python -m tfm_toolkit.tools.decision.tabular_outlier_detection.benchmark \
  --data /approved/14_glass.npz \
  --manifest-path adbench/datasets/Classical/14_glass.npz \
  --seed 1 --route pyod-iforest --output results/glass-iforest-1.json
python -m tfm_toolkit.tools.decision.tabular_outlier_detection.report \
  results/glass-iforest-1.json --output results/coverage.json
```

For models, install the appropriate optional extra, select `--route`, and use
`--device cuda` in a bounded remote allocation. `--checkpoint` must point to the
approved TabPFN 3.5 checkpoint; record and verify its SHA256. The runner logs Git
commit, dirty state, package versions, config, manifest/split/data hashes, device,
job ID and saved prediction hash. The current coverage report preserves all 57
outcomes and cannot certify adoption without the remaining audit gates.

### Full-suite orchestration

`run_suite.py` enumerates every seed/variant and launches one bounded child
process per case. Data preparation and scoring share one complete case deadline;
all worker descendants are cleaned up on timeout or parent shutdown. Missing
data, failures and timeouts produce explicit outcomes;
none disappear from the denominator. It defaults to planning only and refuses
to overwrite an existing output root. Dataset download is opt-in and checks the
pinned Git blob; use it only for approved data inside an approved remote job.

```sh
python -m tfm_toolkit.tools.decision.tabular_outlier_detection.run_suite \
  --routes pyod-knn pyod-iforest --data-root /approved/adbench \
  --output-root /results/cpu-plan
# In a bounded remote job, add --execute; add --download-approved-data only
# when the approved files need fetching. Both CPU arms schedule 430 cases.
```

Run foundation arms with identical prespecified train/target budgets and run
their controls separately with `--disable-reuse`. Run official density at each
prespecified permutation count. The latency gate is the reduction in the mean
of per-source p95 values (average seeds/variants within source first), with
source-paired bootstrap confidence intervals. Saved-prediction hashes, quality,
split, config, software, commit, machine and accelerator must match controls.
All successful artifacts have their hashes, quality metrics, split metadata and
complete 256-row repeated timing counts verified. External quality references
must share held-out rows and preprocessing; foundation arms must also share exact
train rows and caps. Keep these checks separate from permission and
density-query preflight evidence.

### Studio smoke

After CPU correctness tests, activate `/opt/gpu-studio/use.sh` on node-05 and
check `squeue --me`. Use the included committed-project manifest:

```sh
nums submit --target studio --gpus 1 --name outlier-causilo-smoke \
  --manifest src/tfm_toolkit/tools/decision/tabular_outlier_detection/nums-studio.yaml \
  --dry-run
# Inspect the pinned environment/assets and bounded worker allocation, then
# run the same command without --dry-run. Record the returned NUMS request ID.
```

The manifest stages committed source, uses the registered
`tabular-eval-runtime:v1` environment and read-only
`causilo-1-5-checkpoints:v1` asset, saves to `RESULT_DIR`, and limits each smoke
process to 600 seconds. It installs optional packages in a per-job scratch
virtual environment, keeping the registered runtime unchanged. Job 4550
verified worker staging but failed before inference because the base image had
no installed Causilo distribution; the scratch installation addresses that gap. The managed profile reserves one GPU and ten CPUs
(with a fixed memory bound); the workload limits its math threads to four.
Monitor `nums status`, `nums logs`, `nums results`, and `nums fetch` through
completion. Keep at most one outstanding Studio job from this chat.

Current Studio policy rejects direct sbatch. A shell-path attempt submitted
job 4540, which failed after 14 seconds: managed shell jobs filter caller
environment variables and isolate worker scratch, so they cannot rely on a
login-host checkout. Committed-project submission avoids that assumption.

## Measured results

Initial CPU contract suite: 28 tests passed, including score parity between reuse
and reprepare, feature withholding, unlabeled fit, order, train-only imputation,
constant columns, input failures and failed-refit state. This is interface
evidence only. Nine small parity checks against the unmodified pinned upstream generator pass
for dataset sizes 20, 1200 and 10001 across seeds 1/2/3 (duplicate, unchanged and
cap branches). Wheel install/import includes the frozen manifest. Full-57 quality
and model speed deltas remain unmeasured.

## Sources & license

- **Independent implementation** — Conditional residual workflow and experiment
  orchestration authored here. No upstream detector code or datasets are bundled.
  The toolkit's source-license decision remains separate.
- **Runtime dependencies** — Shared registry `causilo-code`, `causilo-1.5-weights`,
  `kumo-code`, `kumo-weights`, `tabpfn-code`, `tabpfn-3.5-weights` in
  [licensing guide](../../../../../docs/licensing.md). Optional local model
  acquisition is explicit; this tool accepts no model terms automatically.
  Kumo runtime 0.3.0 is Apache-2.0; weights v1.0.1 use OpenMDW-1.1.
- **Benchmark dependencies** — [ADBench pinned code/data catalog](https://github.com/Minqi824/ADBench/tree/3dac8221081e190f157d78e93bfa8867f90d0965)
  informs split semantics and manifest. Its BSD-2-Clause code license does not
  grant blanket dataset redistribution rights. Original source dataset terms
  apply; MVTec-AD is CC BY-NC-SA 4.0. Do not redistribute raw embedding data.
  [PyOD 3.6.9](https://pypi.org/project/pyod/3.6.9/) is an external BSD-2-Clause
  dependency. [TabPFN Extensions 0.6.3](https://github.com/PriorLabs/tabpfn-extensions/tree/v0.6.3)
  is an external Apache-2.0 comparator, not incorporated code.
- **Weights and outputs** — Causilo 1.5 and TabPFN 3.5 have noncommercial
  evaluation restrictions, separately from runtime source terms. Internal
  noncommercial research/evaluation is authorized for this benchmark. Keep model
  results local pending tool-maintainer publication review; commercial use needs
  separate permission.
  Keep per-row predictions local; proposed public artifacts are independently
  authored code, aggregate metrics and reproducibility metadata. No weights,
  raw tables or embedding files are intended for redistribution.
- **Method reference** — [uLEAD-TabPFN](https://arxiv.org/abs/2604.20255) is a
  research reference only; a runnable public out-of-sample implementation has
  not been verified and no material is incorporated.
