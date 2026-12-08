# Global Feature Importance

Status: Implemented. Comparative evaluation in progress.

## User workflow

- **When to use** — Rank groups of columns for a fitted tabular predictor with labeled
  validation data. Use the returned shortlist to investigate inputs or decide what to refit.
- **Why use it** — Correlated columns can carry the same signal. Keeping or masking
  them together avoids treating proxies as separate decisions.
- **What to expect** — Signed loss reductions, ranked group names and their member
  columns. Compute depends on groups, paths, donor rows and the backend. The benchmark
  tests whether the shortlist improves retained-feature decisions.

## TFM mechanism

Call `rank_groups(predict, X, y, groups, loss, background=train_donors)`
from `tfm_toolkit.tools.interpretation.global_feature_importance`. For regression,
pass a fitted `Predictor.predict` or another callable returning one numeric value
per row. For classification, pass the prepared backend's probability callable
and a scalar loss that uses its class order. In either case the callable must
preserve row order and be invariant to batch composition. The same fitted model
and inference context serve every mask.

Use training-only groups and donors. `discover_groups(training)` forms connected
components from absolute Spearman correlations at a default threshold of 0.9.
Categorical and constant columns are singletons. You can supply a domain partition
as a mapping from group names to member columns. Every column must appear once.

The tool samples coalition paths in pairs with reversed order. Each coalition
replaces all missing columns with values from a single training donor at a time
and averages predictions over the given donors before computing loss. It caches
coalition losses within each call and reuses them on later paths. Scores average
the loss reduction gained when a group enters a coalition. Negative scores are
possible and remain signed. `max_evaluations` bounds scored rows in multiples of
the validation size. `batch_rows` limits the rows passed to any prediction call.

`GroupRanking.scores` maps group names to scores in descending order.
`retained_columns()` returns the member columns in the top half of groups,
rounded up. Feature retention is a separate downstream decision. Evaluate it
with a fresh fit and an untouched test partition.

```sh
python -m tfm_toolkit.tools.interpretation.global_feature_importance.example
python -m unittest discover -s tests -p test_global_feature_importance.py
```

The example ranks `('signal', 'proxy')` first and retains both columns. The
tests check that correlated columns stay paired through perturbation, the ranking
respects its prediction budget, an invalid group partition fails, and exact
attributions conserve loss on a fixture.

## Evaluation

The [benchmark protocol](https://app.notion.com/p/42f90e8b997381a2abc8ca36938ecd34)
specifies 60 exact-oracle cases and the full TabArena v0.1 workload of 51 datasets
and 816 official splits. Fit and define groups inside official train, derive
rankings on an inner validation partition, and then refit on official train for
each retained-feature arm. Score once on official test. Keep the full model
as context and log failures and exclusions.

```sh
python -m tfm_toolkit.tools.interpretation.global_feature_importance.benchmark --seeds 30
python -m tfm_toolkit.tools.interpretation.global_feature_importance.smoke --backend causilo --device cuda
```

Install the pinned evaluation dependencies in an isolated environment. Install
only the backend package for the mode being run.

```sh
python -m pip install -r src/tfm_toolkit/tools/interpretation/global_feature_importance/requirements-benchmark.txt
python -m tfm_toolkit.tools.interpretation.global_feature_importance.benchmark --seeds 30 --baselines
python -m tfm_toolkit.tools.interpretation.global_feature_importance.tabarena run --backend causilo --device cuda --task 363621 --max-splits 1 --output work/gfi-pilot
python -m tfm_toolkit.tools.interpretation.global_feature_importance.tabarena report work/gfi-pilot --verify-predictions
```

Omit `--task` and `--max-splits` for the full run. Use distinct output directories
for each backend and optional disjoint `--shard` and `--shards` values. Copy
records and prediction evidence together when moving results to CPU storage.
Use `--retry-failed` to resume failed or interrupted attempts with the same
configuration. Report every backend's results against the complete manifest.

The external ranking uses up to 64 inner validation rows and an identical
four-row training background for Toolkit and SAGE. It caps Toolkit work at the
raw row budget of 16 repeats of grouped permutation. Toolkit can finish below
the cap when it reuses coalition losses. SAGE uses a convergence threshold of
0.025, batches of 16 and a hard cap of 1,024 permutations. The report records
when it reaches the cap without convergence. Ranking loss is mean squared error
or log loss. Official test loss is RMSE, log loss or one minus AUC, as declared by
the dataset's TabArena task. Paired changes are aggregated within each dataset
with a relative denominator floor of 1e-6 and 2,000 dataset bootstrap resamples.

| Backend | Local runtime | Mode |
| --- | --- | --- |
| Causilo | `causilo==1.5.1` | Causilo 1.5, default ensemble and KV cache |
| Kumo Tabular | `structured-data-models==0.3.0` | Small v1.0.1, eight estimators and context cache |
| TabPFN | `tabpfn==9.0.0` | TabPFN 3.5, eight estimators and fitted preprocessors |

For TabPFN set `TABPFN_GFI_CHECKPOINT` to the approved local checkpoint described
by `model_modes.py`. The runner reports package and checkpoint identity, Slurm
job ID, execution mode, device, train/test fingerprint and failures. The
benchmark uses prepared local model callables because the common Predictor
currently exposes point predictions. No hosted requests are needed.

The proposed thresholds are nDCG@5 ≥ 0.95 against the exhaustive oracle, median
official loss ≥ 2% lower than Scikit-Explain 1.0.0 grouped permutation at the same
ranking budget, wins on ≥ 60% of eligible datasets, absolute median relative
change in official loss ≤ 1% against
SAGE 0.0.6, and p95 ranking latency ≥ 30% below SAGE. Measure and report the
comparisons by backend, including dataset-paired uncertainty and split coverage.
The latency includes grouping and ranking, with retained-feature retraining
reported separately.

### Managed Studio pilot

From the submission host, activate the scheduler environment and pick the
committed pilot manifest. The Causilo pilot uses the prepared
`causilo-1-5-checkpoints:v1` input. For Kumo, select `nums-studio-kumo.yaml`
and pass `kumo` after the script path.

```sh
source /opt/gpu-studio/use.sh
squeue --me
tool=src/tfm_toolkit/tools/interpretation/global_feature_importance
nums submit --target studio --gpus 1 --manifest "$tool/nums-studio.yaml" --dry-run -- env GFI_GIT_COMMIT="$(git rev-parse HEAD)" timeout 25m bash "$tool/studio-pilot.sh"
```

After a ready preview, repeat the command without `--dry-run`. Monitor the
returned request with `nums status` and `nums logs`. The smoke uses generated
regression, binary and multiclass workloads. The pilot runs one official binary
split and recomputes each arm's test loss from retained prediction evidence.

### Full NUMS Pool benchmark

Preview the eight-GPU single-node run. Full mode runs a real-model smoke
check on one assigned GPU before it starts the eight shards. Keep the prepared checkpoint input for
Causilo. For Kumo, select `nums-studio-kumo.yaml` and pass `kumo full`.
For TabPFN, use a copy of the model manifest with the approved checkpoint
mounted read-only and provide its exact in-job path as
`TABPFN_GFI_CHECKPOINT`.

```sh
tool=src/tfm_toolkit/tools/interpretation/global_feature_importance
nums submit --target pool --gpus 8 --manifest "$tool/nums-studio.yaml" --dry-run -- env GFI_GIT_COMMIT="$(git rev-parse HEAD)" bash "$tool/studio-pilot.sh" causilo full
```

Check the pinned environment and checkpoint in the preview. The full mode
assigns disjoint official splits to the eight visible GPUs and saves each
split, per-shard logs and a verified aggregate report under the result mount.
A successful process exit alone does not establish benchmark coverage or
acceptance. Inspect the report for missing or failed splits and every
comparison threshold. For an independent CPU audit, fetch shards from one
completed Pool request. Save `nums status --json REQUEST_ID` alongside the
artifacts and pass its path as `report --verify-predictions --pool-status FILE`.
This records and checks the run's scheduler job and committed source revision.

### Measured results

The CPU run at `a779c1e405a070d8029bcbfabcc3b4150bbd0b01` completed all
60 exact fixtures. Mean nDCG@5 was 0.99936 on independent fixtures (minimum
0.99308) and 0.99948 on correlated fixtures (minimum 0.99375). These fixtures
measure ranking fidelity to their empirical coalition game. Official
retained-feature loss and backend latency require separate model runs.

## Sources & license

- [SAGE](https://github.com/iancovert/sage) is a method reference. Toolkit
  independently implements coalition sampling and cache reuse. The pinned
  [SAGE baseline](https://github.com/iancovert/sage/tree/v0.0.6) runs as a
  separate Python dependency under the [MIT license](https://github.com/iancovert/sage/blob/v0.0.6/LICENSE).
- [Scikit-Explain](https://scikit-explain.readthedocs.io/en/latest/notebooks/permutation_importance_tutorial.html)
  is the grouped permutation baseline. Invoke the pinned package as a separate
  dependency under the [MIT license](https://github.com/monte-flora/scikit-explain/blob/v1.0.0/LICENSE).
- The exact regression fixtures are generated from original code. The
  [pinned TabArena manifest](https://github.com/autogluon/tabarena/blob/34e00135ce99d9cfd53275319a1855a40b14e43d/packages/tabarena/src/tabarena/benchmark/task/metadata/sources/data/TabArena-v0.1_tasks_metadata.csv)
  identifies datasets with individual OpenML terms. The pilot dataset
  [Blood Transfusion Service Center v2](https://www.openml.org/d/46913) is CC BY 4.0. Intended publication is
  aggregate metrics and reproduction configuration. Keep row-level predictions
  and evaluation caches in the controlled environment.
- Local model modes use `causilo-code`, `causilo-1.5-weights`, `kumo-code`,
  `kumo-weights`, `tabpfn-code` and `tabpfn-3.5-weights` from the project's
  [licensing registry](../../../../docs/licensing.md). The TabPFN owner must
  provide an approved local checkpoint. Benchmark mode does not fetch TabPFN weights.
