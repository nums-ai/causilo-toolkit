# Per-Prediction Feature Attribution

**Status — Benchmark design.** Implementation, runner, and measured results are
pending.

A user inspecting a TFM prediction wants signed contributions for the original
input columns. The proposed implementation scores masked query variants in
batches against the same labeled context used for the original prediction.
Where a backend exposes reusable context state, reuse it across those calls.
The hypothesis is that this reduces the cost of an interactive explanation
while preserving the attribution values and the prediction being explained.

## Sources and use

| Role | Source | How this feature uses it |
| --- | --- | --- |
| Method reference | [Lundberg and Lee, 2017](https://arxiv.org/abs/1705.07874) | Use Shapley values to define the signed feature contributions to one prediction. |
| Method reference | [Covert and Lee, 2021](https://proceedings.mlr.press/v130/covert21a.html) | Use the regression-based estimation and convergence analysis to inform the budgeted comparison. |
| Related TFM implementation | [Rundel et al., 2024](https://arxiv.org/abs/2403.10923) · [tabpfn_iml implementation](https://github.com/david-rundel/tabpfn_iml/blob/7bd39bc2e6b2f7a16602983c01086e962db45c37/tabpfniml/methods/kernel_shap.py) ([MIT](https://github.com/david-rundel/tabpfn_iml/blob/7bd39bc2e6b2f7a16602983c01086e962db45c37/LICENSE)) · [shapiq's TabPFNExplainer](https://github.com/mmschlk/shapiq/blob/fc94eab6e4fe59e9e298d3e6eb6c59cb61c1c9a5/src/shapiq/explainer/tabpfn.py) | Their remove-and-recontextualize workflow changes the input features in the training context for each coalition. It defines a separate explanation game. The primary benchmark keeps that context fixed. |
| Benchmark dependency | [SHAP 0.54.1 PermutationExplainer](https://github.com/shap/shap/blob/4f8a9c97fb0ea4ce4b3c023f7aa6e86f4780610d/shap/explainers/_permutation.py) · [MIT license](https://github.com/shap/shap/blob/4f8a9c97fb0ea4ce4b3c023f7aa6e86f4780610d/LICENSE) | Run the installed package as the practical permutation baseline. |
| Benchmark dependency | [shapiq 1.9.0 KernelSHAP](https://github.com/mmschlk/shapiq/blob/fc94eab6e4fe59e9e298d3e6eb6c59cb61c1c9a5/src/shapiq/approximator/regression/kernelshap.py) · [MIT license](https://github.com/mmschlk/shapiq/blob/fc94eab6e4fe59e9e298d3e6eb6c59cb61c1c9a5/LICENSE) | Run the installed package on the same coalition values as a budgeted challenger. |
| Benchmark workload | [TabArena v0.1 split manifest](https://github.com/autogluon/tabarena/blob/34e00135ce99d9cfd53275319a1855a40b14e43d/packages/tabarena/src/tabarena/benchmark/task/metadata/sources/data/TabArena-v0.1_tasks_metadata.csv) · [TabArena repository license](https://github.com/autogluon/tabarena/blob/34e00135ce99d9cfd53275319a1855a40b14e43d/LICENSE) | Use the manifest to resolve each OpenML task. Track the terms of each underlying dataset version separately from the project's Apache-2.0 code license. |
| Model runtime | [Shared registry](../../../docs/licensing.md#shared-registry) | Target local Causilo 1.5, Kumo Tabular, and TabPFN 3.5 integrations. Record registry IDs, actual package and checkpoint versions, and execution mode per run. Verify applicable service and data terms separately for any hosted follow-up. |

The proposed toolkit implementation is independent. The two estimator packages
are benchmark-only, with their upstream licenses recorded above. Any future
port of upstream code should record the source revision and paths, what changed,
and the notices required for distribution.

**Planned publication** — Aggregate fidelity, coverage, and timing by backend.
Dataset-specific terms and the intended use of each checkpoint remain pending
for a full run and publication. The implementer should record the task ID,
dataset version, source terms, and permitted use as part of the run manifest.
Use project-authored synthetic fixtures for the offline audit.

## Benchmark

Use all 51 datasets from the pinned TabArena manifest, with official repeat 0
and fold 0. Sample 32 held-out query rows and 32 training background rows per
dataset with a recorded seed. The 18 datasets with at most 10 original
features form the exact audit. Add small synthetic games covering linear and
interaction effects, categorical inputs, correlated donors, and near-zero
attributions.

1. **Fix the prediction game.** For a query and a feature subset, retain those
   query values and replace all other columns from each of the 32 donor rows.
   Average the scalar predictions over donors. Mask before preprocessing and
   hold the class predicted on the unmasked query fixed for all masks. For
   regression, use the original prediction scale. Every explainer receives
   the same model, context, donors, and scalar output.
2. **Check that batching preserves the game.** Compare masked-query predictions
   across scalar and batched calls with the same context and frozen prediction
   settings. If a backend's output depends on the query batch, use a common
   reference batching policy for that comparison. Attribute any optimization
   only to a route that preserves the reference output within the declared
   numerical tolerance.
3. **Check attribution fidelity.** Enumerate every subset in the exact audit
   and synthetic fixtures. On wider tables, compare to an independently seeded,
   higher-budget estimate with a predeclared convergence rule. Report the
   convergence rate. Measure signed normalized L1 error, top-3 nDCG using
   absolute reference contributions as relevance, and the residual between the
   prediction and the baseline value plus all contributions. Score near-zero
   reference vectors separately using absolute error.
4. **Check interactive cost.** Compare SHAP, shapiq, and the toolkit on the same
   backend at predeclared budget points. Give all methods the same access to the
   backend's normal reusable state. Compare the toolkit with its optimization
   disabled at the same coalition schedule to isolate the effect of context
   reuse or batching. Report warm single-query p95 including masking,
   preprocessing, inference, and attribution. Log setup time, peak memory,
   coalition evaluations, scored rows, and backend calls separately.

### Success criterion

| Measure | Proposed target |
| --- | --- |
| Exact-audit accuracy | Median of dataset-level median normalized L1 at most 0.10 and top-3 nDCG at least 0.95. Normalized L1 is within 0.02 absolute of the strongest qualifying baseline. |
| User-facing speed | At matched fidelity, warm single-query p95 at least 30% lower than the fastest qualifying SHAP or shapiq configuration on the same backend. |
| Coverage | Finite explanations on every supported dataset. Report completion out of all 51 datasets, exact-audit coverage out of 18, and any failed, unsupported, or nonconverged cases. |

Report each backend separately. For the speed gate, compute the geometric
mean of paired dataset-level p95 ratios. The run record should include the runner
command, toolkit commit, manifest revision, selected row IDs or their hashes,
seeds, model and dependency versions, execution mode, and hardware. Publish
paired results and uncertainty per backend after the benchmark is implemented
and run.
