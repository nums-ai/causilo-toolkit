# Per-Prediction Feature Attribution

Status: Proposed

## User workflow

- **When to use** — You need to explain one existing regression prediction
  or class probability from a fitted TFM. The explainer needs access to the
  same predictor, labeled context, and a background table for masking.
- **Why use it** — Reusing context across masked queries could make repeated
  predictions cheaper than the usual SHAP or shapiq workflow.
- **What to expect** — The proposed output is one signed contribution per
  original input feature, plus a baseline value. The latency and fidelity
  targets are in [Evaluation](#evaluation). This proposal has no callable
  toolkit entry point yet. For an explanation today, use SHAP or shapiq.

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
  The toolkit implementation is planned as an independent implementation.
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
