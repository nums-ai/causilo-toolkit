# Per-Prediction Feature Attribution

Status: Exact implementation; full benchmark acceptance pending

## User workflow

- **When to use** — You need to explain one existing regression prediction
  or class probability from a fitted TFM. The explainer needs access to the
  same predictor, labeled context, and a background table for masking.
- **Why use it** — Reusing context across masked queries could make repeated
  predictions cheaper than the usual SHAP or shapiq workflow.
- **What to expect** — The proposed output is one signed contribution per
  original input feature, plus a baseline value. The latency and fidelity
  targets are in [Evaluation](#evaluation). The exact implementation is callable; it has exponential cost and defaults
  to at most ten features. Full-width approximation and adoption measurements
  remain pending.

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
explainer = ExactShapley(predictor.predict, X_background, batch_size=1024)
explanation = explainer.explain(X_query.iloc[[0]])
print(explanation.values, explanation.baseline, explanation.residual)
```

Pass 32 fixed training donor rows as `X_background`. The query must have one
row and identical ordered columns. Columns are players before preprocessing;
categorical dtypes and donor-row dependence are preserved. The explainer owns
a background snapshot. Each request starts with fresh state and reports
endpoint requests and scored rows. The baseline is the mean background
prediction, and contributions sum to prediction minus baseline.

Regression works with the existing fitted `Predictor.predict`. Classification
requires a caller-bound probability callable for the class predicted on the
unmodified query, with that class fixed across every mask. The current shared
classification adapter returns labels and does not satisfy this contract.
Batching is valid only for a deterministic, row-independent scalar callable;
verify singleton/batch parity for each backend and execution mode.

```sh
python -m tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.example
python -m unittest discover -s tests -p test_prediction_attribution.py
python -m pip install shap==0.54.1 shapiq==1.9.0  # Python >=3.12
python -m tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.benchmark --output synthetic.json
```

The benchmark runs independent linear, interaction and near-zero fixtures with
correlated and categorical inputs. SHAP explains the Boolean coalition function
at all-present against a single all-absent row; this is exactly the same
original-column donor game as the candidate and shapiq. The predeclared
budget grid is 32, 128, 500 (SHAP default), 2048; shapiq has no default budget.
Normalized L1 uses a 1e-8 floor; near-zero vectors also retain absolute L1.
Top-3 nDCG uses absolute oracle contributions as linear relevance and stable
feature-order tie breaking. Direction agreement uses material values >1e-8.
Each timed call includes construction, masking, prediction and attribution,
following one untimed warmup. No per-query coalition cache survives a request.
The one-query development smoke is not a p95 or full-coverage acceptance result.

Model smoke (allocated CUDA Slurm job only):

```sh
python -m tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.model_smoke --output model-smoke.json
```

### Remaining acceptance work

Freeze and acquire the pinned 51-dataset manifest with dataset-specific terms;
record official split hashes and deterministic donor/query indices. Run all
18 exact datasets, all 51 finite/coverage checks, and a separately converged
full-width reference with independent seeds and a predeclared convergence rule.
Measure warm p95, setup and memory, report by dataset and backend, and compare
the fastest qualifying baseline against the candidate. Implement probability
capability and Kumo/TabPFN integration without breaking the shared API.
Synthetic results alone cannot establish the 30% latency improvement.

Research benchmark model terms: `causilo-code` 1.5.1 and Causilo 1.5 weights
permit noncommercial research benchmarking; Kumo weights use OpenMDW-1.1;
TabPFN 3.5 permits noncommercial research/internal evaluation. See the shared
registry. Do not redistribute checkpoints or raw benchmark datasets. Dataset
permissions and toolkit source distribution licensing remain pending, owned by
the implementation lead/project maintainer respectively.
