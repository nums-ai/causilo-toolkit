# Contributing to TFM Toolkit

A feature starts with a decision a TFM user needs to make. For example, which
labeled rows to pass as context, how to reuse the context across queries, or how
to use a predictive distribution to make a decision. Write down the model
behavior that makes your approach possible and what would convince a user to
switch from their current workflow.

## Feature proposal template

Copy this into `docs/features/<feature>.md`. See the
[attribution proposal](docs/features/per_prediction_feature_attribution.md) for
a filled example.

```markdown
# <Feature name>

Status: Proposed

## User workflow

<Who needs this, what do they do today, and what would improve for them?>

## TFM mechanism

<Which TFM behavior makes the improvement possible? What does the feature take
in and return, and which backend capabilities or execution modes does it need?>

## Sources & license

<Which papers or implementations informed the design? What will be implemented
independently, imported, adapted, or run as a dependency? Link relevant
versions and terms for the code, models, services, data, and planned outputs.
Record any pending decision and its owner.>

## Evaluation

<What workload and practical baseline will you compare? What will you hold
fixed, what will you measure, and what numerical result or correctness
condition would justify adoption?>
```

Use the [licensing guide](docs/licensing.md) for shared terms and the
[evaluation guide](docs/benchmarking.md) for comparison design. Keep
provider-specific invocation in backend adapters. General helpers belong with
the first workflow that needs them.

## Group by user task

| Group | User task | Example |
| --- | --- | --- |
| `context` | Build the labeled context a TFM sees | Per-query context selection |
| `prediction` | Run inference or turn a new task into tabular predictions | Forecasting with lagged context |
| `diagnostics` | Explain or act on a TFM output | Attribution that reuses context |
| `evaluation` | Measure behavior under a controlled protocol | Rolling evaluation of context policies |
| `backends` | Connect the toolkit to a model or service | Translate labeled context and query rows |

Start with one file at `docs/features/<feature>.md` for the feature's
purpose, design, sources, and evaluation plan. Link its implementation in
`src/tfm_toolkit/` and runnable usage in `examples/` as they become
available. Create `benchmarks/` when the first runnable evaluation is added,
and link that code from its feature document. Use consistent feature names
across the repository. Put correctness and failure-case tests under `tests/`.
