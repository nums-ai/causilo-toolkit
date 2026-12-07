# Contributing to TFM Toolkit

A feature starts with a decision a TFM user needs to make. For example, which
labeled rows to pass as context, how to reuse the context across queries, or how
to use a predictive distribution to make a decision. Write down the model
behavior that makes your approach possible and what would convince a user to
switch from their current workflow.

## Scope a feature

1. **Name the decision.** Identify the user, their inputs, and the outcome they
   need. State the workflow they use today.
2. **Identify the TFM mechanism.** Specify the behavior the implementation
   exploits or makes usable, such as selecting labeled rows at inference time,
   reusing a context representation, conditioning on a partial row, or using
   native uncertainty. A model-agnostic technique can fit when its integration
   solves a concrete TFM workflow problem. For example, batching attribution
   queries has a TFM-specific rationale when it reuses the same labeled context
   and reduces measured inference work.
3. **Define the interface and support.** List the required inputs, outputs, and
   model capabilities. Keep provider protocols and backend-specific behavior in
   adapters. Record supported backend, model version, and execution mode
   combinations. A capability-specific path can start with one backend and
   state the reason.
4. **Define the evidence.** Pick a practical baseline and a measurable success
   condition. Where possible, add a control that removes the TFM mechanism
   while holding the model and other inputs fixed. For an adapter or file
   format, use an output contract and fixture suite to demonstrate the
   integration benefit. For a quality or performance claim, include a
   reproducible comparison. See the [benchmark guide](benchmarks/README.md).
5. **Record sources and use.** Add one short record to the feature's benchmark
   README or runnable example. Cite the papers and implementations that informed
   the feature. Record terms for any material incorporated or used at runtime
   or in evaluation. See the [feature licensing guide](docs/licensing.md).

General helpers belong with the first workflow that uses them. Give a helper a
public API once multiple workflows need the same contract or users need to call
it directly.

## Group by user task

| Group | User task | Example |
| --- | --- | --- |
| `context` | Build the labeled context a TFM sees | Per-query context selection |
| `prediction` | Run inference or turn a new task into tabular predictions | Forecasting with lagged context |
| `diagnostics` | Explain or act on a TFM output | Attribution that reuses context |
| `evaluation` | Measure behavior under a controlled protocol | Rolling evaluation of context policies |
| `backends` | Connect the toolkit to a model or service | Translate labeled context and query rows |

Add a group when the first feature needs it. Use the same feature name under
`src/tfm_toolkit/`, `examples/`, and `benchmarks/` so contributors can find
the implementation, runnable example, and evidence. Put correctness and
failure-case tests under `tests/`. Link released workflows from the README
once there is a runnable example.
