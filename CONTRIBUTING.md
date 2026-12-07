# Contributing to TFM Toolkit

This guide is for repository changes. For using an existing tool, start with
the [Tools list](README.md#tools) and its README.

A tool starts with a decision a TFM user needs to make. For example, which
labeled rows to pass as context, how to reuse the context across queries, or how
to use a predictive distribution to make a decision. Write down the model
behavior that makes your approach possible and what would convince a user to
switch from their current workflow.

Backends provide predictions through the shared prediction API. Define a tool
by the additional work it performs, such as structuring the context for a
new task, interpreting model outputs, or verifying results. Put ordinary
backend invocation and output adaptation in the shared API or backend adapter.

## Tool proposal template

Copy this into `src/tfm_toolkit/tools/<group>/<tool>/README.md`. Follow
[Per-Query Context Selection](src/tfm_toolkit/tools/context/per_query_context_selection/README.md)
for a tool with runnable usage and evaluation.

```markdown
# <Tool name>

Status: Proposed

## User workflow

- **When to use** — <User task, available inputs, conditions that make this
  tool a good fit, and a fallback when relevant.>
- **Why use it** — <What users do today and what this tool would improve.>
- **What to expect** — <Output, meaningful trade-offs, and the expected or
  verified improvement under stated conditions. Label proposed targets and
  measured results clearly.>

## TFM mechanism

<Which TFM behavior makes the improvement possible? What work does the
tool add to the shared prediction path? Specify inputs, outputs, and any
required backend capability.>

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

## Choose a tool group

Choose one primary group by the result the user gets from the tool.

| README group | Directory | What the tool returns or helps with |
| --- | --- | --- |
| Prepare context | `context/` | Labeled rows or input columns to give to a model |
| Understand predictions | `interpretation/` | Explanations or what-if comparisons for predictions |
| Make decisions | `decision/` | Calibrated confidence, uncertainty, or an accept-or-abstain decision |
| Evaluate and monitor | `evaluation/` | Evidence about performance, coverage, or drift |

List the tool once under that group in the [project README](README.md#tools).
Create the group directory and its README section when the first tool needs
them.

## Tool folder layout

Give each tool one folder under `src/tfm_toolkit/tools/<group>/`. Start with
`README.md` and add files as the tool actually needs them.

| File | Purpose |
| --- | --- |
| `README.md` | Status, public entry point, usage, sources, and evaluation |
| `__init__.py` | Package marker required to install the tool. Re-export its public callable here when the implementation lives in another module. |
| `example.py` | Minimal runnable usage |
| `benchmark.py` | Runnable evaluation and result output |

A proposal can start with its README. When implementing it, add
`__init__.py` in both the group and the tool directories so the wheel
includes the tool. Document the import users should call. Existing workflows
can use a shared entry point such as `tfm_toolkit.Predictor`. Link a small
example that exercises that same entry point and shows the expected output.
Keep its status current in the project README.

Shared prediction code and backend adapters live at the package level.
Put tests that exercise the public entry point in `tests/test_<tool>.py`
or extend its existing contract tests.

## Design the Python API

Choose the callable shape based on the tool's inputs and the state it needs.

| Tool role | Public API shape |
| --- | --- |
| Prepare context | Use a DataFrame-in function for a one-off transformation. Use `fit`/`transform` when training data determines reusable transformation state. |
| Select context at inference | Supply a context policy to `Predictor`, as shown by `NearestContext`. The policy prepares state from labeled context and selects rows for each query. |
| Explain predictions | Accept a prepared predictor and the rows to explain. Declare required outputs, such as class probabilities. |
| Calibrate decisions | Accept a prepared predictor and use held-out calibration data to prepare decision or uncertainty state. |
| Evaluate | Accept a way to create a fresh predictor for each split or window and return scores and coverage. |

Use `X_context`, `y_context`, and `X_query` for labeled context and query
inputs where applicable. Document the public import, input and output shapes,
and required backend capabilities in the tool README. Keep provider-specific
inference in the backend adapter. Expose capabilities as tools need them.

## Verify a change

Install from the repository root and run the offline contract tests.

```sh
python -m pip install -e .
python -m unittest discover -s tests
```

Run the affected tool's documented example when changing its public behavior.
From the repository root, use `python -m tfm_toolkit.tools.<group>.<tool>.example`
when the example is shipped as `example.py`. For a new callable, verify its
documented import from an installed wheel so the packaging path is covered.

Use the [Tool checklist](.github/pull_request_template.md#tool-checklist) to
link the results and any relevant benchmark or source updates in the PR.
