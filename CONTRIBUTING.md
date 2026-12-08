# Contributing to TFM Toolkit

This guide is for repository changes. For using an existing tool, start with
the [Tools list](README.md#tools) and its README.

Start with the four mandatory checks in [Designing tools for LLMs](docs/tool-design.md).
Review the decision and its acceptance cases before choosing the callable
shape. Mark proposals in the index and expose callable definitions after their contract works.

## Tool proposal template

Use this outline in the tool README.

1. **Decision and existing path.** Name the user task, the closest existing
   workflow, and the TFM decision that needs a new interface.
2. **Call judgment.** Draft the description the LLM will actually see. List the
   facts it gets at runtime, where it gets them, and when to use the default or
   ask for missing information.
3. **Execution and meaning.** Sketch the arguments and one successful and
   recoverable result. State what claim the result supports and what a later
   tool needs to reproduce or explain it.
4. **Acceptance cases.** Record input information, expected next action and
   expected interpretation for each case. Add the observed results at
   implementation and identify the existing-interface baseline for LLM claims.
5. **Sources & license.** Record implementation references and relevant terms,
   using the [licensing guide](docs/licensing.md).

Use [Tool evaluation](docs/benchmarking.md) for model benchmarks. Keep
provider-specific invocation in backend adapters.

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
| `example.py` | Minimal runnable Python usage |
| `agent.py` | Callable descriptions and agent entry point when exposed |
| `agent_example.py` | Runnable tool-call walkthrough when exposed |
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
