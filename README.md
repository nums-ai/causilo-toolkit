# TFM Toolkit

TFM Toolkit helps LLMs decide how to use tabular foundation models, execute
those decisions and explain what the results support. Its tools expose choices
such as which labeled rows a model should see for each prediction. See the
[tool design criteria](docs/tool-design.md) for what belongs in the toolkit.

## Architecture

```mermaid
flowchart TD
    Tool["Agent tool · choose full or nearest context"]
    Predictor["Predictor · run prediction and record the context used"]
    Backend["Backend · prepare labeled context and predict"]
    Causilo["Causilo"]
    Kumo["NVIDIA Kumo Tabular"]

    Tool --> Predictor --> Backend
    Backend -->|"choose one"| Causilo
    Backend -->|"choose one"| Kumo
```

Choose the model through `backend=` in Python or `--backend` in the example.
Both models use the same context policy and tool-call contract.

## Quickstart

Compare full context with the three nearest labeled rows for each query in the
[runnable example](src/tfm_toolkit/tools/context/per_query_context_selection/example.py).

```sh
python -m pip install -e .
python -m tfm_toolkit.tools.context.per_query_context_selection.example
```

The default example uses synthetic data and an offline mean predictor to show
how context selection changes the inputs.

### Tool calling

Run the offline walkthrough to inspect eligible history, choose a context
policy and see which rows were applied.

```sh
python -m tfm_toolkit.tools.context.per_query_context_selection.agent_example
```

### Local model backends

Choose the corresponding optional dependency and backend.

| Backend | Install | Example option |
| --- | --- | --- |
| Causilo | `python -m pip install -e '.[causilo]'` | `--backend causilo` |
| Kumo Tabular (Python 3.11+) | `python -m pip install -e '.[kumo]'` | `--backend kumo` |

Append the option to the quickstart example command. The first run downloads
the selected model's checkpoint. See the [code and checkpoint licenses](docs/licensing.md#shared-registry).

### Python API

To predict on your own CSV files, use the
[copyable Python example](src/tfm_toolkit/tools/context/per_query_context_selection/README.md#use-your-own-data).

Build a predictor with either installed backend. `X_context` and `X_query` are pandas DataFrames with the same feature
columns. `y_context` is a Series aligned to `X_context`.

```python
from tfm_toolkit import Predictor
from tfm_toolkit.backends import Causilo
from tfm_toolkit.tools.context.per_query_context_selection import NearestContext

predictor = Predictor(
    backend=Causilo("regression", device="cpu"),
    context_policy=NearestContext(n_neighbors=3),
)
predictor.fit(X_context, y_context)
predictions = predictor.predict(X_query)
```

`fit` prepares labeled inference context and any selection state. The TFM's
weights stay fixed. `predict` returns a Series in query order. Omit
`context_policy` to prepare and reuse one full-context predictor. Use
`Kumo("regression")` from `tfm_toolkit.backends` to switch the example to Kumo.

## Tools

[Per-Query Context Selection](src/tfm_toolkit/tools/context/per_query_context_selection/README.md)
is the reference tool. Its README ties together the modeling decision, public
Python API, tool-call contract, acceptance cases and offline benchmark.

## Contributing

To add or change a tool, start with [CONTRIBUTING.md](CONTRIBUTING.md).
