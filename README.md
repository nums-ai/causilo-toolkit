# TFM Toolkit

TFM Toolkit helps LLMs decide how to use tabular foundation models, execute
those decisions and explain what the results support. Its tools expose choices
such as which labeled rows a model should see for each prediction. See the
[tool design criteria](docs/tool-design.md) for what belongs in the toolkit.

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

### Local Causilo inference

Install the optional extra and choose Causilo explicitly:

```sh
python -m pip install -e '.[causilo]'
python -m tfm_toolkit.tools.context.per_query_context_selection.example --backend causilo
```

Causilo downloads its checkpoint on first use. See the
[shared registry](docs/licensing.md#shared-registry) for checkpoint terms.
Kumo Tabular and TabPFN integrations are planned.

### Python API

To predict on your own CSV files, use the
[copyable Python example](src/tfm_toolkit/tools/context/per_query_context_selection/README.md#use-your-own-data).

With the optional Causilo extra installed, build a predictor for your labeled
context. `X_context` and `X_query` are pandas DataFrames with the same feature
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
`context_policy` to prepare and reuse one full-context predictor.

## Tools

Browse by the task you want to complete. Each tool README describes inputs,
expected outputs, and verified results.

### Prepare context

| Tool | Use it when | Status |
| --- | --- | --- |
| [Per-Query Context Selection](src/tfm_toolkit/tools/context/per_query_context_selection/README.md) | You want each query to use a fixed budget of nearby labeled rows. | Implemented. Python and tool-call paths verified offline. |
| [Time-Series Forecasting Context](src/tfm_toolkit/tools/context/time_series_forecasting_context/README.md) | You want to turn timestamped history into TFM context and query rows for a forecast horizon. | Proposal. |

### Understand predictions

| Tool | Use it when | Status |
| --- | --- | --- |
| [Per-Prediction Feature Attribution](src/tfm_toolkit/tools/interpretation/per_prediction_feature_attribution/README.md) | You want signed feature contributions for one existing prediction. | Proposal. |

### Make decisions

| Tool | Use it when | Status |
| --- | --- | --- |
| [Regression Prediction Intervals](src/tfm_toolkit/tools/decision/regression_prediction_intervals/README.md) | You need calibrated bounds around regression predictions. | Proposal. |

### Evaluate and monitor

| Tool | Use it when | Status |
| --- | --- | --- |
| [Rolling Forecast Backtests](src/tfm_toolkit/tools/evaluation/rolling_forecast_backtests/README.md) | You want to compare forecasts across cutoffs and reuse completed windows. | Proposal. |

## Contributing

To add or change a tool, start with [CONTRIBUTING.md](CONTRIBUTING.md).
