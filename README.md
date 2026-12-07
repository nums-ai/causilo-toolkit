# Causilo Toolkit

Causilo Toolkit is an open-source collection of tools built on Causilo for
time-series forecasting, anomaly detection, and model interpretability. Its
Python and command-line interfaces are designed for both direct use and agent workflows.

The first available tool is forecasting for a single regularly spaced numeric
series. Anomaly detection and interpretability are planned.

## Installation

Clone the repository and install it into your Python environment:

```sh
git clone https://github.com/nums-ai/causilo-toolkit.git
cd causilo-toolkit
python -m pip install -e .
```

## Forecasting

```sh
causilo-toolkit forecast --help
causilo-toolkit forecast examples/sales.csv --time-col date --value-col revenue --horizon 7 --json
```

Use a CSV with at least eight observations, unique evenly spaced ISO timestamps,
and finite numeric values. Rows are sorted by time, and timestamps are interpreted
in UTC. The horizon counts steps at the input interval.

With `--json`, stdout is an array of records with `timestamp` and `prediction`
fields, ordered from earliest to latest. CSV and data validation errors return a nonzero status
and a JSON object with an `error` field on stderr. Without `--json`, forecasts
are written as CSV.

The Python entry point is
`causilo_toolkit.forecast(history, time_col="date", value_col="revenue", horizon=7)`,
where `history` is a pandas DataFrame. The initial recipe uses lags 1, 2, 3, and 7
and feeds each prediction into the next step. It runs on CPU and may download
the Causilo regression checkpoint on the first run.

On a shared CPU host, you can cap the inference thread count by prefixing the
forecast command with `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`.

To run the CLI checks, install pytest and run `python -m pytest tests`
from the checkout. The forecast check uses the Causilo regression checkpoint.
