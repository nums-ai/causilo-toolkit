# Per-Query Context Selection

Status: Implemented. Model-level evaluation pending.

## User workflow

- **When to use** — You have a labeled context table and unlabeled query rows,
  want a fixed row budget per query, and have finite numeric features where
  nearby rows are meaningful. Use full context when those distances are a
  poor guide or numeric values are missing.
- **Why use it** — Each query can draw different labeled examples from the
  same pool. A shared static sample can miss examples relevant to a query.
- **What to expect** — `Predictor(context_policy=NearestContext(n_neighbors=k), ...)`
  passes `k` labeled rows to the backend for each query and returns one
  prediction per query in input order. The offline evaluation shows lower
  error on a synthetic local signal and higher runtime. Quality and latency
  on a real TFM are pending.

The [example](example.py) compares full context with per-query selection.
Run it after installing the toolkit.

```sh
python -m tfm_toolkit.tools.context.per_query_context_selection.example
```

### Use your own data

Install the local Causilo backend with `python -m pip install -e '.[causilo]'`
from the repository root. Causilo downloads its checkpoint on first use.
See the [checkpoint terms](../../../../../docs/licensing.md#shared-registry).

Save labeled rows in `context.csv` and rows to predict in `queries.csv`.
Both files need the same feature columns. Include the target column, here
`outcome`, in the context file only. The output contains one prediction per
query, in the input order.

```python
import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.backends import Causilo
from tfm_toolkit.tools.context.per_query_context_selection import NearestContext

X_context = pd.read_csv("context.csv")
y_context = X_context.pop("outcome")
X_query = pd.read_csv("queries.csv")
predictor = Predictor(
    backend=Causilo("regression", device="cpu"),
    context_policy=NearestContext(n_neighbors=3),
)
predictor.fit(X_context, y_context)
predictions = predictor.predict(X_query)
print(X_query.assign(prediction=predictions).to_string(index=False))
```

Set the task to `"classification"` to return class labels. Set `n_neighbors`
between 1 and the number of labeled rows. For Causilo classification, the
selected rows must contain at least two classes. Use a larger budget or omit
the context policy for full-context prediction when needed.

## TFM mechanism

A TFM conditions predictions on labeled rows supplied at inference time.
`fit` stores the labeled context and prepares
[training-standardized numeric distance scales](__init__.py). Each
`predict` call chooses nearby rows separately for each query, keeps all
original feature columns, and batches queries with the same selected
context. The backend prepares one predictor per distinct context in that
call.

## Sources & license

The selector, synthetic tables, and offline label-mean backend are
implemented in this repository. The optional local adapter calls the installed
Causilo package. See `causilo-code` and `causilo-1.5-weights` in the
[shared registry](../../../../../docs/licensing.md#shared-registry). The recorded results use
generated data and the offline backend. Checkpoint-backed publication is
pending review of the intended use by the tool maintainer.

## Evaluation

Run the [reference benchmark](benchmark.py) after installation.

```sh
python -m tfm_toolkit.tools.context.per_query_context_selection.benchmark
```

The benchmark compares three policies on the same 32 held-out queries with
seed 42. It reports mean absolute error (MAE), rows per context, and median
batch runtime including fit, selection, and prediction. The offline gate requires at least 50%
lower MAE than the stronger full or static baseline on a synthetic local
signal and zero error within numerical tolerance on a constant-target control.

| Policy | Context rows per query | Local signal MAE | Constant target MAE |
| --- | ---: | ---: | ---: |
| Full context | 128 | 1.0907 | 0 |
| Static sample | 8 | 1.0721 | 0 |
| Per-query selection | 8 | 0.0665 | 0 |

The offline run passed with Python 3.12, NumPy 2.5.5, pandas 3.1.2, and five
repeats per policy. The test verifies that selection can exploit locality on a
task designed to have it. The per-query route took longer on this workload.

With the optional Causilo extra, append `--backend causilo --repeats 1` to run
the same synthetic cases on CPU. A model adoption benchmark still needs
representative held-out datasets, a strong matched-size retrieval baseline,
and a predeclared quality and latency target. Model-backed results are pending.
