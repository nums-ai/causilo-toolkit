"""Compare full and per-query context on a built-in regression table."""

import argparse

import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.backends import Causilo, Kumo

from . import NearestContext


class ContextMean:
    """Offline demo backend that returns the mean label of its context."""

    def prepare(self, X_context: pd.DataFrame, y_context: pd.Series):
        mean = y_context.mean()

        def predict(X_query: pd.DataFrame) -> pd.Series:
            return pd.Series(mean, index=X_query.index)

        return predict


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="For your own CSV files, see Use your own data in the tool README.",
    )
    parser.add_argument("--backend", choices=("demo", "causilo", "kumo"), default="demo")
    args = parser.parse_args()
    X_context = pd.DataFrame({"x": [0, 1, 2, 10, 11, 12]})
    y_context = pd.Series([0, 1, 2, 100, 101, 102], name="y")
    X_query = pd.DataFrame({"x": [1, 11]})
    if args.backend == "kumo":
        backend = Kumo("regression", num_estimators=1)
    elif args.backend == "causilo":
        backend = Causilo("regression", device="cpu")
    else:
        backend = ContextMean()

    full_predictor = Predictor(backend=backend).fit(X_context, y_context)
    local_predictor = Predictor(backend=backend, context_policy=NearestContext(n_neighbors=3))
    local_predictor.fit(X_context, y_context)
    full = full_predictor.predict(X_query)
    local = local_predictor.predict(X_query)
    print(f"Backend — {args.backend} (built-in sample data)")
    print(X_query.assign(full_context=full, per_query_context=local).to_string(index=False))


if __name__ == "__main__":
    main()
