"""Compare full and per-query context on built-in regression or classification data."""

import argparse

import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.backends import Causilo

from . import MixedFeatureContext, NearestContext, ProbabilityPredictor


class ContextMean:
    """Offline demo backend that returns the mean label of its context."""

    def prepare(self, X_context: pd.DataFrame, y_context: pd.Series):
        mean = y_context.mean()

        def predict(X_query: pd.DataFrame) -> pd.Series:
            return pd.Series(mean, index=X_query.index)

        return predict


class ContextFrequency:
    """Offline contract demo returning training class frequencies, not a TFM."""

    def prepare_proba(self, X_context, y_context):
        frequencies = y_context.value_counts(normalize=True).sort_index()

        def predict(queries):
            return pd.DataFrame({label: float(value) for label, value in frequencies.items()}, index=queries.index)

        return predict


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="For your own CSV files, see Use your own data in the tool README.",
    )
    parser.add_argument("--backend", choices=("demo", "causilo"), default="demo")
    parser.add_argument("--task", choices=("regression", "classification"), default="regression")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    X_context = pd.DataFrame({"x": [0, 1, 2, 10, 11, 12]})
    y_context = pd.Series([0, 1, 2, 100, 101, 102], name="y")
    X_query = pd.DataFrame({"x": [1, 11]})
    if args.task == "classification":
        y_context = pd.Series([0, 0, 0, 1, 1, 1])
        backend = ContextFrequency() if args.backend == "demo" else Causilo(
            "classification", device=args.device, model_version="1.5", mode="light", random_state=42)
        full = ProbabilityPredictor(backend=backend, classes=[0, 1]).fit(X_context, y_context)
        local = ProbabilityPredictor(backend=backend, classes=[0, 1],
            context_policy=MixedFeatureContext(3, classification=True)).fit(X_context, y_context)
        print(f"Backend — {args.backend} (built-in classification sample)")
        print(X_query.assign(full_p1=full.predict_proba(X_query)[1],
                             per_query_p1=local.predict_proba(X_query)[1]).to_string(index=False))
        return
    backend = ContextMean() if args.backend == "demo" else Causilo("regression", device=args.device)

    full_predictor = Predictor(backend=backend).fit(X_context, y_context)
    local_predictor = Predictor(backend=backend, context_policy=NearestContext(n_neighbors=3))
    local_predictor.fit(X_context, y_context)
    full = full_predictor.predict(X_query)
    local = local_predictor.predict(X_query)
    print(f"Backend — {args.backend} (built-in sample data)")
    print(X_query.assign(full_context=full, per_query_context=local).to_string(index=False))


if __name__ == "__main__":
    main()
