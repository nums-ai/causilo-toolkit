"""Per-query selection from labeled context."""

from collections.abc import Iterator
from numbers import Integral

import numpy as np
import pandas as pd

from ....prediction import SelectContext

from .selectors import FixedContext, HybridContext, LeafContext, MixedFeatureContext, cover_classes
from .probability import ProbabilityPredictor
from .bank import ContextBank, BankPredictor, PreparedBackendCache

__all__ = ["NearestContext", "FixedContext", "MixedFeatureContext", "LeafContext", "HybridContext", "ContextBank", "BankPredictor", "PreparedBackendCache", "ProbabilityPredictor"]


class NearestContext:
    """Select nearby labeled rows using standardized numeric features.

    Distances use numeric features only. Each selected row keeps its full
    feature set and original ordering when passed to the backend.
    """

    def __init__(self, n_neighbors: int, *, classification: bool = False) -> None:
        if (
            isinstance(n_neighbors, bool)
            or not isinstance(n_neighbors, Integral)
            or n_neighbors < 1
        ):
            raise ValueError("n_neighbors must be a positive integer.")
        self.n_neighbors = int(n_neighbors)
        self.classification = classification

    def prepare(self, X_context: pd.DataFrame, y_context: pd.Series) -> SelectContext:
        """Prepare training-only distance scales and a per-query selector."""
        size = self.n_neighbors
        if size > len(X_context):
            raise ValueError("n_neighbors must not exceed the number of context rows.")
        if size == len(X_context):
            full_context = tuple(range(size))

            def select_all(queries: pd.DataFrame) -> Iterator[tuple[int, ...]]:
                for _ in range(len(queries)):
                    yield full_context

            return select_all

        numeric_columns = X_context.select_dtypes(include="number", exclude="complex").columns
        if numeric_columns.empty:
            raise ValueError("NearestContext requires at least one numeric feature.")

        context_values = X_context[numeric_columns].to_numpy(dtype=float, na_value=np.nan)
        if not np.isfinite(context_values).all():
            raise ValueError("NearestContext requires finite numeric context values.")
        scales = context_values.std(axis=0)
        scales[scales == 0] = 1

        def select(queries: pd.DataFrame) -> Iterator[tuple[int, ...]]:
            query_numeric_columns = queries.select_dtypes(
                include="number", exclude="complex"
            ).columns
            if not numeric_columns.isin(query_numeric_columns).all():
                raise ValueError("NearestContext requires numeric query values for its features.")
            query_values = queries[numeric_columns].to_numpy(dtype=float, na_value=np.nan)
            if not np.isfinite(query_values).all():
                raise ValueError("NearestContext requires finite numeric query values.")

            for query in query_values:
                distances = np.linalg.norm((context_values - query) / scales, axis=1)
                # Resolve ties by input order and preserve that order for inference.
                ranking = np.argsort(distances, kind="stable")
                yield cover_classes(ranking, y_context, size, self.classification)

        return select
