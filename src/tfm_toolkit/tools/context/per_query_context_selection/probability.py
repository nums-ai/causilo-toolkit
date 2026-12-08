"""Explicit-class probabilities through the existing Predictor grouping path."""

import numpy as np
import pandas as pd

from ....prediction import Predictor


class _ProbabilityRows:
    def __init__(self, backend, classes):
        self.backend = backend
        self.classes = classes

    def prepare(self, features, labels):
        prepared = self.backend.prepare_proba(features, labels)

        def predict(queries):
            frame = prepared(queries)
            if not isinstance(frame, pd.DataFrame) or not frame.index.equals(queries.index):
                raise ValueError("Probability provider must preserve query index and order.")
            if not frame.columns.is_unique or not frame.columns.isin(self.classes).all():
                raise ValueError("Probability provider returned duplicate or undeclared classes.")
            # Explicit zero mass for declared classes absent from eligible
            # training context; no label or probability is inferred from tests.
            frame = frame.reindex(columns=self.classes, fill_value=0.)
            values = frame.to_numpy(float)
            if (not np.isfinite(values).all() or (values < 0).any() or (values > 1).any()
                    or not np.allclose(values.sum(axis=1), 1, rtol=0, atol=1e-6)):
                raise ValueError("Probability provider returned invalid probability rows.")
            return pd.Series(list(values), index=queries.index)

        return predict


class ProbabilityPredictor:
    """Select context with Predictor and return an explicit-class DataFrame.

    Supply a backend with prepare_proba and task-declared classes, independent
    of held-out labels. Missing eligible classes receive explicit zero mass.
    The ordinary shared Predictor point-output contract is unchanged.
    """

    def __init__(self, *, backend, classes, context_policy=None):
        self.classes = pd.Index(classes).copy()
        if not self.classes.is_unique or self.classes.hasnans or len(self.classes) < 2:
            raise ValueError("Declare at least two unique task classes.")
        self.predictor = Predictor(backend=_ProbabilityRows(backend, self.classes),
                                   context_policy=context_policy)

    def fit(self, X_context, y_context):
        if not isinstance(y_context, pd.Series) or not y_context.isin(self.classes).all():
            raise ValueError("Training labels contain an undeclared class.")
        self.predictor.fit(X_context, y_context)
        return self

    def predict_proba(self, X_query):
        rows = self.predictor.predict(X_query)
        return pd.DataFrame(rows.tolist(), index=rows.index, columns=self.classes, dtype=float)

    def predict(self, X_query):
        """Return class labels; use predict_proba for official error scoring."""
        frame = self.predict_proba(X_query)
        return pd.Series(self.classes.to_numpy()[frame.to_numpy().argmax(axis=1)],
                         index=frame.index, name="prediction")
