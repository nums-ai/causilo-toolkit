"""Optional local Causilo adapter."""

from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import pandas as pd


class Causilo:
    """Prepare a local Causilo 1.5.1 estimator for a labeled context.

    Opt-in reuse_model retains weights across serial context refits. Preparing
    another context invalidates older prediction closures in that mode. Use a
    separate instance per concurrently resident context; instances are not
    thread-safe. The default preserves independently prepared contexts.
    """

    def __init__(
        self, task: Literal["classification", "regression"], *,
        reuse_model: bool = False, **model_options: Any
    ) -> None:
        if task not in ("classification", "regression"):
            raise ValueError("Causilo task must be 'classification' or 'regression'.")
        self.task = task
        self.model_options = model_options
        self.reuse_model = reuse_model
        self._estimator = None
        self._generation = 0

    def prepare(
        self, X_context: pd.DataFrame, y_context: pd.Series
    ) -> Callable[[pd.DataFrame], pd.Series]:
        estimator, generation = self._prepare_estimator(X_context, y_context)

        def predict(X_query: pd.DataFrame) -> pd.Series:
            self._check_generation(generation)
            return pd.Series(estimator.predict(X_query), index=X_query.index, name="prediction")

        return predict

    def prepare_proba(
        self, X_context: pd.DataFrame, y_context: pd.Series
    ) -> Callable[[pd.DataFrame], pd.DataFrame]:
        """Prepare classification probabilities with explicit model class order.

        This additive path is separate from the point-Series Backend contract.
        It shares the same context fitting and opt-in resident reuse behavior.
        """
        if self.task != "classification":
            raise ValueError("Probability output requires a classification backend.")
        estimator, generation = self._prepare_estimator(X_context, y_context)
        classes = pd.Index(estimator.classes_).copy()
        if not classes.is_unique or len(classes) < 2:
            raise ValueError("Causilo must expose at least two unique fitted classes.")

        def predict_proba(X_query: pd.DataFrame) -> pd.DataFrame:
            self._check_generation(generation)
            values = np.asarray(estimator.predict_proba(X_query), dtype=float)
            if (values.shape != (len(X_query), len(classes)) or not np.isfinite(values).all()
                    or (values < 0).any() or (values > 1).any()
                    or not np.allclose(values.sum(axis=1), 1, rtol=0, atol=1e-6)):
                raise ValueError("Causilo must return finite class probabilities summing to one.")
            return pd.DataFrame(values, index=X_query.index, columns=classes)

        return predict_proba

    def _check_generation(self, generation):
        if self.reuse_model and generation != self._generation:
            raise RuntimeError("This prepared context was replaced by a reused Causilo model. "
                               "Use separate backend instances for concurrent prepared contexts.")

    def _prepare_estimator(self, X_context, y_context):
        if self.task == "classification" and y_context.nunique() < 2:
            raise ValueError(
                "Causilo classification needs at least two classes in the selected "
                "context. Increase n_neighbors or use the full context."
            )

        try:
            from causilo import CausiloClassifier, CausiloRegressor
        except ModuleNotFoundError as error:
            if error.name != "causilo":
                raise
            raise ImportError(
                "Install the Causilo extra with python -m pip install -e '.[causilo]'."
            ) from error

        estimator_class = (
            CausiloClassifier if self.task == "classification" else CausiloRegressor
        )
        estimator = self._estimator if self.reuse_model else None
        if estimator is None:
            estimator = estimator_class(**self.model_options)
        if self.reuse_model:
            self._generation += 1
            self._estimator = estimator
        generation = self._generation
        estimator.fit(X_context, y_context)

        return estimator, generation
