"""Optional local Causilo adapter."""

from collections.abc import Callable
from typing import Any, Literal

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

        def predict(X_query: pd.DataFrame) -> pd.Series:
            if self.reuse_model and generation != self._generation:
                raise RuntimeError("This prepared context was replaced by a reused Causilo model. "
                                   "Use separate backend instances for concurrent prepared contexts.")
            return pd.Series(estimator.predict(X_query), index=X_query.index, name="prediction")

        return predict
