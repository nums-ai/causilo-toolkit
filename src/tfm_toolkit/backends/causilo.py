"""Optional local Causilo adapter."""

from collections.abc import Callable
from copy import deepcopy
from numbers import Integral
from typing import Any, Literal

import pandas as pd
from .prepared import PreparedPrediction
from .provenance import capture
from .class_labels import encode_class_labels, decode_classes


class Causilo:
    """Prepare a local Causilo 1.5.1 estimator for a labeled context."""

    def __init__(
        self, task: Literal["classification", "regression"], *,
        capture_provenance: bool = False, session=None, **model_options: Any
    ) -> None:
        if task not in ("classification", "regression"):
            raise ValueError("Causilo task must be 'classification' or 'regression'.")
        self.session = session
        self.capture_provenance = capture_provenance
        self.task = task
        self.model_options = model_options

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
        fit_labels, class_map = (encode_class_labels(y_context) if self.task == 'classification'
                                 else (y_context, None))
        if self.session is None:
            estimator = estimator_class(**self.model_options)
            estimator.fit(X_context, fit_labels)
            invoke = lambda operation: operation(estimator)
        else:
            options = deepcopy(self.model_options)
            seed = options.setdefault('random_state', 42)
            if isinstance(seed, bool) or not isinstance(seed, Integral):
                raise ValueError('Backend sessions require an integer random_state.')
            options['random_state'] = int(seed)
            features, labels = X_context.copy(deep=True), fit_labels.copy(deep=True)
            estimator, invoke = self.session.prepare(
                ('causilo', self.task), options,
                lambda: estimator_class(**options), lambda model: model.fit(features, labels))
        if self.capture_provenance:
            from causilo.model_selection import checkpoint_files
            def resolve():
                source = estimator._engine.source
                return capture('causilo', 'causilo', '1.5.1', checkpoint_files(source),
                dict(task=self.task, options=self.model_options,
                     model_configuration=getattr(source, 'config', None),
                     source_revision=getattr(source, 'revision', None)))
            self.provenance_ = (resolve() if self.session is None or not self.session.cache_provenance else
                self.session.record_provenance(('causilo', self.task), resolve))

        def predict(X_query: pd.DataFrame) -> pd.Series:
            return pd.Series(decode_classes(invoke(lambda model: model.predict(X_query)), class_map), index=X_query.index, name="prediction")

        def probabilities(X_query):
            return invoke(lambda model: pd.DataFrame(model.predict_proba(X_query), index=X_query.index,
                                columns=decode_classes(model.classes_, class_map)))

        return PreparedPrediction(predict, probabilities=probabilities if self.task == 'classification' else None)
