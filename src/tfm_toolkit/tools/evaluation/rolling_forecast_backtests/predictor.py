"""Bridge a cutoff-safe context builder to the shared point prediction API."""

from . import Forecast


class PredictorForecast:
    """Create a fresh toolkit Predictor and context tables per uncached window.

    ``build_context(inputs)`` returns ``(X_context, y_context, X_query)``;
    query rows must follow ``inputs.timestamps``. The builder receives the
    same filtered input as any other forecasting callable. This bridge can
    consume the forecasting-context tool when its public API is available.
    The current shared API provides point predictions only; this bridge makes
    no distribution or quantile capability claim.
    """

    def __init__(self, predictor_factory, build_context):
        self.predictor_factory = predictor_factory
        self.build_context = build_context

    def __call__(self, inputs):
        X_context, y_context, X_query = self.build_context(inputs)
        if len(X_query) != len(inputs.timestamps):
            raise ValueError("Context builder must return one query per forecast timestamp.")
        predictor = self.predictor_factory()
        result = predictor.fit(X_context, y_context).predict(X_query)
        return Forecast(tuple(float(v) for v in result))
