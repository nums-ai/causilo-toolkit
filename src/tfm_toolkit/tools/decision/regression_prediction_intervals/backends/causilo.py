"""Local Causilo capture with explicit native quantiles from one fitted model."""

from importlib.metadata import version
from numbers import Real
import numpy as np
import pandas as pd


def _quantile_levels(levels):
    try:
        levels = list(levels)
    except TypeError as error:
        raise ValueError("Quantile levels must be a sorted nonempty sequence.") from error
    if (not levels or any(isinstance(p, (bool, np.bool_)) or not isinstance(p, Real)
                          or not np.isfinite(p) or not .001 <= p <= .999 for p in levels)
            or any(a >= b for a, b in zip(levels, levels[1:]))):
        raise ValueError("Quantile levels must be sorted unique finite probabilities within .001.. .999.")
    return [float(p) for p in levels]


class CausiloCapture:
    def __init__(self, X_context, y_context, *, checkpoint, seed=42, device="cuda",max_context=200000):
        if version("causilo") != "1.5.1":
            raise ValueError("Capture requires causilo==1.5.1.")
        from causilo import CausiloRegressor
        self.config = dict(mode="light", model_version="1.5", random_state=seed,
                           device=device, checkpoint_path=str(checkpoint),max_context=max_context)
        self.model = CausiloRegressor(**self.config)
        self.model.fit(X_context,y_context)

    def predict(self, X_query):
        return pd.Series(self.model.predict(X_query),index=X_query.index)

    def native(self, X_query):
        values = np.asarray(self.model.predict(X_query,output_type="quantiles",quantiles=[.05,.5,.95]))
        if values.shape != (len(X_query),3) or not np.isfinite(values).all() or np.any(np.diff(values,axis=1) < 0):
            raise ValueError("Causilo returned invalid native P05/P50/P95 outputs.")
        return pd.DataFrame(values,columns=["lower","median","upper"],index=X_query.index)

    def quantiles(self, X_query):
        return self.native(X_query)[["lower","upper"]]

    def quantile_levels(self, X_query, levels):
        """Request native quantiles once; preserve probability columns and row order.

        Full-grid versus pair coherence must be verified on the real backend;
        validation here checks only the values requested in this call.
        """
        levels = _quantile_levels(levels)
        if not isinstance(X_query, pd.DataFrame):
            raise ValueError("Queries must be a DataFrame.")
        if X_query.empty:
            return pd.DataFrame(index=X_query.index, columns=levels, dtype=float)
        values = np.asarray(self.model.predict(X_query, output_type="quantiles", quantiles=levels))
        if (values.shape != (len(X_query), len(levels)) or not np.issubdtype(values.dtype, np.number)
                or not np.isrealobj(values) or not np.isfinite(values).all()
                or np.any(values[:, 1:] < values[:, :-1])):
            raise ValueError("Causilo returned invalid requested native quantiles.")
        return pd.DataFrame(values, columns=levels, index=X_query.index)
