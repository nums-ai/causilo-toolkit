"""Local Causilo capture with explicit native quantiles from one fitted model."""

from importlib.metadata import version
import numpy as np
import pandas as pd


class CausiloCapture:
    def __init__(self, X_context, y_context, *, checkpoint, seed=42, device="cuda"):
        if version("causilo") != "1.5.1":
            raise ValueError("Capture requires causilo==1.5.1.")
        from causilo import CausiloRegressor
        self.config = dict(mode="light", model_version="1.5", random_state=seed,
                           device=device, checkpoint_path=str(checkpoint))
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
