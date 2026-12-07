"""Optional local TabPFN 3.5 regression adapter; explicit licensed checkpoint."""
import pandas as pd


class TabPFN:
    """Bind an explicit checkpoint to a prepared regression estimator.

    Model acquisition and permission are caller responsibilities. Pin package and
    checkpoint versions in the experiment. This adapter does not accept terms or
    silently choose the latest checkpoint.
    """

    def __init__(self, *, model_path: str, device: str = "cuda", seed: int = 1,
                 n_estimators: int = 3, fit_mode: str = "fit_with_cache") -> None:
        self.options = dict(model_path=model_path, device=device, random_state=seed,
                            n_estimators=n_estimators, fit_mode=fit_mode)

    def prepare(self, X_context: pd.DataFrame, y_context: pd.Series):
        from tabpfn import TabPFNRegressor
        model = TabPFNRegressor(**self.options)
        model.fit(X_context, y_context)

        def predict(X_query):
            return pd.Series(model.predict(X_query), index=X_query.index)

        return predict
