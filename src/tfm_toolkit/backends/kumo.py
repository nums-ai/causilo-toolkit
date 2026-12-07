"""Optional local Kumo Tabular numeric regression adapter."""
import pandas as pd


class KumoTabular:
    """Use structured-data-models 0.3.0 and its v1.0.1 checkpoint.

    Each prepared target owns its model and KV cache. This direct numeric route
    returns q500 (the conditional median), without the optional ensemble recipe.
    """

    def __init__(self, *, device: str = "cuda", size: str = "large") -> None:
        self.device, self.size = device, size

    def prepare(self, X_context: pd.DataFrame, y_context: pd.Series):
        import torch
        from sdm import TableTensor
        from sdm.models import KumoTabular as Model

        def table(frame):
            frame = frame.copy()
            frame.columns = [str(i) for i in range(frame.shape[1])]
            return TableTensor.from_pandas(frame, stypes={c: "numerical" for c in frame},
                                           device=self.device)

        model = Model(task="regression", size=self.size, device=self.device).eval()
        with torch.inference_mode():
            model.fit(x=table(X_context), y=table(y_context.to_frame()))

        def predict(X_query):
            with torch.inference_mode():
                result = model.predict(table(X_query))["q500"].numerical
            return pd.Series(result.detach().cpu().numpy().reshape(-1), index=X_query.index)

        return predict
