"""Optional local NVIDIA Kumo Tabular adapter."""

from collections.abc import Callable
from typing import Literal

import pandas as pd


class Kumo:
    """Predict class labels or regression medians with a local Kumo checkpoint."""

    def __init__(
        self,
        task: Literal["classification", "regression"],
        *,
        size: Literal["small", "medium", "large"] = "small",
        device: str = "cpu",
        num_estimators: int | None = None,
    ) -> None:
        if task not in ("classification", "regression"):
            raise ValueError("Kumo task must be 'classification' or 'regression'.")
        self.task = task
        self.size = size
        self.device = device
        self.num_estimators = num_estimators

    def prepare(
        self, X_context: pd.DataFrame, y_context: pd.Series
    ) -> Callable[[pd.DataFrame], pd.Series]:
        """Prepare an independent context cache for this batch predictor."""
        try:
            import sdm
        except ModuleNotFoundError as error:
            if error.name != "sdm":
                raise
            raise ImportError(
                "Kumo requires Python 3.11+ and the '.[kumo]' extra."
            ) from error

        target = y_context
        labels = None
        if self.task == "classification":
            codes, labels = pd.factorize(y_context)
            if len(labels) < 2:
                raise ValueError(
                    "Kumo classification needs at least two classes in the selected "
                    "context. Increase the row budget or use the full context."
                )
            target = pd.Series(codes)
        target_type = "categorical" if labels is not None else "numerical"

        # The SDK uses string feature names. Positional names avoid collisions
        # when the original dataframe mixes integer and string labels.
        columns = [str(position) for position in range(X_context.shape[1])]
        features = X_context.set_axis(columns, axis=1)
        stypes = sdm.infer_stypes(features)

        def feature_table(frame: pd.DataFrame):
            return sdm.TableTensor.from_pandas(
                frame.set_axis(columns, axis=1), stypes=stypes, device=self.device
            )

        model = sdm.models.KumoTabular(task=self.task, size=self.size, device=self.device)
        model.eval()
        model.fit(
            x=feature_table(features),
            y=sdm.TableTensor.from_pandas(
                target.to_frame("target"), stypes={"target": target_type}, device=self.device
            ),
            num_estimators=self.num_estimators,
        )

        def predict(X_query: pd.DataFrame) -> pd.Series:
            output = model.predict(feature_table(X_query)).to_pandas()
            if labels is None:
                values = output["q500"].array
            else:
                winners = output.idxmax(axis=1).astype(int)
                values = labels.take(winners.to_numpy())
            return pd.Series(values, index=X_query.index, name="prediction")

        return predict
