"""Backend contract and built-in adapters."""

from collections.abc import Callable
from typing import Protocol

import pandas as pd

from .causilo import Causilo
from .session import BackendSession
from .kumo import KumoTabular
from .tabpfn import TabPFN

PredictBatch = Callable[[pd.DataFrame], pd.Series]


class Backend(Protocol):
    """Prepare a predictor for a table of labeled context rows."""

    def prepare(self, X_context: pd.DataFrame, y_context: pd.Series) -> PredictBatch:
        """Return a callable that predicts one value per query in query order."""
        ...


__all__ = ["Backend", "BackendSession", "Causilo", "KumoTabular", "TabPFN"]
