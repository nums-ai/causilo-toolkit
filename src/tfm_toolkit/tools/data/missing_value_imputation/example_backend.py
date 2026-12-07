"""Offline sanity baseline with no optional model dependencies."""
import pandas as pd
from tfm_toolkit.backends.prepared import PreparedPrediction


class DemoBackend:
    """Median/mode sanity baseline; no model quality claim."""
    def __init__(self, task):
        self.task = task

    def prepare(self, X, y):
        value = y.median() if self.task == 'regression' else y.mode().iloc[0]
        def predict(query):
            return pd.Series(value, index=query.index)
        counts = y.value_counts(sort=False, normalize=True)
        def probabilities(query):
            return pd.DataFrame([counts.to_numpy()] * len(query), index=query.index, columns=counts.index)
        return PreparedPrediction(predict, probabilities=probabilities if self.task == 'classification' else None)

