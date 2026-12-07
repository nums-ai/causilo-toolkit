"""Offline sanity baseline with no optional model dependencies."""
import pandas as pd


class DemoBackend:
    """Median/mode sanity baseline; no model quality claim."""
    def __init__(self, task):
        self.task = task

    def prepare(self, X, y):
        value = y.median() if self.task == 'regression' else y.mode().iloc[0]
        return lambda query: pd.Series(value, index=query.index)

