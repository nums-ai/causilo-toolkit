"""Optional local TabPFN 3.5 adapter (tabpfn==10.3.0)."""
from typing import Any, Literal

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype


class TabPFN:
    """Use the explicit V3_5 checkpoint; provider authentication may be required."""
    def __init__(self, task: Literal['classification', 'regression'], **model_options: Any):
        if task not in ('classification', 'regression'):
            raise ValueError('TabPFN task must be classification or regression.')
        self.task = task
        self.model_options = model_options

    def prepare(self, X_context: pd.DataFrame, y_context: pd.Series):
        try:
            from tabpfn import TabPFNClassifier, TabPFNRegressor
            from tabpfn.constants import ModelVersion
        except ModuleNotFoundError as error:
            if error.name not in ('tabpfn', 'tabpfn.constants'):
                raise
            raise ImportError("Install the tabpfn extra explicitly: pip install 'tfm-toolkit[tabpfn]'.") from error
        categorical = [i for i, dtype in enumerate(X_context.dtypes)
                       if not is_numeric_dtype(dtype) or is_bool_dtype(dtype)]
        options = dict(self.model_options)
        options.setdefault('categorical_features_indices', categorical)
        options.setdefault('n_estimators', 1)
        options.setdefault('random_state', 42)
        cls = TabPFNClassifier if self.task == 'classification' else TabPFNRegressor
        estimator = cls.create_default_for_version(ModelVersion.V3_5, **options)
        estimator.fit(X_context, y_context)
        # Retain the actual checkpoint guard configuration for benchmark reporting.
        self.inference_config_ = getattr(estimator, 'inference_config_', None)

        def predict(X_query):
            options = {'output_type': 'mean'} if self.task == 'regression' else {}
            return pd.Series(estimator.predict(X_query, **options), index=X_query.index,
                             name='prediction')
        return predict
