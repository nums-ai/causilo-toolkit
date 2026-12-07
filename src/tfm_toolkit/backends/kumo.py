"""Optional local Kumo Tabular adapter (structured-data-models==0.3.0)."""
from numbers import Integral

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype


class KumoTabular:
    """Adapt cached Kumo probabilities / quantiles to shared point predictions.

    Regression uses the mean of q001..q999 (a declared approximate mean).
    Classification uses explicit synthetic label tokens and maps back to the
    original scalar labels, independent of provider probability column order.
    """
    def __init__(self, task, *, device='cuda', size='large', n_estimators=1, random_state=42):
        if task not in ('classification', 'regression'):
            raise ValueError('Kumo task must be classification or regression.')
        if isinstance(n_estimators, bool) or not isinstance(n_estimators, Integral) or n_estimators < 1:
            raise ValueError('n_estimators must be a positive integer.')
        self.task, self.device, self.size = task, device, size
        self.n_estimators, self.random_state = int(n_estimators), random_state

    def prepare(self, X_context: pd.DataFrame, y_context: pd.Series):
        try:
            import sdm
            import torch
        except ModuleNotFoundError as error:
            if error.name not in ('sdm', 'torch'):
                raise
            raise ImportError("Install the kumo extra explicitly: pip install 'tfm-toolkit[kumo]'.") from error
        names = [f'f{i}' for i in range(X_context.shape[1])]
        stypes = {name: ('numerical' if is_numeric_dtype(dtype) and not is_bool_dtype(dtype)
                         else 'categorical') for name, dtype in zip(names, X_context.dtypes)}
        def table(frame):
            features = frame.copy()
            features.columns = names
            return sdm.TableTensor.from_pandas(features, stypes=stypes, device=self.device)
        labels = y_context.to_frame(name='target').copy()
        mapping = {}
        if self.task == 'classification':
            codes, classes = pd.factorize(y_context, sort=False)
            mapping = {f'__tfm_class_{i}': value for i, value in enumerate(classes)}
            labels['target'] = [f'__tfm_class_{i}' for i in codes]
        targets = sdm.TableTensor.from_pandas(
            labels, stypes={'target': 'categorical' if mapping else 'numerical'}, device=self.device)
        model = sdm.models.KumoTabular(task=self.task, size=self.size, device=self.device)
        model.fit(x=table(X_context), y=targets, num_estimators=self.n_estimators,
                  generator=torch.Generator(device=self.device).manual_seed(self.random_state))

        def predict(X_query):
            output = model.predict(table(X_query))
            columns = tuple(output.numerical_columns)
            values = output.numerical.detach().cpu().numpy()
            if values.ndim != 2 or values.shape[0] != len(X_query) or not np.isfinite(values).all():
                raise ValueError('Unexpected Kumo prediction shape or nonfinite output.')
            if mapping:
                if set(columns) != set(mapping) or len(columns) != len(mapping):
                    raise ValueError('Kumo output classes differ from the training label map.')
                result = [mapping[columns[i]] for i in np.argmax(values, axis=1)]
            else:
                expected = tuple(f'q{i:03d}' for i in range(1, 1000))
                if columns != expected:
                    raise ValueError('Expected Kumo q001..q999 regression quantiles.')
                result = values.mean(axis=1)
            return pd.Series(result, index=X_query.index, name='prediction')
        return predict
