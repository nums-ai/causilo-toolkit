"""Optional local Kumo Tabular adapter (structured-data-models==0.3.0)."""
from numbers import Integral
from contextlib import nullcontext

import numpy as np
import pandas as pd
from .prepared import PreparedPrediction
from .provenance import capture
from pandas.api.types import is_bool_dtype, is_numeric_dtype


class KumoTabular:
    """Adapt cached Kumo probabilities / quantiles to shared point predictions.

    Regression uses the mean of q001..q999 (a declared approximate mean).
    Classification uses explicit synthetic label tokens and maps back to the
    original scalar labels, independent of provider probability column order.
    """
    def __init__(self, task, *, device='cuda', size='large', n_estimators=1, random_state=42,
                 capture_provenance=False, session=None, precision='fp32', compile_predict=False):
        if task not in ('classification', 'regression'):
            raise ValueError('Kumo task must be classification or regression.')
        if isinstance(n_estimators, bool) or not isinstance(n_estimators, Integral) or n_estimators < 1:
            raise ValueError('n_estimators must be a positive integer.')
        if isinstance(random_state, bool) or not isinstance(random_state, Integral):
            raise ValueError('Kumo random_state must be an integer.')
        random_state = int(random_state)
        if precision not in ('fp32','amp_fp16') or (precision=='amp_fp16' and not str(device).startswith('cuda')):
            raise ValueError('Kumo precision must be fp32, or amp_fp16 on CUDA.')
        self.precision = precision
        if not isinstance(compile_predict, bool) or (compile_predict and not str(device).startswith('cuda')):
            raise ValueError('compile_predict must be a boolean and requires CUDA when enabled.')
        self.compile_predict = compile_predict
        self.session = session
        self.capture_provenance = capture_provenance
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
        if self.session is not None:
            X_context, y_context = X_context.copy(deep=True), y_context.copy(deep=True)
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
        def create_model():
            model = sdm.models.KumoTabular(task=self.task, size=self.size, device=self.device)
            if self.compile_predict:
                from importlib.metadata import version
                if version('structured-data-models') != '0.3.0' or torch.__version__.split('+')[0] != '2.15.0':
                    raise ValueError('Experimental Kumo compilation requires structured-data-models 0.3.0 and torch 2.15.0.')
                # Keep the compiled bound callable on the resident model. Context
                # restoration still runs through the session lock before calling it.
                # fullgraph rejects graph breaks rather than silently timing eager code.
                model._tfm_compiled_predict = model._compile_predict(fullgraph=True, dynamic=False)
            return model
        def autocast():
            return torch.amp.autocast('cuda',dtype=torch.float16) if self.precision=='amp_fp16' else nullcontext()
        def fit_model(model):
            targets = sdm.TableTensor.from_pandas(
                labels, stypes={'target': 'categorical' if mapping else 'numerical'}, device=self.device)
            with autocast():
                model.fit(x=table(X_context), y=targets, num_estimators=self.n_estimators,
                          generator=torch.Generator(device=self.device).manual_seed(self.random_state))
        if self.session is None:
            model = create_model()
            fit_model(model)
            invoke = lambda operation: operation(model)
        else:
            model, invoke = self.session.prepare(('kumo', self.task),
                dict(device=self.device, size=self.size, n_estimators=self.n_estimators,
                     random_state=self.random_state, precision=self.precision, compile_predict=self.compile_predict),
                create_model, fit_model)

        if self.capture_provenance:
            def resolve():
                from huggingface_hub import try_to_load_from_cache
                file = 'classifier.pt' if self.task == 'classification' else 'regressor.pt'
                weight = try_to_load_from_cache('nvidia/Kumo-Tabular', f'{self.size}/{file}', revision='v1.0.1')
                config = try_to_load_from_cache('nvidia/Kumo-Tabular', 'config.json', revision='v1.0.1')
                if not isinstance(weight, str):
                    raise ValueError('Cannot resolve the Kumo checkpoint actually used from its pinned cache')
                return capture('structured-data-models', 'sdm', '0.3.0',
                    [weight] + ([config] if isinstance(config, str) else []),
                    dict(task=self.task, device=self.device, size=self.size, n_estimators=self.n_estimators,
                         precision=self.precision, compile_predict=self.compile_predict,
                         random_state=self.random_state, point_estimate='mean_q001_to_q999' if self.task == 'regression' else 'argmax',
                         checkpoint_revision='v1.0.1', recipe='default_v0.3.0_max500_columns_per_estimator'))
            self.provenance_ = (resolve() if self.session is None or not self.session.cache_provenance else
                self.session.record_provenance(('kumo', self.task), resolve))

        def read_output(model, X_query):
            with autocast():
                operation = model._tfm_compiled_predict if self.compile_predict else model.predict
                output = operation(table(X_query))
            columns = tuple(output.numerical_columns)
            values = output.numerical.detach().cpu().numpy()
            if values.ndim != 2 or values.shape[0] != len(X_query) or not np.isfinite(values).all():
                raise ValueError('Unexpected Kumo prediction shape or nonfinite output.')
            if mapping:
                if set(columns) != set(mapping) or len(columns) != len(mapping):
                    raise ValueError('Kumo output classes differ from the training label map.')
            return columns, values

        def raw_output(X_query):
            return invoke(lambda active: read_output(active, X_query))

        def predict(X_query):
            columns, values = raw_output(X_query)
            if mapping:
                result = [mapping[columns[i]] for i in np.argmax(values, axis=1)]
            else:
                expected = tuple(f'q{i:03d}' for i in range(1, 1000))
                if columns != expected:
                    raise ValueError('Expected Kumo q001..q999 regression quantiles.')
                result = values.mean(axis=1)
            return pd.Series(result, index=X_query.index, name='prediction')

        def probabilities(X_query):
            columns, values = raw_output(X_query)
            return pd.DataFrame(values, index=X_query.index, columns=[mapping[c] for c in columns])
        return PreparedPrediction(predict, probabilities=probabilities if mapping else None)

