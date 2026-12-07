"""Optional local TabPFN 3.5 adapter (tabpfn==10.3.0)."""
from typing import Any, Literal
from copy import deepcopy
from numbers import Integral

import pandas as pd
from .prepared import PreparedPrediction
from .provenance import capture
from .class_labels import encode_class_labels, decode_classes
from pandas.api.types import is_bool_dtype, is_numeric_dtype


class TabPFN:
    """Use the explicit V3_5 checkpoint; provider authentication may be required."""
    def __init__(self, task: Literal['classification', 'regression'], *, capture_provenance=False, session=None, **model_options: Any):
        if task not in ('classification', 'regression'):
            raise ValueError('TabPFN task must be classification or regression.')
        self.session = session
        self.capture_provenance = capture_provenance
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
        options = deepcopy(self.model_options)
        options.setdefault('categorical_features_indices', categorical)
        options.setdefault('n_estimators', 1)
        options.setdefault('random_state', 42)
        cls = TabPFNClassifier if self.task == 'classification' else TabPFNRegressor
        fit_labels, class_map = (encode_class_labels(y_context) if self.task == 'classification'
                                 else (y_context, None))
        if self.session is None:
            estimator = cls.create_default_for_version(ModelVersion.V3_5, **options)
            estimator.fit(X_context, fit_labels)
            invoke = lambda operation: operation(estimator)
        else:
            seed = options['random_state']
            if isinstance(seed, bool) or not isinstance(seed, Integral):
                raise ValueError('Backend sessions require an integer random_state.')
            options['random_state'] = int(seed)
            features, labels = X_context.copy(deep=True), fit_labels.copy(deep=True)
            def create_model():
                model = cls.create_default_for_version(ModelVersion.V3_5, **options)
                paths = model.model_path if isinstance(model.model_path, list) else [model.model_path]
                model._tfm_toolkit_checkpoint_paths = list(paths)
                model._tfm_toolkit_specs_bound = False
                return model
            def fit_context(model):
                from tabpfn.base import ModelSpecs
                was_bound = model._tfm_toolkit_specs_bound
                previous = tuple(id(m) for m in model.models_) if was_bound else None
                # Do not hand the frozen closure's list to a mutable estimator.
                model.set_params(categorical_features_indices=deepcopy(options['categorical_features_indices']))
                model.fit(features, labels)
                if was_bound and previous != tuple(id(m) for m in model.models_):
                    raise RuntimeError('TabPFN in-memory ModelSpecs did not preserve loaded model objects.')
                if not was_bound:
                    specs = [ModelSpecs(model=m, architecture_config=config,
                             inference_config=model.inference_config_,
                             norm_criterion=getattr(model, 'znorm_space_bardist_', None))
                             for m, config in zip(model.models_, model.configs_)]
                    model.set_params(model_path=specs)
                    model._tfm_toolkit_specs_bound = True
            profile = deepcopy(self.model_options)
            profile['random_state'] = int(seed)
            estimator, invoke = self.session.prepare(
                ('tabpfn', self.task), profile, create_model, fit_context)
        # Retain the actual checkpoint guard configuration for benchmark reporting.
        self.inference_config_ = getattr(estimator, 'inference_config_', None)
        if self.capture_provenance:
            paths = getattr(estimator, '_tfm_toolkit_checkpoint_paths', None)
            if paths is None:
                paths = estimator.model_path if isinstance(estimator.model_path, list) else [estimator.model_path]
            self.provenance_ = capture('tabpfn', 'tabpfn', '10.3.0', paths,
                dict(task=self.task, options=options, inference_config=self.inference_config_,
                     architecture_configs=getattr(estimator, 'configs_', None)))

        def predict(X_query):
            options = {'output_type': 'mean'} if self.task == 'regression' else {}
            return pd.Series(decode_classes(invoke(lambda model: model.predict(X_query, **options)), class_map), index=X_query.index,
                             name='prediction')
        def probabilities(X_query):
            return invoke(lambda model: pd.DataFrame(model.predict_proba(X_query), index=X_query.index,
                                columns=decode_classes(model.classes_, class_map)))

        return PreparedPrediction(predict, probabilities=probabilities if self.task == 'classification' else None)
