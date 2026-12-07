"""Construct the same shared workflow across explicitly selected backend modes."""
from pathlib import Path
from tfm_toolkit import Predictor
from tfm_toolkit.backends import BackendSession, Causilo, KumoTabular, TabPFN
from .example_backend import DemoBackend

BACKENDS = ('demo', 'causilo', 'kumo', 'tabpfn')
PACKAGES = {'demo': [], 'causilo': ['causilo', 'torch'],
            'kumo': ['structured-data-models', 'torch'], 'tabpfn': ['tabpfn', 'torch']}


def operating_point(backend, *, reuse_weights=True, kumo_precision='fp32', kumo_compile=False):
    common = dict(n_estimators=1, random_state=42,
                  weight_residency='one_model_per_task_per_sweep' if reuse_weights else 'independent_prepared_models')
    if backend == 'causilo':
        return dict(**common, model_version='1.5', mode='local',
                    checkpoint_revision='4ca2275bae85014a19422e8c18fcf8f24c5c14e1')
    if backend == 'kumo':
        return dict(**common, size='large', mode='local_cached', precision=kumo_precision, compile_predict=kumo_compile, checkpoint_revision='v1.0.1',
                    regression_point='mean_of_q001_to_q999')
    if backend == 'tabpfn':
        return dict(**common, model_version='V3_5', mode='local',
                    checkpoint_file='tabpfn-v3.5-20260909.safetensors')
    return dict(mode='offline_train_median_mode')


def make_predictor(backend, task, *, device, checkpoint_root: Path | None = None,
                   capture_provenance=False, session=None, kumo_precision='fp32', kumo_compile=False):
    if checkpoint_root is not None and backend != 'causilo':
        raise ValueError('checkpoint_root is currently supported for Causilo only.')
    if kumo_precision!='fp32' and backend!='kumo':
        raise ValueError('Kumo precision selection requires the Kumo backend.')
    if kumo_compile and backend!='kumo':
        raise ValueError('Kumo compilation requires the Kumo backend.')
    if backend == 'demo':
        adapter = DemoBackend(task)
    elif backend == 'causilo':
        options = dict(device=device, model_version='1.5', n_estimators=1, random_state=42)
        if checkpoint_root is not None:
            folder = 'classifier' if task == 'classification' else 'regressor'
            options['checkpoint_path'] = str(checkpoint_root / folder / 'model.safetensors')
        adapter = Causilo(task, capture_provenance=capture_provenance, session=session, **options)
    elif backend == 'kumo':
        adapter = KumoTabular(task, device=device, size='large', n_estimators=1, random_state=42,
                              precision=kumo_precision, compile_predict=kumo_compile,
                              capture_provenance=capture_provenance, session=session)
    elif backend == 'tabpfn':
        adapter = TabPFN(task, device=device, n_estimators=1, random_state=42,
                          capture_provenance=capture_provenance, session=session)
    else:
        raise ValueError('Unknown backend.')
    return Predictor(backend=adapter)


class PredictorFactory:
    """Explicit model-session lifetime for a matched benchmark sweep."""
    def __init__(self, backend, *, device, checkpoint_root=None, capture_provenance=False,
                 reuse_weights=True, cache_provenance=True, kumo_precision='fp32', kumo_compile=False):
        self.backend, self.device = backend, device
        self.checkpoint_root, self.capture_provenance = checkpoint_root, capture_provenance
        self.kumo_precision = kumo_precision
        self.kumo_compile = kumo_compile
        self.session = BackendSession(cache_provenance=cache_provenance) if reuse_weights and backend != 'demo' else None

    def __call__(self, task):
        return make_predictor(self.backend, task, device=self.device, checkpoint_root=self.checkpoint_root,
                              capture_provenance=self.capture_provenance, session=self.session,
                              kumo_precision=self.kumo_precision, kumo_compile=self.kumo_compile)

    def statistics(self):
        return self.session.statistics() if self.session is not None else dict(policy='independent_prepared_models')

    def validate_provenance(self):
        return self.session.validate_provenance() if self.session is not None else dict(status='not_cached')
