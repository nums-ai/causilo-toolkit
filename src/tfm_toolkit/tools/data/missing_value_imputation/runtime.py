"""Construct the same shared workflow across explicitly selected backend modes."""
from pathlib import Path
from tfm_toolkit import Predictor
from tfm_toolkit.backends import Causilo, KumoTabular, TabPFN
from .example_backend import DemoBackend

BACKENDS = ('demo', 'causilo', 'kumo', 'tabpfn')
PACKAGES = {'demo': [], 'causilo': ['causilo', 'torch'],
            'kumo': ['structured-data-models', 'torch'], 'tabpfn': ['tabpfn', 'torch']}


def operating_point(backend):
    common = dict(n_estimators=1, random_state=42)
    if backend == 'causilo':
        return dict(**common, model_version='1.5', mode='local',
                    checkpoint_revision='4ca2275bae85014a19422e8c18fcf8f24c5c14e1')
    if backend == 'kumo':
        return dict(**common, size='large', mode='local_cached', checkpoint_revision='v1.0.1',
                    regression_point='mean_of_q001_to_q999')
    if backend == 'tabpfn':
        return dict(**common, model_version='V3_5', mode='local',
                    checkpoint_file='tabpfn-v3.5-20260909.safetensors')
    return dict(mode='offline_train_median_mode')


def make_predictor(backend, task, *, device, checkpoint_root: Path | None = None, capture_provenance=False):
    if checkpoint_root is not None and backend != 'causilo':
        raise ValueError('checkpoint_root is currently supported for Causilo only.')
    if backend == 'demo':
        adapter = DemoBackend(task)
    elif backend == 'causilo':
        options = dict(device=device, model_version='1.5', n_estimators=1, random_state=42)
        if checkpoint_root is not None:
            folder = 'classifier' if task == 'classification' else 'regressor'
            options['checkpoint_path'] = str(checkpoint_root / folder / 'model.safetensors')
        adapter = Causilo(task, capture_provenance=capture_provenance, **options)
    elif backend == 'kumo':
        adapter = KumoTabular(task, device=device, size='large', n_estimators=1, random_state=42,
                              capture_provenance=capture_provenance)
    elif backend == 'tabpfn':
        adapter = TabPFN(task, device=device, n_estimators=1, random_state=42,
                          capture_provenance=capture_provenance)
    else:
        raise ValueError('Unknown backend.')
    return Predictor(backend=adapter)
