"""Evaluator-only loading of exact pinned AQuA noise and train-only corruption.

AQuA remains an external MIT dependency. No upstream source is vendored or
rewritten. Its old sklearn constructor requires an isolated compatible runtime.
"""
from dataclasses import dataclass
import hashlib
import importlib
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys
import types
from typing import Any

import numpy as np
import pandas as pd

AQUA_REVISION = '84d3abd1c6e64b09057de854c4f908e733598457'
MODULES = {
    'uniform': ('uniform_noise', 'UniformNoise'),
    'class_dependent': ('class_dependent_noise', 'ClassDependentNoise'),
    'asymmetric': ('asymmetric_noise', 'AsymmetricNoise'),
    'instance_dependent': ('instance_dependent_noise', 'InstanceDependentNoise'),
}


@dataclass(frozen=True)
class InjectedTrainingLabels:
    """Evaluator artifact. Never provide original labels/mask to the detector."""
    observed_labels: pd.Series
    planted_mask: np.ndarray
    manifest: dict


def calibrated_class_matrix(labels: pd.Series, nominal_rate: float) -> np.ndarray:
    """Freeze class-varying cyclic flips with expected training rate p.

    Column j is P(observed class | original class j). Per-class rates are
    proportional to j+1, normalized by original training class frequencies.
    This fixes the scalar-rate extension absent from upstream ClassDependentNoise.
    """
    if nominal_rate not in (.05, .15):
        raise ValueError('The frozen protocol uses nominal rates 0.05 and 0.15.')
    values = np.asarray(labels)
    classes = np.unique(values)
    if len(classes) < 2 or not np.array_equal(classes, np.arange(len(classes))):
        raise ValueError('Original training labels must cover contiguous encoded classes.')
    counts = np.bincount(values.astype(int), minlength=len(classes))
    weights = np.arange(1, len(classes) + 1, dtype=float)
    rates = nominal_rate * weights / np.average(weights, weights=counts)
    if (rates >= 1).any():
        raise ValueError('Class-rate calibration would exceed one; no silent clipping.')
    matrix = np.diag(1 - rates)
    for label, rate in enumerate(rates):
        matrix[(label + 1) % len(classes), label] = rate
    return matrix


def make_aqua_noise(
    checkout: str | Path, mechanism: str, *, n_classes: int, nominal_rate: float,
    transition_matrix: np.ndarray | None = None, model: Any = None,
    data: Any = None, device: str = 'cpu',
) -> tuple[Any, dict]:
    """Import only required unchanged noise modules from the exact upstream pin.

    Instance noise requires an externally trained, pinned AQuA feature model and
    its training-only dataset. The model/data are never inferred or substituted.
    Run in sklearn 1.3.2 (compatible with upstream's two sparse keywords), with
    PyTorch installed for the class/instance modules. Keep this environment
    separate from the matched Cleanlab 2.9.0 evaluator.
    """
    if mechanism not in MODULES or nominal_rate not in (.05, .15):
        raise ValueError('Use a frozen AQuA mechanism and nominal rate.')
    if isinstance(n_classes, bool) or not isinstance(n_classes, int) or n_classes < 2:
        raise ValueError('n_classes must be an integer at least two.')
    if mechanism in ('uniform', 'class_dependent') and version('scikit-learn') != '1.3.2':
        raise RuntimeError('Exact upstream OneHotEncoder calls require the pinned sklearn==1.3.2 noise runtime.')
    root = Path(checkout).resolve()
    head = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    if head != AQUA_REVISION:
        raise ValueError(f'AQuA checkout must be exactly {AQUA_REVISION}.')
    module, class_name = MODULES[mechanism]
    relative = Path('aqua/evaluation/noise')
    hashes = {}
    for name in ('noise_abc.py', module + '.py'):
        path = root / relative / name
        original = subprocess.check_output(['git', '-C', str(root), 'show', f'{AQUA_REVISION}:{relative / name}'])
        current = path.read_bytes()
        if current != original:
            raise ValueError(f'Pinned upstream noise source was modified: {name}')
        hashes[name] = hashlib.sha256(current).hexdigest()
    package_name = '_tfm_aqua_noise_' + hashlib.sha256(str(root).encode()).hexdigest()[:12]
    if package_name not in sys.modules:
        package = types.ModuleType(package_name)
        package.__path__ = [str(root / relative)]
        sys.modules[package_name] = package
    cls = getattr(importlib.import_module(f'{package_name}.{module}'), class_name)
    options = dict(n_classes=n_classes)
    if mechanism == 'class_dependent':
        matrix = np.asarray(transition_matrix, dtype=float)
        if (matrix.shape != (n_classes, n_classes) or not np.isfinite(matrix).all() or
                (matrix < 0).any() or not np.allclose(matrix.sum(axis=0), 1)):
            raise ValueError('Class noise needs a finite nonnegative column-stochastic transition matrix.')
        options.update(noise_type='noise_rate', noise_transition_matrix=matrix)
    else:
        options['noise_rate'] = nominal_rate
    if mechanism == 'instance_dependent':
        if model is None or data is None:
            raise ValueError('Exact instance noise requires a trained pinned feature model and training-only data.')
        options.update(model=model, data=data, device=device, batch_size=32)
    noise = cls(**options)
    return noise, {'aqua_revision': head, 'mechanism': mechanism, 'nominal_rate': nominal_rate,
                   'source_sha256': hashes, 'sklearn_version': version('scikit-learn'),
                   'transition_matrix': np.asarray(transition_matrix).tolist() if transition_matrix is not None else None}


def inject_train_only(
    X_train: pd.DataFrame, original_train: pd.Series,
    X_test: pd.DataFrame, original_test: pd.Series, *, noise: Any, seed: int,
    source_manifest: dict,
) -> InjectedTrainingLabels:
    """Give the injector copies of training data only; verify protected inputs.

    Preserve the caller's NumPy RNG state. Returned planted truth is strictly an
    evaluator artifact. The detector receives only observed_labels and OOF scores.
    """
    for X, labels in ((X_train, original_train), (X_test, original_test)):
        if (not isinstance(X, pd.DataFrame) or X.empty or not isinstance(labels, pd.Series) or
                not X.index.equals(labels.index) or labels.isna().any()):
            raise ValueError('Both partitions require nonempty aligned features and nonmissing label Series.')
    if not X_train.columns.equals(X_test.columns):
        raise ValueError('Train/test feature schemas must agree.')
    protected = [X_train.copy(deep=True), original_train.copy(deep=True),
                 X_test.copy(deep=True), original_test.copy(deep=True)]
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        returned_X, noisy = noise.add_noise(X_train.to_numpy(copy=True), original_train.to_numpy(copy=True))
    finally:
        np.random.set_state(state)
    for before, after in zip(protected, (X_train, original_train, X_test, original_test)):
        if not before.equals(after):
            raise RuntimeError('Corruption changed a protected original partition.')
    if not pd.DataFrame(returned_X).equals(pd.DataFrame(X_train.to_numpy())):
        raise RuntimeError('Label corruption changed training features.')
    noisy = np.asarray(noisy)
    if noisy.shape != (len(original_train),) or noisy.dtype.kind not in 'iu' or not np.isin(noisy, original_train.unique()).all():
        raise ValueError('Injected labels must retain row count and encoded class vocabulary.')
    mask = noisy != original_train.to_numpy()
    mask.setflags(write=False)
    observed = pd.Series(noisy, index=original_train.index, name=original_train.name)
    return InjectedTrainingLabels(observed, mask,
        dict(source_manifest, seed=seed, training_rows=len(original_train), test_rows=len(original_test),
             realized_flip_rate=float(mask.mean()), planted_count=int(mask.sum()),
             corruption_train_only=True, test_partition_unchanged=True))
