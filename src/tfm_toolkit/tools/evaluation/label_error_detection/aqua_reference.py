"""Exact selected AQuA SimiFeat/instance-noise execution in a remote allocation.

Selected original modules are loaded without unrelated modality initializers.
This is an explicit source-loading adaptation, not a replacement algorithm.
Real execution remains unverified until recorded model-backed jobs succeed.
"""
import argparse
import copy
import hashlib
import importlib
import importlib.util
from importlib.metadata import version
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
import types

import numpy as np
import pandas as pd

from .datasets import AQUA_REVISION, load_aqua_dataset
from .noise import inject_train_only, make_aqua_noise
from .run_cell import _digest, _write, validate_noise


def preprocess_upstream(data):
    """Reconstruct upstream feature encoding and outer-training standardization.

    Non-Adult categorical vocabularies use original train + test features, as
    upstream does before its outer split. Adult's training file is encoded on
    its own. No held-out labels are accessed; outputs are training features only.
    """
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    name = data.manifest['dataset']
    train = data.X_train.copy()
    vocabulary = train if name == 'adult' else pd.concat([train, data.X_test], ignore_index=True)
    encodings = {}
    for column in train:
        if not pd.api.types.is_numeric_dtype(vocabulary[column].dtype):
            if vocabulary[column].nunique(dropna=False) / len(vocabulary) < .05:
                encoder = LabelEncoder().fit(vocabulary[column])
                train[column] = encoder.transform(train[column])
                encodings[column] = encoder.classes_.tolist()
    numeric = train.to_numpy(dtype=np.float32)
    if not np.isfinite(numeric).all():
        raise ValueError('Pinned tabular preprocessing requires finite numeric encoded features.')
    scaler = StandardScaler().fit(numeric)
    scaled = scaler.transform(numeric)
    return scaled, {'category_vocabularies': encodings,
                    'category_scope': 'original training file' if name == 'adult' else 'original outer train and test features',
                    'scaler_scope': 'outer training features only',
                    'scaler_mean': scaler.mean_.tolist(), 'scaler_scale': scaler.scale_.tolist(),
                    'features_sha256': hashlib.sha256(scaled.tobytes()).hexdigest(),
                    'dtype': str(scaled.dtype), 'shape': list(scaled.shape)}


def _namespace(name, path):
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    sys.modules[name] = module
    return module


def load_selected_source(checkout):
    """Load unchanged needed source files in a fresh isolated Python process."""
    if sys.platform != 'linux' or not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('AQuA model source execution requires an allocated remote Linux job.')
    root = Path(checkout).resolve()
    head = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    if head != AQUA_REVISION:
        raise ValueError('Wrong AQuA source revision.')
    dirty = subprocess.check_output(['git', '-C', str(root), 'status', '--porcelain', '--untracked-files=all', '--', 'aqua'], text=True)
    if dirty:
        raise ValueError('AQuA source/config tree must be unchanged, without extra source files.')
    if any(name == 'aqua' or name.startswith('aqua.') for name in sys.modules):
        raise RuntimeError('Use a fresh reference process; AQuA was already imported.')
    # Avoid aqua.data's preset_dataloaders initializer and its NLTK download,
    # and avoid aqua.models importing every unrelated cleaning method.
    _namespace('aqua', root / 'aqua')
    configs = importlib.import_module('aqua.configs')
    utils = importlib.import_module('aqua.utils')
    _namespace('aqua.evaluation', root / 'aqua/evaluation')
    _namespace('aqua.evaluation.noise', root / 'aqua/evaluation/noise')
    data_package = _namespace('aqua.data', root / 'aqua/data')
    process = importlib.import_module('aqua.data.process_data')
    data_package.Aqdata, data_package.TestAqdata = process.Aqdata, process.TestAqdata
    _namespace('aqua.models', root / 'aqua/models')
    _namespace('aqua.models.base_architectures', root / 'aqua/models/base_architectures')
    _namespace('aqua.models.cleaning_modules', root / 'aqua/models/cleaning_modules')
    _namespace('aqua.models.cleaning_modules.simifeat', root / 'aqua/models/cleaning_modules/simifeat')
    presets = importlib.import_module('aqua.models.presets')
    architecture = importlib.import_module('aqua.models.base_architectures.tabularnet')
    simifeat = importlib.import_module('aqua.models.cleaning_modules.simifeat.simifeat')
    hashes = {}
    for name, module in list(sys.modules.items()):
        path = getattr(module, '__file__', None)
        if name.startswith('aqua.') and path:
            path = Path(path).resolve()
            if not path.is_relative_to(root):
                raise RuntimeError('Reference module escaped the pinned checkout.')
            hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return types.SimpleNamespace(configs=configs, utils=utils, data=process,
                                  presets=presets, architecture=architecture,
                                  simifeat=simifeat, source_hashes=hashes)


def _make_model(source, X, classes, dataset, device):
    config = copy.deepcopy(source.configs.model_configs['base']['mlp'])
    config['input_dim'] = X.shape[1]
    if dataset == 'car_evaluation':
        config.update(epochs=200, layers=[10])
    source.configs.model_configs['base']['mlp'] = config
    source.configs.main_config['device'] = device
    source.configs.main_config['architecture']['tabular'] = 'mlp'
    network = source.architecture.TabularNet('mlp', output_dim=classes, **config)
    optimizer = source.utils.get_optimizer(network, 'mlp')
    # Preserve AqModel's stored lr=batch_size behavior, with report.py's
    # explicit optimizer at .001. No optimizer/state reset between halves.
    aqnet = source.presets.AqNet(network, output_dim=classes, epochs=config['epochs'],
                                batch_size=config['batch_size'], lr=config['batch_size'],
                                lr_drops=config['lr_drops'], weighted_loss=False,
                                device=device, optimizer=optimizer)
    return aqnet, config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--operation', choices=['simifeat', 'instance_noise'], required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--data-directory', type=Path, required=True)
    parser.add_argument('--aqua-checkout', type=Path, required=True)
    parser.add_argument('--noise-artifact', type=Path)
    parser.add_argument('--nominal-rate', type=float, choices=[.05, .15])
    parser.add_argument('--seed', type=int, choices=[42, 43, 44], required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda:0'], required=True)
    parser.add_argument('--cpus', type=int, required=True)
    parser.add_argument('--time-limit-seconds', type=int, default=900)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if sys.platform != 'linux' or not os.environ.get('SLURM_JOB_ID'):
        parser.error('Run model references in an allocated remote Linux job, never the Mac control host.')
    if args.cpus < 5 or args.cpus > int(os.environ.get('SLURM_CPUS_PER_TASK', args.cpus)):
        parser.error('Pinned four-worker data loading requires at least five allocated CPUs; do not exceed allocation.')
    if args.time_limit_seconds < 1:
        parser.error('Use a positive bounded runtime.')
    signal.alarm(args.time_limit_seconds)
    import multiprocessing
    method = multiprocessing.get_start_method(allow_none=True)
    if method not in (None, 'fork'):
        raise RuntimeError('Selected-source AQuA requires a fresh Linux fork worker process.')
    if method is None:
        multiprocessing.set_start_method('fork')
    import torch
    torch.set_num_threads(max(1, args.cpus - 4))
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=max(1, args.cpus - 4))
    if args.device == 'cuda:0' and not torch.cuda.is_available():
        raise RuntimeError('Requested CUDA is unavailable; no silent CPU fallback.')
    if args.device == 'cuda:0':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    data = load_aqua_dataset(args.dataset, args.data_directory)
    source = load_selected_source(args.aqua_checkout)
    X, preprocessing = preprocess_upstream(data)
    source.utils.seed_everything(args.seed)
    model, model_config = _make_model(source, X, len(data.classes), args.dataset, args.device)
    manifest = dict(aqua_revision=AQUA_REVISION, dataset=args.dataset, seed=args.seed,
                    source_sha256=source.source_hashes, preprocessing=preprocessing,
                    model_config=model_config, device=args.device, cpus=args.cpus,
                    versions={p: version(p) for p in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'torch', 'torchvision')},
                    git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                    job_id=os.environ['SLURM_JOB_ID'],
                    source_loading='selected unchanged modules; unused noise exports empty; no modality initializers')
    if args.operation == 'simifeat':
        if args.noise_artifact is None:
            parser.error('SimiFeat requires the exact observed-label noise artifact.')
        artifact = json.loads(args.noise_artifact.read_text())
        observed = validate_noise(data, artifact)
        if args.seed != artifact['noise_manifest']['seed']:
            raise ValueError('SimiFeat seed must match the frozen noise repetition seed.')
        config = copy.deepcopy(source.configs.model_configs['cleaning']['simifeat'])
        # Aqdata gets observed labels only and its default all-false noise mask.
        aqdata = source.data.Aqdata(X, observed.to_numpy(dtype=np.int64))
        mask = source.simifeat.SimiFeat(model).find_label_issues(aqdata, **config)
        mask = np.asarray(mask)
        if mask.shape != (len(observed),) or not np.isin(mask, [0, 1]).all():
            raise RuntimeError('Pinned SimiFeat returned an invalid all-row mask.')
        mask = mask.astype(bool)
        np.argsort(-mask.astype(float), kind='stable')  # Include complete ranking cost.
        if args.device == 'cuda:0':
            torch.cuda.synchronize()
        result = dict(manifest, row_ids=list(data.train_ids), flagged_mask=mask.tolist(),
                      noise_artifact_sha256=_digest(artifact), includes_feature_model_training=True,
                      simifeat_config=config, tie_policy='flagged first, stable source input order',
                      pipeline_seconds=time.perf_counter() - start,
                      source_behavior='same model/Adam state retained across both passes; not strictly OOF')
    else:
        if args.nominal_rate is None:
            parser.error('Instance noise requires a nominal rate.')
        original_aqdata = source.data.Aqdata(X, data.y_train.to_numpy(dtype=np.int64))
        model.fit(original_aqdata)
        noise, noise_manifest = make_aqua_noise(args.aqua_checkout, 'instance_dependent',
                                               n_classes=len(data.classes), nominal_rate=args.nominal_rate,
                                               model=model, data=original_aqdata, device=args.device)
        # The upstream default extraction batch is 32; extraction order is fixed.
        injected = inject_train_only(data.X_train, data.y_train, data.X_test, data.y_test,
                                      noise=noise, seed=args.seed, source_manifest=noise_manifest)
        if args.device == 'cuda:0':
            torch.cuda.synchronize()
        result = dict(dataset=args.dataset, row_ids=list(data.train_ids),
                      observed_labels=injected.observed_labels.tolist(), data_manifest=data.manifest,
                      data_manifest_sha256=_digest(data.manifest),
                      noise_manifest=dict(injected.manifest, feature_model=manifest,
                                          preparation_seconds=time.perf_counter() - start),
                      preparation_commit=manifest['git_commit'], scope='synthetic instance-dependent injection only')
    result['resources'] = {'peak_parent_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                           'peak_children_rss_kib': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                           'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated() if args.device == 'cuda:0' else 0}
    _write(args.output, result)
    # Retain the actual trained state for reproducibility, never publish implicitly.
    torch.save({'model': model.model.state_dict(), 'optimizer': model.optimizer.state_dict(),
                'model_config': model_config, 'source': manifest}, args.output.with_suffix('.model.pt'))
    print(json.dumps({'operation': args.operation, 'output': str(args.output), 'job_id': manifest['job_id']}))


if __name__ == '__main__':
    main()
