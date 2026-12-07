"""Reconstruct held-out mixed predictors and score official downstream loss."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
from pathlib import Path
import time
import zlib

import numpy as np
import pandas as pd

from . import MissingValueImputer
from .comparators import ExtensionsImputer, HyperImputeHeldout, MedianMode, UnsupportedComparator
from .downstream import evaluate_downstream
from .masking import AuditMasker
from .metrics import columnwise_nrmse
from .mixed_data import sha256, index_sha256, categorical_inputs
from .runtime import BACKENDS, PACKAGES, PredictorFactory, operating_point

PATTERNS = ('mcar10', 'mcar30', 'mar30')
METHODS = ('toolkit', 'median_mode', 'extensions', 'hyperimpute', 'native')


def seed_for(task_id, pattern, partition, base=42):
    return zlib.crc32(f'{base}|{task_id}|{pattern}|{partition}'.encode())


def reconstruction(truth, completed, mask, categorical):
    """Masked held-out columnwise macro-F1 and numeric NRMSE only."""
    if not completed.index.equals(truth.index) or not completed.columns.equals(truth.columns):
        raise ValueError('Imputer changed row/column order')
    if completed.isna().any().any():
        raise ValueError('Imputer did not fill all supported missing cells')
    categorical_scores, numeric = {}, []
    for col in truth:
        observed = ~truth[col].isna()
        # Here truth is the masked input for preservation checks elsewhere;
        # reconstruction truth includes hidden values, so check mask complement.
        preserved = observed & ~mask[col]
        if not truth[col][preserved].astype(object).equals(completed[col][preserved].astype(object)):
            raise ValueError('An observed scalar changed')
        selected = mask[col].to_numpy()
        if col in categorical:
            if not selected.any():
                continue
            expected = truth[col].iloc[np.flatnonzero(selected)].astype(object)
            actual = completed[col].iloc[np.flatnonzero(selected)].astype(object)
            labels = pd.unique(pd.concat([expected, actual], ignore_index=True))
            scores = []
            for label in labels:
                positive, predicted = (expected.to_numpy() == label), (actual.to_numpy() == label)
                tp = int((positive & predicted).sum())
                denominator = int(positive.sum() + predicted.sum())
                scores.append(2 * tp / denominator if denominator else 0.)
            categorical_scores[col] = dict(macro_f1=float(np.mean(scores)), masked_cells=int(selected.sum()))
        else:
            numeric.append(col)
    numeric_metric = None
    if numeric:
        values = truth[numeric].to_numpy(dtype=float, na_value=np.nan)
        # Native missing truths are never synthetically masked or scored.
        values = np.where(np.isfinite(values), values, 0.)
        numeric_metric = columnwise_nrmse(values, completed[numeric].to_numpy(dtype=float),
                                         mask[numeric].to_numpy(dtype=bool))
    return dict(categorical_macro_f1=float(np.mean([v['macro_f1'] for v in categorical_scores.values()]))
                if categorical_scores else None, categorical_columns=categorical_scores,
                numeric=numeric_metric)


def check_preserved(original, completed):
    if not original.index.equals(completed.index) or not original.columns.equals(completed.columns):
        raise ValueError('Imputer changed row/column order')
    for col in original:
        observed = original[col].notna()
        if not original[col][observed].astype(object).equals(completed[col][observed].astype(object)):
            raise ValueError(f'Observed values changed in {col!r}')
    if completed.isna().any().any():
        raise ValueError('Supported missing cells remain unfilled')


def make_imputer(method, backend, device, predictor_factory):
    if method == 'toolkit':
        return MissingValueImputer(predictor_factory)
    if method == 'median_mode':
        return MedianMode()
    if method == 'extensions':
        return ExtensionsImputer(device=device, seed=42, capture_provenance=True)
    if method == 'hyperimpute':
        return HyperImputeHeldout()
    raise ValueError('Unknown imputer method')


def run_pair(entry, metadata, X_train, X_test, y_train, y_test, *, pattern, methods,
             backend, device, repeats, output, predictor_factory=None, record_callback=None):
    if predictor_factory is None:
        predictor_factory = PredictorFactory(backend, device=device, capture_provenance=True)
    if device.startswith('cuda'):
        import torch
    masker = AuditMasker(pattern).fit(X_train)
    train_mask = masker.mask(X_train, seed=seed_for(entry['task_id'], pattern, 'train'))
    test_mask = masker.mask(X_test, seed=seed_for(entry['task_id'], pattern, 'test'))
    train, test = X_train.mask(train_mask), X_test.mask(test_mask)
    train, test = categorical_inputs(train, test, entry['categorical_predictors'])
    output.mkdir(parents=True, exist_ok=True)
    np.savez(output / 'masks.npz', train=train_mask.to_numpy(), test=test_mask.to_numpy())
    def synchronize():
        if device.startswith('cuda'):
            import torch
            torch.cuda.synchronize()
    records = []
    for method in methods:
        record = dict(task_id=entry['task_id'], dataset_id=entry['dataset_id'], pattern=pattern,
                      method=method, backend=backend, status='failed', reconstruction_status='not_run',
                      categorical_vocabulary_policy='observed_masked_training_only',
                      downstream_status='not_run',
                      train_seed=seed_for(entry['task_id'], pattern, 'train'),
                      test_seed=seed_for(entry['task_id'], pattern, 'test'),
                      mask_sha256=sha256(output / 'masks.npz'),
                      train_masked_cells=int(train_mask.to_numpy().sum()),
                      test_masked_cells=int(test_mask.to_numpy().sum()),
                      train_split_sha256=metadata['train_split_sha256'],
                      test_split_sha256=metadata['test_split_sha256'])
        try:
            if method == 'native':
                completed_train, completed_test = train, test
                record['reconstruction_status'] = 'not_applicable'
            else:
                times, losses, peak = [], [], []
                for repeat in range(repeats + 1):
                    synchronize()
                    if device.startswith('cuda'):
                        torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                    imputer = make_imputer(method, backend, device, predictor_factory)
                    record['backend_provenance'] = getattr(imputer, 'provenance_', [])
                    completed_train = imputer.fit_transform(train)
                    completed_test = imputer.transform(test)
                    synchronize()
                    times.append(time.perf_counter() - start)
                    if device.startswith('cuda'):
                        peak.append(int(torch.cuda.max_memory_allocated()))
                    check_preserved(train, completed_train)
                    check_preserved(test, completed_test)
                    losses.append(reconstruction(X_test, completed_test, test_mask, entry['categorical_predictors']))
                    record['backend_provenance'] = getattr(imputer, 'provenance_', [])
                    del imputer
                record.update(cold_seconds=times[0], warm_seconds=times[1:],
                              warm_p95_seconds=float(np.quantile(times[1:], .95)),
                              peak_cuda_allocated_bytes=max(peak) if peak else None,
                              reconstruction=losses[-1], reconstruction_repeats=losses,
                              observed_preserved=True, all_supported_filled=True, reconstruction_status='ok')
                directory = output / method
                directory.mkdir(exist_ok=True)
                completed_train.to_parquet(directory / 'completed_train.parquet')
                completed_test.to_parquet(directory / 'completed_test.parquet')
            task = 'regression' if entry['problem_type'] == 'regression' else 'classification'
            adapter = predictor_factory(task).backend
            synchronize()
            start = time.perf_counter()
            loss, predictions, score_metadata = evaluate_downstream(
                adapter, completed_train, y_train, completed_test, y_test,
                problem_type=entry['problem_type'], metric=entry['official_metric'])
            synchronize()
            score_metadata['backend_provenance'] = getattr(adapter, 'provenance_', None)
            del adapter
            record.update(downstream_seconds=time.perf_counter() - start,
                          downstream_official_test_loss=loss, downstream=score_metadata, downstream_status='ok', status='ok')
            directory = output / method
            directory.mkdir(exist_ok=True)
            predictions.columns = predictions.columns.map(str)
            predictions.to_parquet(directory / 'downstream_predictions.parquet')
        except UnsupportedComparator as error:
            record.update(status='unsupported', reconstruction_status='unsupported', error_type=type(error).__name__, error=str(error))
        except Exception as error:
            record.update(error_type=type(error).__name__, error=str(error))
            if record['reconstruction_status'] == 'ok' or method == 'native':
                record['downstream_status'] = 'failed'
            else:
                record['reconstruction_status'] = 'failed'
        records.append(record)
        if record_callback is not None:
            record_callback(record)
    return records


def load_prepared_task(data_root, entry, source_manifest_sha256):
    preparation = json.loads((data_root / 'prepared.json').read_text())
    if preparation['source_manifest_sha256'] != source_manifest_sha256:
        raise ValueError('Prepared data uses a different frozen task manifest')
    records = preparation['records']
    if len({record['task_id'] for record in records}) != len(records):
        raise ValueError('Duplicate task preparation records')
    record = next((r for r in records if r['task_id'] == entry['task_id']), None)
    directory = data_root / str(entry['task_id'])
    if record is None or record['status'] != 'ok':
        raise ValueError('No successful preparation record for this task')
    if sha256(directory / 'metadata.json') != record['metadata_sha256']:
        raise ValueError('Prepared task metadata checksum differs')
    metadata = json.loads((directory / 'metadata.json').read_text())
    if (metadata['task_id'] != entry['task_id'] or metadata['dataset_id'] != entry['dataset_id'] or
            metadata['target_name'] not in entry['target_features'] or
            set(metadata['native_categorical']) != set(entry['categorical_predictors']) or
            metadata['official_metric'] != entry['official_metric'] or
            metadata['problem_type'] != entry['problem_type'] or
            metadata['sample'] != 0 or str(metadata['dataset_version']) != str(entry['dataset_version']) or
            metadata['repeat'] != 0 or metadata['fold'] != 0):
        raise ValueError('Prepared inputs differ from the frozen task/split')
    required = {'X_train.parquet', 'X_test.parquet', 'y_train.parquet', 'y_test.parquet', 'split.npz'}
    if set(metadata['file_sha256']) != required:
        raise ValueError('Preparation must bind exactly all five required input files')
    for name, digest in metadata['file_sha256'].items():
        if sha256(directory / name) != digest:
            raise ValueError(f'Prepared input checksum differs: {name}')
    with np.load(directory / 'split.npz', allow_pickle=False) as split:
        if set(split.files) != {'train', 'test'}:
            raise ValueError('Unexpected official split array names')
        train, test = split['train'], split['test']
    if (train.ndim != 1 or test.ndim != 1 or train.dtype != np.dtype('int64') or test.dtype != np.dtype('int64') or
            len(train) != metadata['train_rows'] or len(test) != metadata['test_rows'] or
            not len(train) or not len(test) or len(np.unique(train)) != len(train) or
            len(np.unique(test)) != len(test) or len(np.intersect1d(train, test)) or
            min(train.min(), test.min()) < 0 or max(train.max(), test.max()) >= metadata['source_rows'] or
            hashlib.sha256(train.tobytes()).hexdigest() != metadata['train_split_sha256'] or
            hashlib.sha256(test.tobytes()).hexdigest() != metadata['test_split_sha256']):
        raise ValueError('Official split arrays fail integrity checks')
    frames = [pd.read_parquet(directory / (name + '.parquet')) for name in
              ['X_train', 'X_test', 'y_train', 'y_test']]
    X_train, X_test, y_train, y_test = frames[0], frames[1], frames[2].iloc[:, 0], frames[3].iloc[:, 0]
    for column in entry['categorical_predictors']:
        if isinstance(X_train[column].dtype, pd.CategoricalDtype) and set(X_train[column].cat.categories) != set(X_train[column].dropna()):
            raise ValueError('Training categorical dtype contains unobserved categories')
    if (len(X_train) != len(train) or len(X_test) != len(test) or
            index_sha256(X_train.index) != metadata['train_row_index_sha256'] or
            index_sha256(X_test.index) != metadata['test_row_index_sha256'] or
            not X_train.index.equals(y_train.index) or not X_test.index.equals(y_test.index) or
            not X_train.columns.equals(X_test.columns) or metadata['target_name'] in X_train.columns):
        raise ValueError('Prepared frame row order, lengths or target separation differ')
    return X_train, X_test, y_train, y_test, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--backend', choices=BACKENDS, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--checkpoint-root',type=Path,help='Explicit approved Causilo checkpoint bundle')
    parser.add_argument('--kumo-precision',choices=['fp32','amp_fp16'],default='fp32')
    parser.add_argument('--repeats', type=int, default=20)
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    parser.add_argument('--task-id', type=int, action='append')
    parser.add_argument('--pattern', choices=PATTERNS, action='append', help='Explicit pilot mask selection')
    args = parser.parse_args()
    if args.kumo_precision!='fp32' and (args.backend!='kumo' or not args.device.startswith('cuda')):
        parser.error('Kumo AMP requires --backend kumo --device cuda')
    if args.checkpoint_root is not None and args.backend!='causilo':
        parser.error('--checkpoint-root requires --backend causilo')
    if args.repeats < 1:
        parser.error('Repeats must be positive')
    source = Path(__file__).with_name('tabarena_manifest.json')
    manifest = json.loads(source.read_text())
    entries = [e for e in manifest['tasks'] if e['eligible']]
    if args.task_id:
        if set(args.task_id) - {e['task_id'] for e in entries}:
            parser.error('Task selection contains unpinned or ineligible IDs')
        entries = [e for e in entries if e['task_id'] in args.task_id]
    args.output.mkdir(parents=True, exist_ok=False)
    def version(package):
        try:
            return importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            return None
    run = dict(git_commit=os.getenv('TFM_TOOLKIT_COMMIT') or subprocess.check_output(
                   ['git', 'rev-parse', 'HEAD'], text=True).strip(), job_id=os.getenv('SLURM_JOB_ID'),
               categorical_vocabulary_policy='observed_masked_training_only',
               base_seed=42, backend=args.backend, operating_point=operating_point(args.backend,kumo_precision=args.kumo_precision), device=args.device,
               expected_tasks=34, expected_masks=102, source_manifest_sha256=sha256(source),
               preparation_sha256=sha256(args.data_root / 'prepared.json'),
               pilot=bool(args.task_id or args.pattern), requested_patterns=args.pattern or list(PATTERNS), requested_methods=args.methods, repeats=args.repeats,
               requested_task_ids=[entry['task_id'] for entry in entries],
               versions={p: version(p) for p in
                         ['numpy', 'pandas', 'scipy', 'scikit-learn', 'openml', 'autogluon.core', 'pyarrow'] + PACKAGES[args.backend] +
                         (['tabpfn-extensions', 'tabpfn'] if 'extensions' in args.methods else [])})
    if args.device.startswith('cuda'):
        import torch
        torch.set_num_threads(int(os.getenv('OMP_NUM_THREADS','4')))
        torch.set_num_interop_threads(1)
        properties=torch.cuda.get_device_properties(torch.cuda.current_device())
        run['hardware']=dict(name=properties.name,uuid=str(properties.uuid),total_memory=properties.total_memory,cuda=torch.version.cuda)
        run['cpu_threads']=dict(intraop=torch.get_num_threads(),interop=torch.get_num_interop_threads())
    (args.output / 'run.json').write_text(json.dumps(run, indent=2) + '\n')
    predictor_factory = PredictorFactory(args.backend, device=args.device, checkpoint_root=args.checkpoint_root,
                                         capture_provenance=True,kumo_precision=args.kumo_precision)
    with (args.output / 'records.jsonl').open('w') as stream:
        for entry in entries:
            try:
                X_train, X_test, y_train, y_test, metadata = load_prepared_task(
                    args.data_root, entry, sha256(source))
                for pattern in (args.pattern or PATTERNS):
                    emitted=set()
                    def write_record(record):
                        stream.write(json.dumps(record, default=lambda v: v.item() if isinstance(v, np.generic) else str(v)) + '\n')
                        stream.flush()
                        emitted.add(record['method'])
                    try:
                        run_pair(entry, metadata, X_train, X_test, y_train, y_test,
                                           pattern=pattern, methods=args.methods, backend=args.backend,
                                           device=args.device, repeats=args.repeats,
                                           output=args.output / str(entry['task_id']) / pattern, predictor_factory=predictor_factory,
                                           record_callback=write_record)
                    except Exception as error:
                        for method in args.methods:
                            if method not in emitted:
                                write_record(dict(task_id=entry['task_id'], pattern=pattern, method=method,
                                        status='failed', error=str(error), error_type=type(error).__name__)
                                )
            except Exception as error:
                for pattern in (args.pattern or PATTERNS):
                    for method in args.methods:
                        stream.write(json.dumps(dict(task_id=entry['task_id'], pattern=pattern, method=method,
                                                     status='failed', error=str(error), error_type=type(error).__name__)) + '\n')
                stream.flush()
    (args.output / 'session.json').write_text(json.dumps(predictor_factory.statistics(), indent=2) + '\n')
    (args.output / 'provenance-validation.json').write_text(
        json.dumps(predictor_factory.validate_provenance(), indent=2) + '\n')
    print('Mixed audit records saved; run the paired report before making any adoption claim.')


if __name__ == '__main__':
    main()
