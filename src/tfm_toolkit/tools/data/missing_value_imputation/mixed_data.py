"""Prepare official TabArena r0/f0 inputs on an approved isolated CPU worker."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def index_sha256(index):
    return hashlib.sha256(pd.util.hash_pandas_object(index, index=False).to_numpy().tobytes()).hexdigest()


def configure_openml_cache(cache):
    cache = Path(cache).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    # These must be set before OpenML's import-time config/log setup.
    os.environ['OPENML_CACHE_DIR'] = str(cache)
    os.environ['XDG_CONFIG_HOME'] = str(cache / 'config')
    import openml
    openml.config.set_root_cache_directory(cache)
    return openml


def categorical_inputs(train, test, columns):
    """Fit category vocabularies on observed training values only.

    Query values remain objects so unseen observed values survive without
    extending the training vocabulary. Call again after artificial masking.
    """
    train, test = train.copy(deep=True), test.copy(deep=True)
    for column in columns:
        train[column] = pd.Categorical(train[column].astype(object))
        test[column] = test[column].astype(object)
    return train, test


def load_official_task(entry):
    """Separate targets before returning training/test predictor frames."""
    import openml
    task = openml.tasks.get_task(entry['task_id'], download_splits=True,
                                download_data=True, download_qualities=False,
                                download_features_meta_data=True)
    dataset = task.get_dataset()
    if getattr(dataset, 'md5_checksum', None) != entry['data_md5']:
        raise ValueError('OpenML dataset metadata checksum differs from the frozen revision.')
    if dataset.dataset_id != entry['dataset_id'] or str(dataset.version) != str(entry['dataset_version']):
        raise ValueError('OpenML task resolves to a different frozen dataset revision.')
    if task.target_name not in entry['target_features'] or len(entry['target_features']) != 1:
        raise ValueError('Target schema differs from frozen manifest.')
    X, y, categorical, names = dataset.get_data(target=task.target_name, dataset_format='dataframe')
    if not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series):
        raise ValueError('Expected a single-target DataFrame task.')
    if task.target_name in X.columns or not y.index.equals(X.index) or y.isna().any():
        raise ValueError('Predictors must exclude intact aligned downstream targets.')
    sdk_categories = {name for name, flag in zip(names, categorical) if flag}
    features = getattr(dataset, 'features', None)
    actual_categories = ({feature.name for feature in features.values()
                          if feature.name in X.columns and feature.data_type == 'nominal'}
                         if features else sdk_categories)
    if actual_categories != set(entry['categorical_predictors']):
        raise ValueError('Native categorical predictor schema differs from frozen manifest.')
    if sdk_categories - actual_categories:
        raise ValueError('SDK reports undeclared categorical predictors.')
    train, test = task.get_train_test_split_indices(repeat=0, fold=0, sample=0)
    train, test = np.asarray(train, dtype=np.int64), np.asarray(test, dtype=np.int64)
    if (len(np.unique(train)) != len(train) or len(np.unique(test)) != len(test)
            or len(np.intersect1d(train, test)) or not len(train) or not len(test)
            or min(train.min(), test.min()) < 0 or max(train.max(), test.max()) >= len(X)):
        raise ValueError('Official split indices are invalid or overlap.')
    source_file = getattr(dataset, 'parquet_file', None) or getattr(dataset, 'data_file', None)
    if source_file is None or not Path(source_file).is_file():
        raise ValueError('Cannot capture the actual downloaded OpenML source file identity.')
    metadata = dict(source_rows=len(X), train_rows=len(train), test_rows=len(test),
                    categorical_role_source='openml_feature_metadata' if features else 'sdk_indicator',
                    sdk_categorical_indicator_omissions=sorted(actual_categories-sdk_categories),
                    categorical_vocabulary_policy='observed_training_only',
                    train_row_index_sha256=index_sha256(X.iloc[train].index),
                    test_row_index_sha256=index_sha256(X.iloc[test].index), source_file_sha256=sha256(source_file), source_format=Path(source_file).suffix,
                    task_id=entry['task_id'], dataset_id=entry['dataset_id'],
                    dataset_version=entry['dataset_version'], repeat=0, fold=0, sample=0,
                    target_name=task.target_name, native_categorical=sorted(actual_categories),
                    official_metric=entry['official_metric'], problem_type=entry['problem_type'],
                    license=entry['license'], declared_source_md5=entry['data_md5'],
                    train_split_sha256=hashlib.sha256(train.tobytes()).hexdigest(),
                    test_split_sha256=hashlib.sha256(test.tobytes()).hexdigest())
    X_train, X_test = categorical_inputs(X.iloc[train], X.iloc[test], actual_categories)
    return X_train, X_test, y.iloc[train].copy(), y.iloc[test].copy(), train, test, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True, help='Worker-local private OpenML cache')
    parser.add_argument('--task-id', type=int, action='append', help='Explicit pilot selection; otherwise all 34')
    args = parser.parse_args()
    openml = configure_openml_cache(args.cache)
    source = Path(__file__).with_name('tabarena_manifest.json')
    manifest = json.loads(source.read_text())
    eligible = [t for t in manifest['tasks'] if t['eligible']]
    if args.task_id:
        if set(args.task_id) - {t['task_id'] for t in eligible}:
            parser.error('Task selection contains an ineligible or unpinned ID')
        eligible = [t for t in eligible if t['task_id'] in args.task_id]
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    for entry in eligible:
        record = dict(task_id=entry['task_id'], status='failed')
        try:
            X_train, X_test, y_train, y_test, train, test, metadata = load_official_task(entry)
            directory = args.output / str(entry['task_id'])
            directory.mkdir()
            files = dict(X_train=X_train, X_test=X_test,
                         y_train=y_train.to_frame(name='target'), y_test=y_test.to_frame(name='target'))
            for name, frame in files.items():
                frame.to_parquet(directory / (name + '.parquet'))
            np.savez(directory / 'split.npz', train=train, test=test)
            metadata['file_sha256'] = {p.name: sha256(p) for p in directory.iterdir() if p.is_file()}
            (directory / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
            record.update(status='ok', metadata_sha256=sha256(directory / 'metadata.json'))
        except Exception as error:
            record.update(error_type=type(error).__name__, error=str(error))
        records.append(record)
        result = dict(expected_tasks=34, expected_masks=102, pilot=bool(args.task_id),
                      source_manifest_sha256=sha256(source), records=records,
                      versions={p: importlib.metadata.version(p) for p in ['openml', 'pandas', 'numpy', 'pyarrow']})
        (args.output / 'prepared.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(completed_tasks=sum(r['status'] == 'ok' for r in records), expected_tasks=34)))


if __name__ == '__main__':
    main()
