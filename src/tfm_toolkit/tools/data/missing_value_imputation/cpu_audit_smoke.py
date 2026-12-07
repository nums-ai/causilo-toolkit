"""Small CPU-only contract smoke using the real pinned official scorer."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import resource

if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
    resource.setrlimit(resource.RLIMIT_AS, (8 * 1024**3, 8 * 1024**3))

import numpy as np
import pandas as pd

from tfm_toolkit.backends.prepared import PreparedPrediction
from .downstream import evaluate_downstream
from .mixed_benchmark import run_pair
from .mixed_data import configure_openml_cache


class FixedProbabilityBackend:
    def __init__(self, values, classes):
        self.values, self.classes = values, classes
    def prepare(self, X, y):
        def labels(query):
            raise AssertionError('Official probability metrics must use genuine probabilities')
        return PreparedPrediction(labels, probabilities=lambda query: pd.DataFrame(
            self.values, columns=self.classes, index=query.index))


class FixedRegressionBackend:
    def prepare(self, X, y):
        return PreparedPrediction(lambda query: pd.Series(1., index=query.index))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    openml = configure_openml_cache(args.output / 'openml-cache')
    if not Path(openml.config.get_cache_directory()).is_relative_to((args.output / 'openml-cache').resolve()):
        raise ValueError('OpenML cache escaped the explicit scratch directory')
    expected_version = '1.6.4b20261109'
    if importlib.metadata.version('autogluon.core') != expected_version:
        raise ValueError('The official scorer smoke requires the exact declared AutoGluon core pin')
    train = pd.DataFrame({'x': np.arange(6.)})
    binary_test = pd.DataFrame({'x': [7., 8.]}, index=[9, 9])
    binary_y = pd.Series(['no', 'yes', 'no', 'yes', 'no', 'yes'])
    auc, _, _ = evaluate_downstream(
        FixedProbabilityBackend([[.9, .1], [.2, .8]], [1, 0]), train, binary_y,
        binary_test, pd.Series(['yes', 'no'], index=binary_test.index), problem_type='binary', metric='roc_auc')
    multi_test = pd.DataFrame({'x': [7., 8., 9.]})
    multiclass_y = pd.Series(['a', 'b', 'c', 'a', 'b', 'c'])
    log_loss, _, _ = evaluate_downstream(
        FixedProbabilityBackend([[.05, .9, .05], [.1, .1, .8], [.7, .2, .1]], [2, 0, 1]),
        train, multiclass_y, multi_test, pd.Series(['a', 'b', 'c']),
        problem_type='multiclass', metric='log_loss')
    rmse, _, _ = evaluate_downstream(FixedRegressionBackend(), train, pd.Series(np.arange(6.)),
        binary_test, pd.Series([0., 2.], index=binary_test.index), problem_type='regression', metric='rmse')
    expected_log_loss = float(-np.log([.9, .8, .7]).mean())
    np.testing.assert_allclose([auc, log_loss, rmse], [0., expected_log_loss, 1.], atol=1e-12)
    X = pd.DataFrame({'x': np.arange(80., dtype=float), 'cat': pd.Categorical(['a', 'b'] * 40)})
    X.loc[2, 'cat'] = np.nan
    y = pd.Series([0, 1] * 40)
    records = run_pair(dict(task_id=999000, dataset_id=0, problem_type='binary',
                           official_metric='roc_auc', categorical_predictors=['cat']),
        dict(train_split_sha256='synthetic-first64', test_split_sha256='synthetic-last16'),
        X.iloc[:64], X.iloc[64:], y.iloc[:64], y.iloc[64:], pattern='mcar10',
        methods=['toolkit', 'median_mode', 'hyperimpute', 'native'], backend='demo',
        device='cpu', repeats=1, output=args.output / 'synthetic-pair')
    if {r['method']:r['status'] for r in records} != dict(toolkit='ok', median_mode='ok',
                                                        hyperimpute='unsupported', native='ok'):
        raise AssertionError(records)
    result = dict(track='synthetic_cpu_contract_only', official_losses=dict(roc_auc_loss=auc,
                  multiclass_log_loss=log_loss, rmse=rmse), records=records,
                  limits=dict(cpu_seconds=30, virtual_memory_bytes=8 * 1024**3, threads=1),
                  versions={p:importlib.metadata.version(p) for p in
                            ['numpy', 'pandas', 'scipy', 'scikit-learn', 'autogluon.core', 'autogluon.common', 'autogluon.features', 'pyarrow', 'openml']})
    (args.output / 'cpu-audit-smoke.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result['official_losses']))


if __name__ == '__main__':
    main()
