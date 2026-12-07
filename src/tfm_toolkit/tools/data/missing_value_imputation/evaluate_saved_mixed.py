"""CPU reevaluation of one saved mixed-audit task/mask; never refit a model."""
import argparse
import json
from pathlib import Path
import resource

if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
    resource.setrlimit(resource.RLIMIT_AS, (8 * 1024**3, 8 * 1024**3))

import numpy as np
import pandas as pd

from .masking import AuditMasker
from .mixed_benchmark import check_preserved, load_prepared_task, reconstruction, seed_for
from .mixed_data import sha256


def evaluate(data_root, run_root, task_id, pattern):
    from autogluon.core.data.label_cleaner import LabelCleaner
    from autogluon.core.metrics import get_metric
    source = Path(__file__).with_name('tabarena_manifest.json')
    entry = next(e for e in json.loads(source.read_text())['tasks'] if e['task_id'] == task_id and e['eligible'])
    X_train, X_test, y_train, y_test, metadata = load_prepared_task(data_root, entry, sha256(source))
    run = json.loads((run_root / 'run.json').read_text())
    directory = run_root / str(task_id) / pattern
    with np.load(directory / 'masks.npz', allow_pickle=False) as masks:
        saved_train, saved_test = masks['train'], masks['test']
    masker = AuditMasker(pattern).fit(X_train)
    train_mask = masker.mask(X_train, seed=seed_for(task_id, pattern, 'train'))
    test_mask = masker.mask(X_test, seed=seed_for(task_id, pattern, 'test'))
    np.testing.assert_array_equal(saved_train, train_mask.to_numpy())
    np.testing.assert_array_equal(saved_test, test_mask.to_numpy())
    records = [json.loads(line) for line in (run_root / 'records.jsonl').read_text().splitlines()]
    records = [r for r in records if r['task_id'] == task_id and r['pattern'] == pattern]
    if len({r['method'] for r in records}) != len(records):
        raise ValueError('Duplicate method evidence for this task-mask')
    cleaner = LabelCleaner.construct(problem_type=entry['problem_type'], y=y_train)
    target = cleaner.transform(y_test)
    scorer = get_metric(metric=entry['official_metric'], problem_type=entry['problem_type'])
    evaluated = {}
    for record in records:
        method = record['method']
        if record['status'] != 'ok':
            evaluated[method] = dict(status=record['status'], error=record.get('error'))
            continue
        if sha256(directory / 'masks.npz') != record['mask_sha256']:
            raise ValueError('Recorded mask file checksum differs')
        result = dict(status='ok', reconstruction=None)
        if method != 'native':
            train = pd.read_parquet(directory / method / 'completed_train.parquet')
            test = pd.read_parquet(directory / method / 'completed_test.parquet')
            check_preserved(X_train.mask(train_mask), train)
            check_preserved(X_test.mask(test_mask), test)
            score = reconstruction(X_test, test, test_mask, entry['categorical_predictors'])
            np.testing.assert_allclose(score['categorical_macro_f1'], record['reconstruction']['categorical_macro_f1'], rtol=0, atol=1e-12)
            if score['numeric'] is not None:
                np.testing.assert_allclose(score['numeric']['nrmse'], record['reconstruction']['numeric']['nrmse'], rtol=0, atol=1e-12)
            result.update(reconstruction=score, observed_preserved=True, supported_cells_filled=True)
        prediction = pd.read_parquet(directory / method / 'downstream_predictions.parquet')
        if not prediction.index.equals(X_test.index):
            raise ValueError('Saved downstream predictions changed row order')
        if entry['problem_type'] == 'regression':
            values = prediction['prediction'].to_numpy()
        else:
            order = [str(v) for v in cleaner.ordered_class_labels_transformed]
            values = prediction.reindex(columns=order).to_numpy()
            if entry['problem_type'] == 'binary':
                values = values[:, 1]
        if not np.isfinite(values).all():
            raise ValueError('Saved downstream predictions contain nonfinite values')
        loss = float(scorer.error(target.to_numpy(), values))
        np.testing.assert_allclose(loss, record['downstream_official_test_loss'], rtol=0, atol=1e-12)
        result.update(downstream_official_test_loss=loss, imputation_warm_seconds=record.get('warm_seconds'))
        evaluated[method] = result
    toolkit, native, median = [evaluated.get(key) for key in ['toolkit', 'native', 'median_mode']]
    comparison = {}
    if toolkit and native and toolkit['status'] == native['status'] == 'ok':
        actual, baseline = toolkit['downstream_official_test_loss'], native['downstream_official_test_loss']
        comparison.update(downstream_relative_loss_change=(actual / baseline - 1) if baseline else None,
                          downstream_within_one_percent=actual <= 1.01 * baseline)
    if toolkit and median and toolkit['status'] == median['status'] == 'ok':
        comparison['macro_f1_delta_vs_median_mode'] = (toolkit['reconstruction']['categorical_macro_f1'] -
                                                     median['reconstruction']['categorical_macro_f1'])
    return dict(track='saved_mixed_pilot_reevaluation', source_git_commit=run['git_commit'],
                job_id=run['job_id'], backend=run['backend'], task_id=task_id, pattern=pattern,
                expected_masks=102, reevaluated_masks=1, methods=evaluated, comparison=comparison,
                full_success_criterion_verified=False,
                note='One pilot mask. Strongest pinned mixed comparators and full benchmark coverage are still required.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--task-id', type=int, required=True)
    parser.add_argument('--pattern', choices=['mcar10', 'mcar30', 'mar30'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.data_root, args.run_root, args.task_id, args.pattern)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result['comparison']))


if __name__ == '__main__':
    main()
