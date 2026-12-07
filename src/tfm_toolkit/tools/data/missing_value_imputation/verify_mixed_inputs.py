"""Verify all prepared official mixed inputs inside an isolated CPU allocation."""
import argparse
import json
from pathlib import Path

from .mixed_benchmark import load_prepared_task
from .mixed_data import sha256


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    source=Path(__file__).with_name('tabarena_manifest.json')
    manifest=json.loads(source.read_text())
    entries=[e for e in manifest['tasks'] if e['eligible']]
    records=[]
    for entry in entries:
        record=dict(task_id=entry['task_id'],dataset_id=entry['dataset_id'],status='failed')
        try:
            X_train,X_test,y_train,y_test,metadata=load_prepared_task(args.data_root,entry,sha256(source))
            record.update(status='ok',train_rows=len(X_train),test_rows=len(X_test),
                predictors=len(X_train.columns),categorical_predictors=len(entry['categorical_predictors']),
                train_native_missing_cells=int(X_train.isna().to_numpy().sum()),
                test_native_missing_cells=int(X_test.isna().to_numpy().sum()),
                dataset_version=metadata['dataset_version'],license=metadata['license'],
                train_split_sha256=metadata['train_split_sha256'],test_split_sha256=metadata['test_split_sha256'],
                metadata_sha256=sha256(args.data_root/str(entry['task_id'])/'metadata.json'),
                target_excluded=True,row_order_and_file_checksums_verified=True)
            del X_train,X_test,y_train,y_test
        except Exception as error:
            record.update(error_type=type(error).__name__,error=str(error))
        records.append(record)
        report=dict(source_manifest_sha256=sha256(source),eligible_tasks=len(entries),expected_masks=102,
                    verified_tasks=sum(r['status']=='ok' for r in records),records=records,
                    full_success_criterion_verified=False,
                    note='Official input verification only; no model predictions or adoption measurements.')
        args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(verified_tasks=report['verified_tasks'],eligible_tasks=len(entries))))
    return 0 if report['verified_tasks']==len(entries)==34 else 1


if __name__=='__main__':
    raise SystemExit(main())
