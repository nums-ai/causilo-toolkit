"""Report mixed reconstruction and paired native-route loss without hiding gaps."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from .mixed_data import sha256
from .mixed_benchmark import PATTERNS

NAMED_COMPARATORS=('extensions','hyperimpute')
METHODS=('toolkit','extensions','hyperimpute','median_mode','native')


def task_mean(values):
    grouped={}
    for (task,pattern),value in values.items():
        grouped.setdefault(task,[]).append(value)
    return float(np.mean([np.mean(v) for v in grouped.values()])) if grouped else None


def relative_loss(candidate,native):
    if native>0:
        return candidate/native-1
    return 0. if candidate==native==0 else None


def summarize(run,rows,*,provenance_validated=False):
    source=Path(__file__).with_name('tabarena_manifest.json')
    manifest=json.loads(source.read_text())
    expected={(e['task_id'],pattern) for e in manifest['tasks'] if e['eligible'] for pattern in PATTERNS}
    indexed={}
    for row in rows:
        key=(row['task_id'],row['pattern'])
        if key not in expected or row['method'] not in METHODS:
            raise ValueError('Mixed record lies outside the frozen task/method manifest')
        if row.get('backend') not in (None,run['backend']):
            raise ValueError('Mixed records pool different backends')
        identifier=(*key,row['method'])
        if identifier in indexed:
            raise ValueError('Duplicate mixed task/mask/method record')
        indexed[identifier]=row
    methods={}
    for method in METHODS:
        selected={key[:2]:row for key,row in indexed.items() if key[2]==method}
        f1={};numeric={};loss={};reconstruction=set()
        for key,row in selected.items():
            if row.get('reconstruction_status')=='ok':
                if not row.get('observed_preserved') or not row.get('all_supported_filled'):
                    raise ValueError('Successful reconstruction lacks preservation/completion')
                reconstruction.add(key)
                metrics=row['reconstruction']
                value=metrics.get('categorical_macro_f1')
                if value is not None:
                    if not np.isfinite(value) or not 0<=value<=1:
                        raise ValueError('Invalid categorical macro-F1')
                    f1[key]=value
                number=metrics.get('numeric') or {}
                if number.get('scorable'):
                    value=number['nrmse']
                    if not np.isfinite(value) or value<0:
                        raise ValueError('Invalid mixed numeric NRMSE')
                    numeric[key]=value
            if row.get('downstream_status')=='ok':
                value=row['downstream_official_test_loss']
                if not np.isfinite(value) or value<0:
                    raise ValueError('Invalid official downstream test loss')
                loss[key]=value
        methods[method]=dict(rows=selected,f1=f1,numeric=numeric,loss=loss,reconstruction=reconstruction)
    toolkit=methods['toolkit']
    available=[name for name in NAMED_COMPARATORS if methods[name]['f1']]
    common=set(toolkit['f1'])
    for name in available:
        common&=methods[name]['f1'].keys()
    if not available:
        common=set()
    identities=['mask_sha256','train_split_sha256','test_split_sha256']
    for key in expected:
        relevant=[row for method in METHODS if (row:=methods[method]['rows'].get(key))
                  and (row.get('reconstruction_status')=='ok' or row.get('downstream_status')=='ok')]
        for field in identities:
            values={row.get(field) for row in relevant}
            if relevant and (None in values or len(values)!=1):
                raise ValueError('Compared mixed methods have different mask/split identities')
    strongest=max(available,key=lambda name:task_mean({k:methods[name]['f1'][k] for k in common})) if common else None
    f1_deltas={k:toolkit['f1'][k]-methods[strongest]['f1'][k] for k in common} if strongest else {}
    downstream_keys=toolkit['loss'].keys()&methods['native']['loss'].keys()
    loss_changes={k:relative_loss(toolkit['loss'][k],methods['native']['loss'][k]) for k in downstream_keys}
    finite_changes={k:v for k,v in loss_changes.items() if v is not None}
    pair_records=[]
    for key in sorted(expected):
        row=dict(task_id=key[0],pattern=key[1],categorical_f1_delta_vs_strongest=f1_deltas.get(key),
                 downstream_relative_loss_change=loss_changes.get(key),
                 downstream_within_one_percent=(loss_changes[key] is not None and loss_changes[key]<=.01) if key in loss_changes else None,
                 methods={})
        for method in METHODS:
            item=methods[method]
            record=item['rows'].get(key)
            row['methods'][method]=dict(status=record.get('status') if record else 'missing',
                reconstruction_status=record.get('reconstruction_status') if record else 'missing',
                downstream_status=record.get('downstream_status') if record else 'missing',
                categorical_macro_f1=item['f1'].get(key),numeric_nrmse=item['numeric'].get(key),
                official_test_loss=item['loss'].get(key),error=record.get('error') if record else None)
        pair_records.append(row)
    summaries={}
    for method,item in methods.items():
        summaries[method]=dict(expected_masks=len(expected),recorded_masks=len(item['rows']),
            completed_reconstruction_masks=len(item['reconstruction']),categorical_scorable_masks=len(item['f1']),
            numeric_scorable_masks=len(item['numeric']),completed_downstream_masks=len(item['loss']),
            categorical_macro_f1_dataset_mean=task_mean(item['f1']),numeric_nrmse_dataset_mean=task_mean(item['numeric']),
            status_counts=dict(Counter(row.get('status','missing') for row in item['rows'].values())))
    full_reconstruction=toolkit['reconstruction']==expected
    named_comparison_complete=bool(strongest and common==set(toolkit['f1']) and common)
    full_native_pairing=set(downstream_keys)==expected
    named_attempts_complete=all(set(methods[name]['rows'])==expected and all(
        row.get('status') in {'ok','unsupported'} for row in methods[name]['rows'].values())
        for name in NAMED_COMPARATORS)
    f1_aggregate=task_mean(f1_deltas)
    loss_aggregate=task_mean(finite_changes) if len(finite_changes)==len(loss_changes) else None
    every_f1=bool(f1_deltas and all(v>=.02 for v in f1_deltas.values()))
    every_loss=bool(loss_changes and all(v is not None and v<=.01 for v in loss_changes.values()))
    pinned=run['source_manifest_sha256']==sha256(source) and not run['pilot']
    pins=run.get('versions',{})
    named_pins=bool(strongest=='extensions' and pins.get('tabpfn-extensions')=='0.6.3' and pins.get('tabpfn')=='10.3.0')
    # Report both aggregate and per-mask interpretations. A conservative verified
    # gate requires both; no unstated choice can turn partial coverage into success.
    mixed_gate=bool(pinned and provenance_validated and named_pins and named_attempts_complete and full_reconstruction
        and named_comparison_complete and full_native_pairing and every_f1 and every_loss)
    return dict(backend=run['backend'],expected_masks=len(expected),methods=summaries,
        strongest_named_mixed_comparator=strongest,matched_categorical_masks=len(common),
        downstream_native_paired_masks=len(downstream_keys),full_toolkit_reconstruction=full_reconstruction,
        named_comparison_complete=named_comparison_complete,full_native_pairing=full_native_pairing,
        named_comparator_attempts_complete=named_attempts_complete,
        provenance_validated=provenance_validated,diagnostic_categorical_f1_delta_dataset_mean=f1_aggregate,
        diagnostic_relative_downstream_loss_change_dataset_mean=loss_aggregate,
        aggregate_categorical_target=(f1_aggregate is not None and f1_aggregate>=.02),
        aggregate_downstream_target=(loss_aggregate is not None and loss_aggregate<=.01),
        every_scorable_mask_categorical_target=every_f1,every_paired_mask_downstream_target=every_loss,
        mixed_gate_passed=mixed_gate,full_success_criterion_verified=False,pairs=pair_records,
        note='Per-backend mixed audit only. Median/mode is a sanity check, never a replacement for named comparators. Missing, failed and unsupported masks remain explicit. Aggregate and per-mask guards are both reported; full numeric/all-backend evidence remains separate.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    run=json.loads((args.run_root/'run.json').read_text())
    rows=[json.loads(line) for line in (args.run_root/'records.jsonl').read_text().splitlines()]
    path=args.run_root/'provenance-validation.json'
    validated=path.exists() and json.loads(path.read_text()).get('status')=='ok'
    report=summarize(run,rows,provenance_validated=validated)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('pairs','methods')},indent=2))


if __name__=='__main__':
    main()
