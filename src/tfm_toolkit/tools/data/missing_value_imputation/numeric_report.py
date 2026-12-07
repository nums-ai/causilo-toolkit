"""Compare numeric runs with matched inputs, sequence and physical GPU identity."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def _load_single(root):
    run = json.loads((root / 'run.json').read_text())
    rows = [json.loads(line) for line in (root / 'records.jsonl').read_text().splitlines()]
    for row in rows:
        row.setdefault('hardware_uuid', run.get('hardware', {}).get('uuid'))
    keys = [(r['pair'], r['repeat']) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate pair/repeat records')
    for row in rows:
        if row['status'] == 'ok' and (not np.isfinite(row['seconds']) or row['seconds'] <= 0
                                     or not np.isfinite(row['nrmse']) or row['nrmse'] < 0):
            raise ValueError('Nonfinite or invalid numeric metric/timing')
    good = {key: row for key, row in zip(keys, rows) if row['status'] == 'ok'
            and row.get('observed_preserved') and row.get('all_supported_filled')}
    pairs = {key[0] for key in good}
    complete = {pair for pair in pairs if all((pair, r) in good for r in range(run['repeats'] + 1))}
    scores = {pair: float(np.mean([good[pair, r]['nrmse'] for r in range(run['repeats'] + 1)]))
              for pair in complete}
    warm = [row['seconds'] for row in rows if row['pair'] in complete and row['phase'] == 'warm']
    summary_path = root / 'summary.json'
    validation = json.loads(summary_path.read_text()).get('provenance_validation', {}) if summary_path.exists() else {}
    return dict(run=run, rows=rows, keys=keys, good=good, complete=complete, scores=scores,
                provenance_validated=validation.get('status') in {'ok','not_cached'},
                warm_p95=float(np.quantile(warm, .95)) if warm else None)


def load_run(root):
    root = Path(root)
    if (root / 'run.json').exists():
        return _load_single(root)
    paths = sorted(root.glob('shard-*/run.json'))
    if not paths:
        raise ValueError('No numeric run or shard manifests found')
    parts = [_load_single(p.parent) for p in paths]
    parts.sort(key=lambda p:p['run']['shard_index'])
    reference = parts[0]['run']
    count = reference['shard_count']
    if len(parts) != count or [p['run']['shard_index'] for p in parts] != list(range(count)):
        raise ValueError('Numeric shard manifests are missing or duplicated')
    fixed = ['backend','manifest_sha256','repeats','seed','model_options','git_commit','shard_count']
    if any(any(p['run'][key] != reference[key] for key in fixed) for p in parts):
        raise ValueError('Numeric shards have inconsistent operating points')
    rows = [row for part in parts for row in part['rows']]
    keys = [key for part in parts for key in part['keys']]
    if len(set(keys)) != len(keys):
        raise ValueError('Numeric shards overlap')
    good = {key:row for part in parts for key,row in part['good'].items()}
    complete = set.union(*(p['complete'] for p in parts))
    scores = {key:value for part in parts for key,value in part['scores'].items()}
    warm = [row['seconds'] for row in rows if row['pair'] in complete and row['phase'] == 'warm']
    run = dict(reference, requested_pairs=sum(p['run']['requested_pairs'] for p in parts), pilot=any(p['run']['pilot'] for p in parts),
               hardware={'per_shard':[p['run'].get('hardware') for p in parts]})
    return dict(run=run,rows=rows,keys=keys,good=good,complete=complete,scores=scores,
                provenance_validated=all(p['provenance_validated'] for p in parts),
                warm_p95=float(np.quantile(warm,.95)) if warm else None)


def dataset_means(scores, pairs):
    grouped = {}
    for pair in sorted(pairs):
        grouped.setdefault(pair.split('/')[0], []).append(scores[pair])
    return {key: float(np.mean(values)) for key, values in grouped.items()}


def relative_change(value, baseline):
    return value / baseline - 1 if baseline > 0 else (0. if value == 0 else None)


def compare(toolkit, comparators, *, resamples=2000):
    if {c['run']['backend'] for c in comparators} != {'tabimpute', 'matrixformer_plus'} or len(comparators) != 2:
        raise ValueError('Both distinct fixed numeric comparators are required')
    runs = [toolkit, *comparators]
    manifest_path = Path(__file__).with_name('missbench_manifest.json')
    manifest = json.loads(manifest_path.read_text())
    expected = {d['name'] + '/' + p['code'] for d in manifest['datasets'] for p in manifest['patterns']}
    common = set.intersection(*(r['complete'] for r in runs))
    matched_inputs = all(
        len({json.dumps(r['good'][pair, repeat]['input_sha256'], sort_keys=True) for r in runs}) == 1
        for pair in common for repeat in range(min(r['run']['repeats'] for r in runs) + 1))
    if not matched_inputs:
        raise ValueError('Numeric runs have different input/mask hashes')
    identities = [[r['good'][pair,repeat].get('hardware_uuid', r['run'].get('hardware',{}).get('uuid'))
                   for r in runs] for pair in common
                  for repeat in range(min(r['run']['repeats'] for r in runs)+1)]
    same_gpu = bool(identities and all(ids[0] and len(set(ids)) == 1 for ids in identities))
    same_sequence = all(r['keys'] == toolkit['keys'] for r in comparators)
    expected_manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    same_manifest = all(r['run']['manifest_sha256'] == expected_manifest_hash for r in runs)
    provenance_validated = all(r.get('provenance_validated',False) for r in runs)
    full = all(r['complete'] == expected and not r['run']['pilot'] for r in runs) and same_manifest
    enough_warm = all(r['run']['repeats'] >= 20 for r in runs)
    results = {}
    for item in runs:
        cold_first = {}
        for row in item['rows']:
            if row.get('phase')=='cold_sweep' and row.get('status')=='ok' and row.get('seconds') is not None:
                device=row.get('hardware_uuid') or item['run'].get('hardware',{}).get('uuid') or item['run'].get('device','unknown')
                cold_first.setdefault(device,row['seconds'])
        peaks=[row['peak_cuda_allocated_bytes'] for row in item['rows'] if row.get('peak_cuda_allocated_bytes') is not None]
        means = dataset_means(item['scores'], common)
        by_pattern = {}
        for pair in sorted(common):
            by_pattern.setdefault(pair.split('/')[1], []).append(item['scores'][pair])
        results[item['run']['backend']] = dict(
            operating_point=item['run'].get('model_options'),
            cold_first_call_seconds_by_device=cold_first,
            peak_cuda_allocated_bytes=max(peaks) if peaks else None,
            matrix_dimensions={row['pair']:row['shape'] for row in item['rows'] if row.get('shape') is not None},
            completed_pairs=len(item['complete']), matched_pairs=len(common),
            metric_scorable_pairs=sum(all(item['good'][pair,r].get('scorable',False)
                for r in range(item['run']['repeats']+1)) for pair in item['complete']),
            pairs_with_empty_mean_fallback=sorted(pair for pair in item['complete'] if any(
                not item['good'][pair,r].get('scorable',False) for r in range(item['run']['repeats']+1))),
            dataset_mean_nrmse=float(np.mean(list(means.values()))) if means else None,
            by_dataset=means,
            by_pattern={k:float(np.mean(v)) for k,v in by_pattern.items()},
            warm_p95_seconds=item['warm_p95'],
            failed_records=len(item['rows'])-len(item['good']),
            unscorable_records=sum(row.get('status')=='ok' and not row.get('scorable',False) for row in item['rows']))
    available = [c for c in comparators if results[c['run']['backend']]['dataset_mean_nrmse'] is not None]
    quality_delta = latency_delta = strongest = fastest = None
    confidence = None
    if available:
        strongest = min(available, key=lambda c: results[c['run']['backend']]['dataset_mean_nrmse'])['run']['backend']
        best = results[strongest]['dataset_mean_nrmse']
        quality_delta = relative_change(results[toolkit['run']['backend']]['dataset_mean_nrmse'], best)
        qualifying = [c for c in available if results[c['run']['backend']]['dataset_mean_nrmse'] <= best*1.02]
        fastest = min(qualifying, key=lambda c: results[c['run']['backend']]['warm_p95_seconds'])['run']['backend']
        latency_delta = relative_change(toolkit['warm_p95'], results[fastest]['warm_p95_seconds'])
        names = sorted(results[strongest]['by_dataset'])
        if len(names) >= 2:
            reference = np.array([results[strongest]['by_dataset'][n] for n in names])
            candidate = np.array([results[toolkit['run']['backend']]['by_dataset'][n] for n in names])
            indices = np.random.default_rng(0).integers(0, len(names), (resamples, len(names)))
            denominators = reference[indices].mean(axis=1)
            ratios = np.divide(candidate[indices].mean(axis=1), denominators,
                               out=np.full(resamples, np.nan), where=denominators > 0) - 1
            ratios = ratios[np.isfinite(ratios)]
            confidence = dict(unit='dataset_paired', seed=0, resamples=resamples,
                              relative_nrmse_change_95_interval=np.quantile(ratios,[.025,.975]).tolist() if len(ratios) else None)
    verified_quality = bool(full and provenance_validated and quality_delta is not None and quality_delta <= .02)
    verified_latency = bool(verified_quality and same_gpu and same_sequence and enough_warm
                            and latency_delta is not None and latency_delta <= -.30)
    return dict(expected_pairs=len(expected), matched_pairs=len(common), full_coverage=full,
                provenance_validated=provenance_validated,
                same_physical_gpu=same_gpu, same_matrix_sequence=same_sequence,
                at_least_20_warm_sweeps=enough_warm, methods=results,
                strongest_fixed_numeric_comparator=strongest, fastest_quality_qualified_comparator=fastest,
                diagnostic_relative_nrmse_change=quality_delta,
                diagnostic_relative_warm_p95_change=latency_delta, paired_uncertainty=confidence,
                verified_quality_target=verified_quality, verified_latency_target=verified_latency,
                numeric_gate_passed=verified_quality and verified_latency,
                full_success_criterion_verified=False,
                note='Numeric gate only. Uses the pinned empty-mean-zero convention and reports unscorable columns separately without dropping completed pairs. All-backend and mixed-type criteria require separate evidence. Partial deltas are diagnostic.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--toolkit', type=Path, required=True)
    parser.add_argument('--tabimpute', type=Path, required=True)
    parser.add_argument('--matrixformer-plus', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = compare(load_run(args.toolkit), [load_run(args.tabimpute), load_run(args.matrixformer_plus)])
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
