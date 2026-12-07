"""Bounded CPU conventional-reference cold sweep; no imputation proxies."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
from threading import Lock
import time


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pairing_differences(prepared, canonical):
    left={row['pair']:row['input_sha256'] for row in prepared['pairs']}
    right={row['pair']:row['input_sha256'] for row in canonical['pairs']}
    if len(left)!=len(prepared['pairs']) or len(right)!=len(canonical['pairs']):
        raise ValueError('Duplicate numeric preparation pairs')
    return [dict(pair=pair,file=name) for pair in sorted(left.keys()|right.keys())
            for name in ('missing.npy','true.npy') if left.get(pair,{}).get(name)!=right.get(pair,{}).get(name)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--python-reference',type=Path,required=True)
    parser.add_argument('--paired-preparation',type=Path,required=True,
                        help='Canonical frozen Pool preparation manifest; every array hash must match')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,choices=range(1,4),default=3)
    args=parser.parse_args()
    manifest_path=Path(__file__).with_name('missbench_manifest.json')
    manifest=json.loads(manifest_path.read_text())
    preparation=json.loads((args.data_root/'preparation.json').read_text())
    canonical=json.loads(args.paired_preparation.read_text())
    expected=[d['name']+'/'+p['code'] for d in manifest['datasets'] for p in manifest['patterns']]
    prepared={r['pair']:r for r in preparation['pairs']}
    if (preparation['manifest_sha256']!=digest(manifest_path) or preparation['source_revision']!=manifest['upstream_revision']
            or set(prepared)!=set(expected) or len(preparation['pairs'])!=462):
        raise ValueError('Reference inputs do not bind the full pinned matrix manifest')
    if canonical['manifest_sha256']!=preparation['manifest_sha256'] or canonical['source_revision']!=preparation['source_revision']:
        raise ValueError('Canonical paired preparation uses a different source/manifest')
    differences=pairing_differences(preparation,canonical)
    if differences:
        raise ValueError('Regenerated arrays differ from canonical paired inputs: '+json.dumps(differences))
    allowed=sorted(os.sched_getaffinity(0))
    if len(allowed)<2*args.workers:
        parser.error('Require two distinct CPU IDs per reference worker')
    cores=[allowed[rank*2:rank*2+2] for rank in range(args.workers)]
    os.sched_setaffinity(0,set(cpu for group in cores for cpu in group))
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'logs').mkdir();(args.output/'pairs').mkdir()
    results={};lock=Lock()
    def save():
        rows=[results[pair] for pair in expected if pair in results]
        report=dict(track='full_conventional_reference_cold_sweep',expected_pairs=462,
            evaluated_pairs=len(rows),completed_pairs=sum(r['status']=='ok' for r in rows),
            metric_scorable_pairs=sum(r['status']=='ok' and r.get('scorable',False) for r in rows),
            pairs_with_empty_mean_fallback=[r['pair'] for r in rows if r['status']=='ok' and not r.get('scorable',False)],
            completed_prediction_pairs=sum(r['status']=='ok' for r in rows),
            workers=args.workers,cpu_core_sets=cores,preparation_sha256=digest(args.data_root/'preparation.json'),
            canonical_preparation_sha256=digest(args.paired_preparation),all_462_array_pairs_identical=True,
            cold_only=True,warm_p95_seconds=None,warm_timing_verified=False,
            full_success_criterion_verified=False,records=rows,
            note='Conventional numeric quality reference. The separate fixed GPU comparator gate and warm timing remain distinct.')
        path=args.output/'execution-summary.json';temporary=path.with_suffix('.tmp')
        temporary.write_text(json.dumps(report,indent=2)+'\n');temporary.replace(path)
    def worker(rank):
        for pair in expected[rank::args.workers]:
            dataset,pattern=pair.split('/')
            output=args.output/'pairs'/dataset/pattern
            folder=args.data_root/'openml'/dataset/(pattern+'_0.4')
            hashes=prepared[pair]['input_sha256']
            command=[str(args.python_reference),str(Path(__file__).with_name('hyperimpute_numeric.py')),
                '--input-root',str(folder),'--output',str(output),'--pair',pair,
                '--cpu-cores',','.join(map(str,cores[rank])),
                '--missing-sha256',hashes['missing.npy'],'--truth-sha256',hashes['true.npy']]
            log=args.output/'logs'/(dataset+'-'+pattern+'.log')
            start=time.monotonic()
            row=dict(pair=pair,status='failed',worker=rank,log=log.name)
            environment=dict(os.environ,PYTHONHASHSEED='0',CUDA_VISIBLE_DEVICES='',
                             OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
            try:
                with log.open('w') as stream:
                    completed=subprocess.run(command,env=environment,stdout=stream,stderr=subprocess.STDOUT,timeout=660)
                row['returncode']=completed.returncode
                record_path=output/'records.jsonl'
                if record_path.exists():
                    saved=[json.loads(line) for line in record_path.read_text().splitlines()]
                    if len(saved)!=1 or saved[0]['pair']!=pair or saved[0]['input_sha256']!=hashes:
                        raise ValueError('Reference prediction record identity differs')
                    row.update(saved[0])
                if completed.returncode!=0 or row['status']!='ok':
                    row['status']='failed'
            except subprocess.TimeoutExpired:
                row.update(status='timed_out',wall_limit_seconds=660)
            except Exception as error:
                row.update(status='failed',error_type=type(error).__name__,error=str(error))
            row['wall_seconds']=time.monotonic()-start
            with lock:
                results[pair]=row;save()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(worker,rank) for rank in range(args.workers)]
        for future in futures:
            future.result()
    print(json.dumps(dict(completed_pairs=sum(r['status']=='ok' for r in results.values()),expected_pairs=462)))
    return 0 if len(results)==462 and all(r['status']=='ok' for r in results.values()) else 1


if __name__=='__main__':
    raise SystemExit(main())
