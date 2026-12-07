"""Standalone old-runtime HyperImpute numeric pilot; invoke by file path.

This file intentionally avoids importing the toolkit package so the reference's
older pandas environment can remain separate. No failure-to-zero fallback exists.
"""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import random
import resource
import time


def sha256(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            value.update(chunk)
    return value.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--cpu-cores',help='One or two CPU IDs within this allocation')
    parser.add_argument('--pair',default='EgyptianSkulls/MCAR')
    parser.add_argument('--missing-sha256',required=True)
    parser.add_argument('--truth-sha256',required=True)
    args=parser.parse_args()
    if os.getenv('PYTHONHASHSEED')!='0':
        parser.error('Set PYTHONHASHSEED=0 before starting this reference process')
    if not hasattr(os,'sched_getaffinity'):
        parser.error('This bounded CPU reference requires Linux affinity support')
    allowed=sorted(os.sched_getaffinity(0))
    try:
        bound=[int(v) for v in args.cpu_cores.split(',')] if args.cpu_cores else allowed[:2]
    except ValueError:
        parser.error('CPU IDs must be integers')
    if not 1<=len(bound)<=2 or len(set(bound))!=len(bound) or not set(bound)<=set(allowed):
        parser.error('Require one or two distinct CPU IDs in this allocation')
    os.sched_setaffinity(0,set(bound))
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[name]='2'
    os.environ['CUDA_VISIBLE_DEVICES']=''
    resource.setrlimit(resource.RLIMIT_CPU,(600,600))
    resource.setrlimit(resource.RLIMIT_AS,(16*1024**3,16*1024**3))
    # HyperImpute RF plugins use a host-wide cpu_count() to choose n_jobs.
    # This explicit process-local resource adapter changes parallelism only.
    host_cpu_count=os.cpu_count()
    multiprocessing.cpu_count=lambda:len(bound)
    import numpy as np
    import pandas as pd
    import torch
    import hyperimpute
    from hyperimpute.plugins.imputers import Imputers
    if importlib.metadata.version('hyperimpute')!='0.1.17':
        raise ValueError('HyperImpute reference requires exact version 0.1.17')
    assert not torch.cuda.is_available()
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    manifest_path=Path(__file__).with_name('missbench_manifest.json')
    manifest=json.loads(manifest_path.read_text())
    expected={d['name']+'/'+p['code'] for d in manifest['datasets'] for p in manifest['patterns']}
    if args.pair not in expected:
        parser.error('Numeric pair is outside the frozen manifest')
    missing_path=args.input_root/'missing.npy';truth_path=args.input_root/'true.npy'
    actual={'missing.npy':sha256(missing_path),'true.npy':sha256(truth_path)}
    if actual!={'missing.npy':args.missing_sha256,'true.npy':args.truth_sha256}:
        raise ValueError('Input/mask hashes differ from the paired foundation-model run')
    missing=np.load(missing_path,allow_pickle=False);truth=np.load(truth_path,allow_pickle=False)
    mask=np.isnan(missing)
    if missing.ndim!=2 or missing.shape!=truth.shape or not np.isfinite(truth).all() or not np.array_equal(missing[~mask],truth[~mask]):
        raise ValueError('Invalid paired numeric inputs')
    args.output.mkdir(parents=True,exist_ok=False)
    versions={p:importlib.metadata.version(p) for p in ['hyperimpute','numpy','pandas','scipy','scikit-learn','torch','optuna','pydantic','catboost','xgboost','lightgbm','miracle-imputation']}
    run=dict(track='numeric_hyperimpute_pilot',backend='hyperimpute',device='cpu',
        git_commit=os.environ['TFM_TOOLKIT_COMMIT'],job_id=os.getenv('SLURM_JOB_ID'),
        seed=0,repeats=0,pilot=True,expected_pairs=462,requested_pairs=1,
        manifest_sha256=sha256(manifest_path),versions=versions,
        resource_adapter=dict(host_cpu_count=host_cpu_count,cpu_affinity=bound,multiprocessing_cpu_count_cap=len(bound),
            intraop=2,interop=1,cpu_time_limit_seconds=600,address_space_limit_gib=16,requested_job_memory_gib=8),
        model_options=dict(random_state=0,default_search_unchanged=True,optimizer='simple',
            imputation_order=2,baseline_imputer=0,inner_iterations=40),
        upstream_reference_revision=manifest['upstream_revision'],
        observed_export_policy='restore_original_observed_cells')
    (args.output/'run.json').write_text(json.dumps(run,indent=2)+'\n')
    record=dict(pair=args.pair,repeat=0,phase='cold_sweep',status='running',input_sha256=actual,
                shape=list(truth.shape),masked_cells=int(mask.sum()))
    (args.output/'records.jsonl').write_text(json.dumps(record)+'\n')
    try:
        random.seed(0);np.random.seed(0);torch.manual_seed(0)
        start=time.perf_counter()
        prepared=missing.astype(np.float64,copy=True)
        empty_columns=np.isnan(prepared).all(axis=0)
        prepared[:,empty_columns]=0.
        empty_rows=np.isnan(prepared).all(axis=1)
        prepared[empty_rows]=np.nanmean(prepared,axis=0)
        plugin=Imputers().get('hyperimpute',random_state=0)
        raw=np.asarray(plugin.fit_transform(pd.DataFrame(prepared)))
        elapsed=time.perf_counter()-start
        if raw.shape!=truth.shape or not np.isfinite(raw).all():
            raise ValueError('HyperImpute did not return a finite complete matrix')
        values=raw.astype(np.float64,copy=True)
        raw_preserved=bool(np.array_equal(values[~mask],missing[~mask]))
        values[~mask]=missing[~mask]
        specification=importlib.util.spec_from_file_location('independent_numeric_metrics',Path(__file__).with_name('metrics.py'))
        metrics=importlib.util.module_from_spec(specification);specification.loader.exec_module(metrics)
        score=metrics.columnwise_nrmse(truth,values,mask)
        dataset,pattern=args.pair.split('/')
        directory=args.output/dataset/pattern;directory.mkdir(parents=True)
        np.save(directory/'prediction-0.npy',values,allow_pickle=False)
        np.save(directory/'raw-prediction-0.npy',raw,allow_pickle=False)
        def plain(value):
            if isinstance(value,dict): return {str(k):plain(v) for k,v in value.items()}
            if isinstance(value,(list,tuple)): return [plain(v) for v in value]
            if isinstance(value,np.ndarray): return value.tolist()
            if isinstance(value,np.generic): return value.item()
            if value is None or isinstance(value,(str,int,float,bool)): return value
            return repr(value)
        (args.output/'trace.json').write_text(json.dumps(plain(plugin.trace()),indent=2)+'\n')
        source=Path(hyperimpute.__file__).parent
        hashes=[(p.relative_to(source).as_posix(),sha256(p)) for p in sorted(source.rglob('*.py'))]
        record.update(status='ok',seconds=elapsed,raw_observed_preserved=raw_preserved,
            peak_process_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024,
            observed_preserved=True,all_supported_filled=True,
            source_tree_sha256=hashlib.sha256(json.dumps(hashes,separators=(',',':')).encode()).hexdigest(),
            empty_prior_columns=np.flatnonzero(empty_columns).tolist(),prefilled_empty_rows=int(empty_rows.sum()),**score)
    except Exception as error:
        record.update(status='failed',error_type=type(error).__name__,error=str(error))
    (args.output/'records.jsonl').write_text(json.dumps(record)+'\n')
    print(json.dumps(record,indent=2))
    return 0 if record['status']=='ok' else 1


if __name__=='__main__':
    raise SystemExit(main())
