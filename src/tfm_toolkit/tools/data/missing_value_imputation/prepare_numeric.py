"""Prepare the pinned numeric matrices using a separate, unmodified runtime."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

from .numeric_benchmark import file_sha256


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,choices=range(1,9),default=8)
    args=parser.parse_args()
    args.source=args.source.resolve(); args.output=args.output.resolve()
    manifest_path=Path(__file__).with_name('missbench_manifest.json')
    manifest=json.loads(manifest_path.read_text())
    revision=subprocess.check_output(['git','-C',str(args.source),'rev-parse','HEAD'],text=True).strip()
    dirty=subprocess.check_output(['git','-C',str(args.source),'status','--porcelain','--untracked-files=no'],text=True)
    if revision!=manifest['upstream_revision'] or dirty:
        parser.error('The data generator requires its clean exact external source revision')
    benchmark=args.source/'mcpfn'/'benchmark'
    sys.path.insert(0,str(benchmark))
    from missbench.datasets import OPENML_DATASETS
    from missbench.patterns import PATTERNS
    expected={d['name']:d['openml_id'] for d in manifest['datasets']}
    if {name:value.did for name,value in OPENML_DATASETS.items()} != expected:
        raise ValueError('Upstream dataset IDs differ from the pinned toolkit manifest')
    if {key:value.code for key,value in PATTERNS.items()} != {p['key']:p['code'] for p in manifest['patterns']}:
        raise ValueError('Upstream masks differ from the pinned toolkit manifest')
    args.output.mkdir(parents=True,exist_ok=False)
    logs=args.output/'preparation-logs'; logs.mkdir()
    environment=dict(os.environ,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    cli=[sys.executable,str(benchmark/'run_benchmark.py'),'--data-dir',str(args.output)]
    names=list(expected)
    with (logs/'download.log').open('w') as stream:
        subprocess.run(cli+['download','--experiment','openml','--datasets',*names],env=environment,
                       stdout=stream,stderr=subprocess.STDOUT,check=True)
    def prepare(rank):
        selection=names[rank::args.workers]
        with (logs/f'masks-{rank}.log').open('w') as stream:
            subprocess.run(cli+['missingness','--experiment','openml','--datasets',*selection,
                                '--seed','0','--p','0.4','--repeats','1'],env=environment,
                           stdout=stream,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending=[pool.submit(prepare,rank) for rank in range(args.workers)]
        for future in pending:
            future.result()
    import openml
    datasets=[]
    for name,identifier in expected.items():
        dataset=openml.datasets.get_dataset(identifier,download_data=False)
        datasets.append(dict(name=name,openml_id=identifier,version=dataset.version,
            openml_name=dataset.name,license=dataset.licence,url=dataset.url,
            metadata_md5=dataset.md5_checksum,
            prepared_dataset_sha256=file_sha256(args.output/'openml'/name/'dataset.pkl')))
    pairs=[]
    for name in names:
        for pattern in manifest['patterns']:
            folder=args.output/'openml'/name/(pattern['code']+'_0.4')
            pairs.append(dict(pair=name+'/'+pattern['code'],input_sha256={
                file:file_sha256(folder/file) for file in ['missing.npy','true.npy']}))
    result=dict(source_revision=revision,manifest_sha256=file_sha256(manifest_path),
                seed=0,p=0.4,repeat=0,completed_pairs=len(pairs),expected_pairs=462,
                workers=args.workers,threads_per_worker=4,datasets=datasets,pairs=pairs,
                versions={p:importlib.metadata.version(p) for p in ['numpy','pandas','torch','openml']},
                source_file_sha256={p.relative_to(benchmark).as_posix():file_sha256(p)
                    for p in [benchmark/'run_benchmark.py',benchmark/'missbench'/'datasets.py',
                              benchmark/'missbench'/'patterns.py',benchmark/'missbench'/'experiment.py']},
                data_publication_policy='private_inputs_and_predictions; aggregate_metrics_and_provenance_only',
                source_terms='No project-level license in pinned source; external private research runtime, no vendoring or redistribution claim.')
    (args.output/'preparation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(completed_pairs=len(pairs),datasets=len(datasets))))


if __name__=='__main__':
    main()
