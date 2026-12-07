"""Run disjoint numeric dataset shards, keeping paired methods on each GPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

from .numeric_report import compare, load_run

METHODS = ('causilo', 'kumo', 'tabimpute', 'matrixformer_plus')


def worker_commands(args, rank, visible_device):
    """Construct serial subprocesses; one worker owns each physical GPU."""
    output = args.output
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=visible_device,
                       OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
    common = [sys.executable, '-m', 'tfm_toolkit.tools.data.missing_value_imputation.numeric_benchmark',
              '--data-root', str(args.data_root), '--device', 'cuda', '--repeats', str(args.repeats),
              '--shard-count', str(args.shards), '--shard-index', str(rank)]
    if getattr(args,'cpu_core_sets',None) is not None:
        common = [sys.executable,str(Path(__file__).with_name('numeric_worker.py')),
                  '--cpu-cores',','.join(map(str,args.cpu_core_sets[rank])),'--',*common[3:]]
    if args.pilot_pairs:
        common += ['--pilot-pairs',str(args.pilot_pairs)]
    commands = []
    for method in METHODS:
        destination = output / method / f'shard-{rank}'
        command = common + ['--output', str(destination)]
        if method in ('causilo','kumo'):
            command += ['--backend', method]
            if method == 'causilo':
                command += ['--checkpoint-root', str(args.checkpoint_root)]
            source = args.original_source
        else:
            source = args.original_source if method == 'tabimpute' else args.plus_source
            checkpoint = args.bundle / 'tabimpute_001.ckpt' if method == 'tabimpute' else args.bundle
            command += ['--comparator',method,'--external-source',str(source),'--checkpoint',str(checkpoint)]
        env = dict(environment, PYTHONPATH=os.pathsep.join([str(source/'mcpfn'/'src'),
                     str(Path(__file__).resolve().parents[4])]))
        commands.append((method, command, env))
    return commands


def execute_worker(args, rank, device):
    records = []
    for method, command, environment in worker_commands(args, rank, device):
        log = args.output / 'logs' / f'{method}-shard-{rank}.log'
        with log.open('w') as stream:
            completed = subprocess.run(command, env=environment, stdout=stream, stderr=subprocess.STDOUT)
        record = dict(method=method, shard=rank, visible_device=device,
                      returncode=completed.returncode, command=command, log=str(log))
        records.append(record)
        (args.output/'logs'/f'worker-{rank}.json').write_text(json.dumps(records,indent=2)+'\n')
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('data-root','original-source','plus-source','bundle','checkpoint-root','output'):
        parser.add_argument('--'+flag, type=Path, required=True)
    parser.add_argument('--shards',type=int,choices=range(1,9),default=8)
    parser.add_argument('--repeats',type=int,default=20)
    parser.add_argument('--pilot-pairs',type=int)
    args = parser.parse_args()
    if args.repeats < 1 or (args.pilot_pairs is not None and args.pilot_pairs < 1):
        parser.error('Repeat and pilot counts must be positive')
    import torch
    available = torch.cuda.device_count()
    if available != args.shards:
        parser.error(f'Expected exactly {args.shards} visible GPUs, found {available}')
    devices = os.getenv('CUDA_VISIBLE_DEVICES')
    devices = devices.split(',') if devices else [str(i) for i in range(available)]
    if len(devices) != available or len(set(devices)) != available:
        parser.error('GPU visibility does not provide one distinct device per worker')
    if not hasattr(os,'sched_getaffinity'):
        parser.error('Pool workers require Linux CPU affinity support')
    cores=sorted(os.sched_getaffinity(0))
    if len(cores)<4*args.shards:
        parser.error('Allocation must provide four distinct CPU cores per device worker')
    args.cpu_core_sets=[cores[rank*4:rank*4+4] for rank in range(args.shards)]
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'logs').mkdir()
    with ThreadPoolExecutor(max_workers=args.shards) as pool:
        pending = [pool.submit(execute_worker,args,rank,devices[rank]) for rank in range(args.shards)]
        executions = [future.result() for future in pending]
    loaded = {method:load_run(args.output/method) for method in METHODS}
    reports = {}
    for backend in ('causilo','kumo'):
        try:
            report = compare(loaded[backend], [loaded['tabimpute'],loaded['matrixformer_plus']])
        except Exception as error:
            report = dict(status='report_failed',error_type=type(error).__name__,error=str(error))
        reports[backend] = report
        (args.output/f'{backend}-comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    summary = dict(track='full_numeric_pool' if args.pilot_pairs is None else 'numeric_pool_pilot',
                   dataset_shards=args.shards, threads_per_worker=4, cpu_core_sets=args.cpu_core_sets, executions=executions,
                   completed_pairs={k:v.get('matched_pairs',0) for k,v in reports.items()},
                   numeric_gates={k:v.get('numeric_gate_passed',False) for k,v in reports.items()},
                   full_success_criterion_verified=False)
    (args.output/'execution-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
    # Full coverage and adoption gates are distinct; a negative result remains a
    # successful measurement. Missing coverage or failed commands are execution failures.
    coverage_ok = (all(v.get('full_coverage') for v in reports.values()) if args.pilot_pairs is None
                   else all(len(v['complete'])==v['run']['requested_pairs'] and v['provenance_validated']
                            for v in loaded.values()))
    return 0 if coverage_ok and all(
        r['returncode']==0 for worker in executions for r in worker) else 1


if __name__ == '__main__':
    raise SystemExit(main())
