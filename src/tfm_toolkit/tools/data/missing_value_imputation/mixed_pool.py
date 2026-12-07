"""Full Causilo/Kumo mixed audit with bounded, independently retained task runs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.metadata
import json
import math
import os
from pathlib import Path
from queue import Queue, Empty
import signal
import subprocess
import sys
from threading import Lock
import time

from .mixed_benchmark import PATTERNS
from .mixed_data import sha256
from .mixed_report import summarize
from .runtime import PACKAGES, operating_point

BACKENDS = ('causilo', 'kumo')
# Retain native and sanity results before potentially expensive toolkit work.
# Extensions is deliberately absent until accepted-provider access is verified.
METHODS = ('native', 'median_mode', 'hyperimpute', 'toolkit')


def child_command(args, backend, task_id, cores):
    output = args.output / backend / 'tasks' / str(task_id)
    command = [sys.executable, str(Path(__file__).with_name('numeric_worker.py')),
               '--cpu-cores', ','.join(map(str, cores)), '--track', 'mixed', '--',
               '--backend', backend, '--device', 'cuda', '--task-id', str(task_id),
               '--data-root', str(args.data_root), '--output', str(output),
               '--repeats', str(args.repeats), '--methods', *METHODS]
    if backend == 'causilo':
        command += ['--checkpoint-root', str(args.checkpoint_root)]
    return command, output


def merge_backend(root, backend, executions, task_ids):
    """Bind child operating points; account for failures without inventing results."""
    fixed = ('git_commit', 'backend', 'device', 'categorical_vocabulary_policy',
             'base_seed', 'operating_point', 'expected_tasks', 'expected_masks',
             'source_manifest_sha256', 'preparation_sha256', 'requested_patterns',
             'requested_methods', 'repeats', 'versions')
    plan = json.loads((root/'plan.json').read_text())
    reference = plan['runtime_templates'][backend]
    rows = []
    validation = []
    hardware = {}
    for task_id in task_ids:
        folder = root / backend / 'tasks' / str(task_id)
        execution = executions.get((backend, task_id), dict(status='not_started'))
        run_path = folder / 'run.json'
        source_rows = []
        valid = False
        if run_path.exists():
            run = json.loads(run_path.read_text())
            if run.get('requested_task_ids') != [task_id]:
                raise ValueError('Mixed child task selection differs from its planned task')
            if any(run.get(key) != plan[key] for key in
                   ('git_commit','source_manifest_sha256','preparation_sha256','repeats')):
                raise ValueError('Mixed child identity differs from the submitted plan')
            if run['backend'] != backend or run['requested_methods'] != list(METHODS) or run['requested_patterns'] != list(PATTERNS):
                raise ValueError('Mixed child backend/method/pattern selection differs')
            if any(run.get(key) != reference.get(key) for key in fixed):
                raise ValueError('Mixed child runs have inconsistent source, inputs or operating points')
            hardware[str(task_id)] = run.get('hardware')
            record_path = folder / 'records.jsonl'
            if record_path.exists():
                lines = record_path.read_text().splitlines(keepends=True)
                for index, line in enumerate(lines):
                    try:
                        source_rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        if execution.get('returncode') == 0 or index != len(lines)-1 or line.endswith('\n'):
                            raise ValueError('Malformed mixed child record')
                        # A terminally interrupted final write is not a completed record.
            path = folder / 'provenance-validation.json'
            valid = bool(path.exists() and json.loads(path.read_text()).get('status') == 'ok')
        seen = set()
        for row in source_rows:
            key = (row['task_id'], row['pattern'], row['method'])
            if (key[0] != task_id or key[1] not in PATTERNS or key[2] not in METHODS
                    or key in seen or row.get('backend') not in (None, backend)):
                raise ValueError('Duplicate or out-of-plan mixed child record')
            seen.add(key)
            row.update(source_run=str(folder.relative_to(root)), source_provenance_validated=valid,
                       hardware_uuid=(hardware.get(str(task_id)) or {}).get('uuid'))
            rows.append(row)
        for pattern in PATTERNS:
            for method in METHODS:
                if (task_id, pattern, method) not in seen:
                    rows.append(dict(task_id=task_id, pattern=pattern, method=method, backend=backend,
                        status=execution['status'] if execution['status'] != 'completed' else 'failed',
                        reconstruction_status='not_run', downstream_status='not_run',
                        error='No completed method record retained; see task execution journal',
                        source_run=str(folder.relative_to(root)), source_provenance_validated=False))
        validation.append(dict(task_id=task_id, status='ok' if valid else 'missing_or_failed'))
    source = Path(__file__).with_name('tabarena_manifest.json')
    expected = {e['task_id'] for e in json.loads(source.read_text())['tasks'] if e['eligible']}
    run = dict(reference, requested_task_ids=task_ids, pilot=set(task_ids) != expected,
               hardware=dict(per_task=hardware), orchestration='one_backend_task_per_child')
    directory = root / backend
    (directory / 'run.json').write_text(json.dumps(run, indent=2)+'\n')
    (directory / 'records.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    all_valid = all(row['status'] == 'ok' for row in validation)
    (directory / 'provenance-validation.json').write_text(json.dumps(
        dict(status='ok' if all_valid else 'incomplete', children=validation), indent=2)+'\n')
    report = summarize(run, rows, provenance_validated=all_valid)
    (root / (backend+'-report.json')).write_text(json.dumps(report, indent=2)+'\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('data-root', 'checkpoint-root', 'output'):
        parser.add_argument('--'+flag, type=Path, required=True)
    parser.add_argument('--shards', type=int, choices=range(1,9), default=8)
    parser.add_argument('--repeats', type=int, default=20)
    parser.add_argument('--task-timeout', type=int, default=7200)
    parser.add_argument('--pilot-task-id',type=int,action='append',help='Explicit orchestration smoke subset; never full coverage')
    parser.add_argument('--deadline-unix',type=float,required=True,
                        help='Outer application deadline; reserve 180 seconds for aggregation')
    args = parser.parse_args()
    if args.repeats < 20 or not 60 <= args.task_timeout <= 7200:
        parser.error('Full audit requires at least 20 warm repeats and a 60..7200 second task deadline')
    if not math.isfinite(args.deadline_unix) or args.deadline_unix > time.time()+21600:
        parser.error('Application deadline must be finite and at most six hours ahead')
    import torch
    if torch.cuda.device_count() != args.shards:
        parser.error('Require one visible GPU per worker')
    devices = os.getenv('CUDA_VISIBLE_DEVICES')
    devices = devices.split(',') if devices else [str(i) for i in range(args.shards)]
    if len(devices) != args.shards or len(set(devices)) != args.shards:
        parser.error('Require distinct GPU device bindings')
    allowed = sorted(os.sched_getaffinity(0))
    if len(allowed) < 4*args.shards:
        parser.error('Require four distinct allocated CPU IDs per worker')
    cores = [allowed[4*rank:4*rank+4] for rank in range(args.shards)]
    source = Path(__file__).with_name('tabarena_manifest.json')
    tasks = [e['task_id'] for e in json.loads(source.read_text())['tasks'] if e['eligible']]
    preparation = json.loads((args.data_root/'prepared.json').read_text())
    if (preparation['source_manifest_sha256'] != sha256(source) or preparation['pilot']
            or len(preparation['records']) != len(tasks)
            or {r['task_id'] for r in preparation['records'] if r['status']=='ok'} != set(tasks)):
        parser.error('Require the complete verified pinned input preparation')
    if args.pilot_task_id:
        if len(set(args.pilot_task_id))!=len(args.pilot_task_id) or set(args.pilot_task_id)-set(tasks):
            parser.error('Pilot task IDs must be distinct and eligible')
        tasks=[task for task in tasks if task in args.pilot_task_id]
    # Schedule the large tasks first so they cannot be stranded behind small ones.
    sizes = {}
    import pyarrow.parquet as parquet
    for task in tasks:
        metadata = json.loads((args.data_root/str(task)/'metadata.json').read_text())
        # Columns dominate the one-target-per-column workflow.
        sizes[task] = metadata['train_rows'] * len(parquet.read_schema(args.data_root/str(task)/'X_train.parquet').names)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'logs').mkdir()
    revision = os.getenv('TFM_TOOLKIT_COMMIT') or subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    templates = {backend:dict(git_commit=revision,backend=backend,device='cuda',
        categorical_vocabulary_policy='observed_masked_training_only',base_seed=42,
        operating_point=operating_point(backend),expected_tasks=34,expected_masks=102,
        source_manifest_sha256=sha256(source),preparation_sha256=sha256(args.data_root/'prepared.json'),
        requested_patterns=list(PATTERNS),requested_methods=list(METHODS),repeats=args.repeats,
        versions={package:importlib.metadata.version(package) for package in
                  ['numpy','pandas','scipy','scikit-learn','openml','autogluon.core','pyarrow']+PACKAGES[backend]}) for backend in BACKENDS}
    plan = dict(git_commit=revision,backends=list(BACKENDS), task_ids=tasks, expected_masks_per_backend=102,
                source_manifest_sha256=sha256(source), preparation_sha256=sha256(args.data_root/'prepared.json'),
                methods=list(METHODS), patterns=list(PATTERNS), repeats=args.repeats,
                task_timeout_seconds=args.task_timeout, cpu_core_sets=cores, visible_devices=devices,
                application_deadline_unix=args.deadline_unix,model_deadline_unix=args.deadline_unix-180,
                aggregation_reserve_seconds=180,runtime_templates=templates,
                extensions_status='blocked_pending_accepted_provider_access',
                pilot=bool(args.pilot_task_id),
                row_feature_mask_repeat_reductions=False, full_success_criterion_verified=False)
    (args.output/'plan.json').write_text(json.dumps(plan, indent=2)+'\n')
    queue = Queue()
    for task in sorted(tasks, key=lambda task:sizes[task], reverse=True):
        for backend in BACKENDS:
            queue.put((backend, task))
    executions = {}
    lock = Lock()
    active = {}
    stopping = False
    model_deadline = args.deadline_unix-180
    def save_journal():
        path=args.output/'execution.json'
        temporary=path.with_suffix('.tmp')
        temporary.write_text(json.dumps(list(executions.values()),indent=2)+'\n')
        temporary.replace(path)
    def terminate_group(process):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    def stop(signum, frame):
        nonlocal stopping
        stopping = True
        for process in list(active.values()):
            terminate_group(process)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    def worker(rank):
        while not stopping and time.time() < model_deadline:
            try:
                backend, task = queue.get_nowait()
            except Empty:
                break
            command, output = child_command(args, backend, task, cores[rank])
            output.parent.mkdir(parents=True, exist_ok=True)
            row = dict(backend=backend, task_id=task, worker=rank, device=devices[rank],
                       command=command, status='running', task_timeout_seconds=args.task_timeout)
            start = time.monotonic()
            log = args.output/'logs'/f'{backend}-{task}.log'
            with lock:
                executions[backend, task] = dict(row)
                save_journal()
            try:
                environment = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[rank], OMP_NUM_THREADS='4',
                                   MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
                with log.open('w') as stream:
                    process = subprocess.Popen(command, env=environment, stdout=stream,
                                               stderr=subprocess.STDOUT, start_new_session=True)
                    active[rank] = process
                    if stopping:
                        terminate_group(process)
                    try:
                        remaining=max(0.,model_deadline-time.time())
                        code = process.wait(timeout=min(args.task_timeout,remaining))
                        row.update(returncode=code, status='completed' if code==0 else 'failed')
                    except subprocess.TimeoutExpired:
                        terminate_group(process)
                        row.update(returncode=process.wait(), status='timed_out',
                                   timeout_scope='application' if remaining<args.task_timeout else 'task')
                    finally:
                        active.pop(rank, None)
            except Exception as error:
                row.update(status='failed', error_type=type(error).__name__, error=str(error))
            row['wall_seconds'] = time.monotonic()-start
            with lock:
                executions[backend, task] = dict(row)
                save_journal()
    with ThreadPoolExecutor(max_workers=args.shards) as executor:
        futures = [executor.submit(worker, rank) for rank in range(args.shards)]
        for future in futures:
            future.result()
    reports=[]
    for backend in BACKENDS:
        try:
            reports.append(merge_backend(args.output,backend,executions,tasks))
        except Exception as error:
            (args.output/(backend+'-report-error.json')).write_text(json.dumps(dict(
                backend=backend,expected_masks=102,status='report_failed',error_type=type(error).__name__,
                error=str(error),full_success_criterion_verified=False),indent=2)+'\n')
            reports.append(None)
    requested_masks=len(tasks)*len(PATTERNS)
    return 0 if all(r and r['methods']['toolkit']['completed_reconstruction_masks']==requested_masks
                   and r['downstream_native_paired_masks']==requested_masks
                   and r['provenance_validated'] for r in reports) else 1


if __name__ == '__main__':
    raise SystemExit(main())
