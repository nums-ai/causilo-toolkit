"""Worker context for raw Slurm and NUMS project containers.

NUMS project containers strip Slurm variables. Their documented node variables
are observed separately from the resource bounds declared by the checked plan;
final evidence must retain the authoritative NUMS scheduler receipt as well.
No reserved scheduler variables are fabricated or changed here.
"""
import os
from pathlib import Path
import platform
import re


def worker_context(cpus, *, request_id=None, memory_mib=None):
    if isinstance(cpus, bool) or not isinstance(cpus, int) or not 1 <= cpus <= 13:
        raise RuntimeError('Explicit cpus must be an integer in [1,13].')
    if platform.system() != 'Linux':
        raise RuntimeError('Require an allocated remote Linux worker, never the Mac control host.')
    job = os.environ.get('SLURM_JOB_ID', '')
    if re.fullmatch(r'\d+(?:_\d+)?', job):
        worker, nodes = os.environ.get('SLURMD_NODENAME'), os.environ.get('SLURM_JOB_NODELIST')
        allocated = os.environ.get('SLURM_CPUS_PER_TASK', '')
        if not nodes:
            raise RuntimeError('Require a Slurm worker context, not a submission shell.')
        evidence = {}
        if not worker:
            # Managed Studio strips SLURMD_NODENAME but exposes the actual
            # batch-step cgroup, node list, affinity and protected job scratch.
            group_file = Path('/proc/self/cgroup')
            group = group_file.read_text().strip() if group_file.is_file() else ''
            scratch = os.environ.get('TMPDIR', '')
            results = os.environ.get('NUMS_RESULT_DIR', '')
            scratch_pattern = r'/var/tmp/nums-studio/jobs/' + str(os.getuid()) + r'/[0-9a-f]{32}/tmp'
            affinity = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else 0
            if ('/studiojobs.slice/slurmstepd.scope/' not in group or '/step_batch/' not in group or
                    not re.fullmatch(scratch_pattern, scratch) or not Path(scratch).is_dir() or
                    results != '/results/output' or not Path(results).is_dir() or not 1 <= affinity <= cpus):
                raise RuntimeError('Managed batch worker context lacks cgroup, protected scratch or CPU affinity evidence.')
            evidence = {'worker_verification': 'observed managed Slurm batch cgroup and protected job scratch',
                        'observed_cgroup': group, 'observed_cpu_affinity': affinity}
        if not allocated.isdigit() or int(allocated) != cpus:
            raise RuntimeError('Explicit CPUs must equal allocated SLURM_CPUS_PER_TASK.')
        return {'scheduler_kind': 'slurm', 'job_id': job, 'cpus_per_task': cpus,
                'host': platform.node(), 'slurmd_node': worker, 'job_node_list': nodes, 'system': 'Linux', **evidence}
    names = ('NUMS_NODE_COUNT', 'NUMS_NODE_RANK', 'NUMS_GPUS_PER_NODE')
    values = [os.environ.get(name, '') for name in names]
    if not all(value.isdigit() for value in values):
        raise RuntimeError('Require actual Slurm worker fields or documented NUMS node variables; none may be spoofed.')
    count, rank, gpus = map(int, values)
    if count != 1 or rank != 0 or gpus not in (0, 1):
        raise RuntimeError('This Studio worker recipe requires a valid one-node CPU/one-GPU NUMS context.')
    request_id = request_id or os.environ.get('TFM_EXECUTION_REQUEST_ID')
    bound_cpus = os.environ.get('TFM_ALLOCATED_CPUS', str(cpus) if request_id else '')
    memory_mib = memory_mib if memory_mib is not None else os.environ.get('TFM_ALLOCATED_MEMORY_MIB', '')
    if (not isinstance(request_id, str) or not re.fullmatch('[0-9a-f]{32}', request_id) or
            not bound_cpus.isdigit() or int(bound_cpus) != cpus or
            not str(memory_mib).isdigit() or int(memory_mib) < 1):
        raise RuntimeError('Supply the exact request ID and CPU/memory bounds from the checked NUMS plan.')
    result_dir = os.environ.get('RESULT_DIR') or os.environ.get('NUMS_RESULT_DIR')
    if not result_dir or not Path(result_dir).is_absolute() or not Path(result_dir).is_dir():
        raise RuntimeError('NUMS persistent result mount must be supplied and exist on the worker.')
    return {'scheduler_kind': 'nums_project', 'job_id': None, 'request_id': request_id,
            'cpus_per_task': cpus, 'declared_memory_mib': int(memory_mib),
            'observed_node_count': count, 'observed_node_rank': rank, 'observed_gpus_per_node': gpus,
            'host': platform.node(), 'result_mount': result_dir, 'system': 'Linux',
            'resource_authority': 'checked NUMS preview; retain scheduler receipt for final verification'}
