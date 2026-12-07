"""Bounded, non-model observation of an actual single-node NUMS Pool worker.

No installs, datasets, provider imports, authentication or network calls. The
Pool scheduler reserves a full eight-GPU node; these application self-limits do
not reduce that allocation or cover environment preparation before execution.
"""
import argparse
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import re
import resource
import shutil
import signal
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-commit')
    args = parser.parse_args()
    if args.source_commit is not None and not re.fullmatch('[0-9a-f]{40}', args.source_commit):
        parser.error('Use the exact full Git SHA from the checked NUMS preview.')
    if platform.system() != 'Linux':
        raise RuntimeError('This observation is only for an allocated remote Linux Pool worker.')
    # Direct Python signal watchdog avoids assuming GNU timeout exists in the
    # registered image. A missing RESULT_DIR never falls back to another path.
    signal.alarm(120)
    resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
    result_dir = os.environ.get('RESULT_DIR')
    if not result_dir or not Path(result_dir).is_absolute() or not Path(result_dir).is_dir():
        raise RuntimeError('The actual persistent RESULT_DIR mount must exist.')
    before = sorted(os.sched_getaffinity(0))
    if not before:
        raise RuntimeError('Worker affinity is unavailable.')
    os.sched_setaffinity(0, before[:2])
    start = time.monotonic()
    keys = ('RESULT_DIR', 'ARTIFACT_DIR', 'NUMS_RESULT_DIR', 'NUMS_NODE_COUNT',
            'NUMS_NODE_RANK', 'NUMS_GPUS_PER_NODE', 'SLURM_JOB_ID', 'SLURM_JOB_NODELIST',
            'SLURMD_NODENAME', 'SLURM_CPUS_PER_TASK', 'CUDA_VISIBLE_DEVICES', 'NVIDIA_VISIBLE_DEVICES')
    packages = {}
    for package in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'torch', 'triton', 'causilo',
                    'structured-data-models', 'tabpfn', 'cleanlab', 'catboost', 'huggingface_hub'):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    kernel = {}
    for name in ('/proc/self/cgroup', '/sys/fs/cgroup/cpu.max', '/sys/fs/cgroup/memory.max',
                 '/sys/fs/cgroup/cpuset.cpus.effective'):
        path = Path(name)
        kernel[name] = path.read_text()[:4096].strip() if path.is_file() else None
    gpu = {'executable': shutil.which('nvidia-smi'), 'rows': [], 'error': None}
    if gpu['executable']:
        try:
            observed = subprocess.run([gpu['executable'], '--query-gpu=name,memory.total', '--format=csv,noheader'],
                                       capture_output=True, text=True, timeout=10)
            gpu.update(returncode=observed.returncode, rows=observed.stdout.strip().splitlines(),
                       error=observed.stderr[:2000] or None)
        except (subprocess.TimeoutExpired, OSError) as error:
            gpu['error'] = type(error).__name__
    report = {'scope': 'non-model Pool execution observation; no benchmark or adoption evidence',
              'declared_source_commit': args.source_commit,
              'probe_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'platform': platform.platform(), 'host': platform.node(), 'python': platform.python_version(),
              'cwd': os.getcwd(), 'uid': os.getuid(), 'environment_whitelist': {k: os.environ.get(k) for k in keys},
              'affinity_before_count': len(before), 'affinity_after': sorted(os.sched_getaffinity(0)),
              'application_limits': {'cpus': 2, 'address_space_bytes': 2 * 1024**3,
                                     'cpu_seconds': 30, 'wall_seconds': 120},
              'kernel_observations': kernel, 'package_versions_without_imports': packages,
              'nvidia_smi': gpu, 'elapsed_seconds': time.monotonic() - start,
              'goal_complete': False}
    temporary = Path(result_dir) / 'pool-probe.json.tmp'
    temporary.write_text(json.dumps(report, indent=2) + '\n')
    temporary.replace(Path(result_dir) / 'pool-probe.json')
    print(json.dumps({'probe_output': str(Path(result_dir) / 'pool-probe.json'),
                      'observed_gpu_rows': len(gpu['rows']), 'node_variables': {k: os.environ.get(k) for k in
                      ('NUMS_NODE_COUNT', 'NUMS_NODE_RANK', 'NUMS_GPUS_PER_NODE')}}))


if __name__ == '__main__':
    main()
