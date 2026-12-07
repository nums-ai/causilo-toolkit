"""Plan or run every frozen ADBench case in an isolated remote allocation.

No data are downloaded unless --download-approved-data is explicitly supplied.
Run each case as a fresh bounded process, retaining failures and timeouts.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request

from .benchmark import MANIFEST, digest, provenance


def plan(routes):
    manifest = json.loads(MANIFEST.read_text())
    return [dict(route=route, dataset_path=entry['path'], source=entry['source'],
                 suite=entry['suite'], seed=seed, git_blob_sha1=entry['git_blob_sha1'])
            for route in routes for entry in manifest['files'] for seed in entry['seeds']]


def fetch_approved(entry, root):
    manifest = json.loads(MANIFEST.read_text())
    path = root / entry['dataset_path']
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        url = f'https://raw.githubusercontent.com/Minqi824/ADBench/{manifest["revision"]}/{entry["dataset_path"]}'
        temporary = path.with_suffix('.partial')
        with urllib.request.urlopen(url, timeout=60) as response, temporary.open('wb') as stream:
            while chunk := response.read(1024 * 1024):
                stream.write(chunk)
        temporary.replace(path)
    h = hashlib.sha1()
    h.update(b'blob ' + str(path.stat().st_size).encode() + b'\0')
    with path.open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            h.update(chunk)
    if h.hexdigest() != entry['git_blob_sha1']:
        raise ValueError(f'Pinned data hash mismatch: {path}')
    return path


def _signal_group(pid, signum):
    try:
        os.killpg(pid, signum)
    except ProcessLookupError:
        pass


def run_bounded(command, log_path, seconds, *, append=False):
    with log_path.open('a' if append else 'w') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        timed_out = False
        try:
            try:
                process.wait(timeout=seconds)
            except subprocess.TimeoutExpired:
                timed_out = True
                _signal_group(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            # A reaped leader does not prove that all workers exited. Clean the
            # isolated group on success, timeout, and parent interruption alike.
            _signal_group(process.pid, signal.SIGKILL)
            process.wait()
        return process.returncode, timed_out


def _shutdown(signum, frame):
    raise SystemExit(128+signum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--routes', nargs='+', required=True, choices=['pyod-knn','pyod-iforest',
        'causilo-residual','kumo-residual','tabpfn-residual','tabpfn-density'])
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--output-root', required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--download-approved-data', action='store_true')
    parser.add_argument('--seconds-per-case', type=int, default=600)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--train-cap', type=int)
    parser.add_argument('--max-targets', type=int)
    parser.add_argument('--checkpoint')
    parser.add_argument('--kumo-size', default='large', choices=['small','medium','large'])
    parser.add_argument('--permutations', type=int, default=10, choices=[1,3,10])
    parser.add_argument('--disable-reuse', action='store_true')
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if args.seconds_per_case < 1:
        parser.error('seconds-per-case must be positive')
    root = Path(args.output_root)
    root.mkdir(parents=True, exist_ok=True)
    cases = plan(args.routes)
    frozen = dict(manifest_sha256=digest(MANIFEST), config=vars(args), cases=cases)
    frozen_path = root/'plan.json'
    if frozen_path.exists():
        parser.error('Use a fresh output root; existing plans/results are never overwritten')
    frozen_path.write_text(json.dumps(frozen,indent=2,sort_keys=True)+'\n')
    print(f'{len(cases)} cases planned; execute={args.execute}', flush=True)
    if not args.execute:
        return
    signal.signal(signal.SIGTERM, _shutdown)
    for number, case in enumerate(cases):
        name = f'{number:04d}-{Path(case["dataset_path"]).stem}-{case["seed"]}-{case["route"]}'
        output, log = root/(name+'.json'), root/(name+'.log')
        command = [sys.executable, '-m', 'tfm_toolkit.tools.decision.tabular_outlier_detection.benchmark',
            '--data', str(Path(args.data_root)/case['dataset_path']), '--manifest-path', case['dataset_path'],
            '--route', case['route'], '--seed', str(case['seed']), '--device', args.device,
            '--output', str(output), '--repeats', str(args.repeats), '--kumo-size', args.kumo_size,
            '--permutations', str(args.permutations)]
        for key in ['train_cap','max_targets','checkpoint']:
            value = getattr(args,key)
            if value is not None:
                command.extend(['--'+key.replace('_','-'), str(value)])
        if args.disable_reuse:
            command.append('--disable-reuse')
        start = time.monotonic()
        timeout, error, returncode = False, None, None
        try:
            if args.download_approved_data:
                fetch_command = [sys.executable, '-c',
                    'import json,sys; from pathlib import Path; '
                    'from tfm_toolkit.tools.decision.tabular_outlier_detection.run_suite import fetch_approved; '
                    'fetch_approved(json.loads(sys.argv[1]),Path(sys.argv[2]))',
                    json.dumps(case),args.data_root]
                returncode, timeout = run_bounded(fetch_command,log,args.seconds_per_case)
                if returncode != 0 or timeout:
                    error = f'Data preparation failed; exit={returncode}, timeout={timeout}'
            remaining = args.seconds_per_case-(time.monotonic()-start)
            if error is None and remaining <= 0:
                timeout = True
                error = 'Data preparation exhausted the complete case budget'
            if error is None:
                returncode, timeout = run_bounded(command,log,remaining,append=args.download_approved_data)
            if not output.exists() and error is None:
                error = f'Process produced no outcome; exit={returncode}, timeout={timeout}'
        except Exception as failure:
            error = repr(failure)
        if error is not None or timeout:
            # Give failed/timeout cases the identical benchmark configuration
            # shape, so source-level coverage never silently loses a run.
            config = dict(route=case['route'], data=str(Path(args.data_root)/case['dataset_path']),
                manifest_path=case['dataset_path'], synthetic=False, output=str(output),
                seed=case['seed'], device=args.device, train_cap=args.train_cap,
                max_targets=args.max_targets, disable_reuse=args.disable_reuse,
                checkpoint=args.checkpoint, kumo_size=args.kumo_size,
                permutations=args.permutations, repeats=args.repeats, preflight=False)
            namespace = argparse.Namespace(**config)
            try:
                evidence = provenance(namespace)
            except Exception as failure:
                evidence = dict(config=config,manifest_sha256=digest(MANIFEST),
                                provenance_error=repr(failure))
            record = dict(status='timeout' if timeout else 'failed', source=case['source'],
                suite=case['suite'], dataset_path=case['dataset_path'], seed=case['seed'],
                error=error or f'Exceeded {args.seconds_per_case} seconds',
                provenance=evidence)
            output.write_text(json.dumps(record,indent=2,sort_keys=True)+'\n')
        print(json.dumps(dict(case=number+1,total=len(cases),output=str(output),
            returncode=returncode,timeout=timeout,elapsed=time.monotonic()-start)),flush=True)


if __name__ == '__main__':
    main()
