"""Bounded committed-project Studio pilot on original Car Evaluation.

This executes real source acquisition, exact uniform noise, Causilo OOF,
Cleanlab, independent CatBoost OOF and equal-budget downstream correction.
SimiFeat and full adoption coverage remain separate required measurements.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import re
import subprocess
import sys
import time
import urllib.request

PIP_URL = ('https://files.pythonhosted.org/packages/07/25/'
           'ee8c38ae72d66b844ce8eb9711ba905dba21ca1a8a0c960057c41cd23337/'
           'pip-26.3-py3-none-any.whl')
PIP_SHA256 = 'f3b60b20ffaadd4415ed7957212a38ac63fa4c5fa375bd0f4a797777940fad13'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-commit', required=True, help='Exact commit from the committed NUMS execution plan.')
    args = parser.parse_args()
    if not re.fullmatch('[0-9a-f]{40}', args.source_commit):
        parser.error('Use the full source commit SHA from the plan.')
    required = ('SLURM_JOB_ID', 'SLURMD_NODENAME', 'SLURM_JOB_NODELIST', 'SLURM_CPUS_PER_TASK')
    print(json.dumps({'worker_variables_present': {key: bool(os.environ.get(key)) for key in required}}), flush=True)
    if sys.platform != 'linux' or not all(os.environ.get(key) for key in required):
        raise RuntimeError('Run this entry point on the actual allocated Linux Slurm worker.')
    cpus = int(os.environ['SLURM_CPUS_PER_TASK'])
    if not 1 <= cpus <= 13:
        raise RuntimeError('Studio pilot requires the approved shared CPU profile, at most 13 CPUs.')
    deadline = time.monotonic() + 890  # Reserve ten seconds for process-group cleanup.
    repo = Path(__file__).resolve().parents[5]
    result = Path(os.environ.get('NUMS_RESULT_DIR', os.environ.get('RESULT_DIR', '/results')))
    scratch = Path(os.environ.get('TMPDIR', '/tmp')) / ('label-error-pilot-' + os.environ['SLURM_JOB_ID'])
    result.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(cpus), MKL_NUM_THREADS=str(cpus),
               OPENBLAS_NUM_THREADS=str(cpus), PIP_CACHE_DIR=str(scratch / 'pip-cache'),
               HF_HOME=str(scratch / 'huggingface'), TFM_SOURCE_COMMIT=args.source_commit)
    wheel = scratch / 'pip.whl'
    body = urllib.request.urlopen(PIP_URL, timeout=60).read()
    if hashlib.sha256(body).hexdigest() != PIP_SHA256:
        raise RuntimeError('Bootstrap pip wheel SHA256 mismatch.')
    wheel.write_bytes(body)

    def run(command, **kwargs):
        check = kwargs.pop('check', True)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('The 15-minute pilot budget expired before the next stage.')
        process = subprocess.Popen(command, start_new_session=True, **kwargs)
        try:
            code = process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
            raise TimeoutError('The bounded pilot stage exceeded its remaining runtime.')
        if check and code:
            raise subprocess.CalledProcessError(code, command)
        return subprocess.CompletedProcess(command, code)

    def venv(name, requirements):
        directory = scratch / name
        run([sys.executable, '-m', 'venv', '--without-pip', str(directory)], check=True, env=env)
        python = directory / 'bin/python'
        install_env = dict(env, PYTHONPATH=str(wheel))
        run([str(python), '-m', 'pip', 'install', *requirements], check=True, env=install_env)
        return str(python)

    model_python = venv('models', ['causilo==1.5.1', 'torch==2.15.0', 'numpy==2.5.5', 'pandas==3.1.2',
                                   'scipy==1.18.1', 'scikit-learn==1.7.2', 'cleanlab==2.9.0',
                                   'catboost==1.2.8', 'openpyxl==3.1.5', 'safetensors==0.8.0',
                                   'huggingface_hub==2.6.0', 'psutil==7.2.2'])
    noise_python = venv('noise', ['numpy==1.26.4', 'pandas==2.2.3', 'scipy==1.11.4', 'scikit-learn==1.3.2'])
    env['PYTHONPATH'] = str(repo / 'src')
    source_root = result / 'sources'
    run([model_python, '-m', 'tfm_toolkit.tools.evaluation.label_error_detection.fetch_sources',
                    '--dataset', 'car_evaluation', '--cpus', str(cpus), '--output-root', str(source_root)],
                   check=True, cwd=repo, env=env)
    aqua = scratch / 'aqua'
    run(['git', 'clone', '--filter=blob:none', '--no-checkout', 'https://github.com/autonlab/aqua.git', str(aqua)], check=True, env=env)
    run(['git', '-C', str(aqua), 'checkout', '--detach', '84d3abd1c6e64b09057de854c4f908e733598457'], check=True, env=env)
    noise_artifact = result / 'car-uniform-15-seed42.json'
    run([noise_python, '-m', 'tfm_toolkit.tools.evaluation.label_error_detection.prepare_noise',
                    '--dataset', 'car_evaluation', '--data-directory', str(source_root / 'car_evaluation'),
                    '--aqua-checkout', str(aqua), '--mechanism', 'uniform', '--nominal-rate', '.15',
                    '--seed', '42', '--output', str(noise_artifact)], check=True, cwd=repo, env=env)
    run([model_python, '-m', 'tfm_toolkit.tools.evaluation.label_error_detection.run_cell',
                    '--dataset', 'car_evaluation', '--data-directory', str(source_root / 'car_evaluation'),
                    '--noise-artifact', str(noise_artifact), '--backend', 'causilo', '--device', 'cuda:0',
                    '--cpus', str(cpus), '--source-receipt', str(source_root / 'car_evaluation/receipt.json'),
                    '--output-directory', str(result / 'car-cell')], check=True, cwd=repo, env=env)
    for name, python in (('models', model_python), ('noise', noise_python)):
        freeze_env = dict(env, PYTHONPATH=str(wheel))
        with (result / (name + '-freeze.txt')).open('w') as output:
            run([python, '-m', 'pip', 'freeze'], stdout=output, check=True, env=freeze_env)
    print(json.dumps({'job_id': os.environ['SLURM_JOB_ID'], 'status': 'pilot_complete_not_adoption',
                      'result': str(result / 'car-cell/result.json')}), flush=True)


if __name__ == '__main__':
    main()
