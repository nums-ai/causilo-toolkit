"""Bounded committed-project Studio pilot on original Car Evaluation.

This executes real source acquisition, exact uniform noise, Causilo OOF,
Cleanlab, independent CatBoost OOF and equal-budget downstream correction.
SimiFeat and full adoption coverage remain separate required measurements.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import re
import shutil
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
    parser.add_argument('--request-id', required=True, help='NUMS project request ID, or a distinct execution trace ID for a raw Slurm batch.')
    parser.add_argument('--allocated-cpus', type=int, required=True)
    parser.add_argument('--allocated-memory-mib', type=int, required=True)
    parser.add_argument('--operation', choices=['car-cell', 'car-kumo', 'car-reference', 'car-noise-contracts', 'car-replay'], default='car-cell')
    parser.add_argument('--replay-directory', type=Path)
    args = parser.parse_args()
    if args.operation == 'car-replay' and (args.replay_directory is None or not args.replay_directory.is_dir()):
        parser.error('Car replay needs private retained input copies in --replay-directory.')
    reference_mode = args.operation in ('car-reference', 'car-noise-contracts')
    if not re.fullmatch('[0-9a-f]{40}', args.source_commit):
        parser.error('Use the full source commit SHA from the plan.')
    repo = Path(__file__).resolve().parents[5]
    spec = importlib.util.spec_from_file_location('tfm_execution_context', Path(__file__).with_name('_execution.py'))
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    cpus = args.allocated_cpus
    context = helper.worker_context(cpus, request_id=args.request_id, memory_mib=args.allocated_memory_mib)
    print(json.dumps({'execution_context': context}), flush=True)
    deadline = time.monotonic() + 890  # Reserve ten seconds for process-group cleanup.
    result = Path(os.environ.get('NUMS_RESULT_DIR', os.environ.get('RESULT_DIR', '/results')))
    scratch = Path(os.environ.get('TMPDIR', '/tmp')) / ('label-error-pilot-' + args.request_id)
    result.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(cpus), MKL_NUM_THREADS=str(cpus),
               OPENBLAS_NUM_THREADS=str(cpus), PIP_CACHE_DIR=str(scratch / 'pip-cache'),
               HF_HOME=str(scratch / 'huggingface'), TFM_SOURCE_COMMIT=args.source_commit, TFM_EXECUTION_REQUEST_ID=args.request_id,
               TFM_ALLOCATED_CPUS=str(cpus), TFM_ALLOCATED_MEMORY_MIB=str(args.allocated_memory_mib))
    if context['scheduler_kind'] == 'slurm':
        env.pop('TFM_EXECUTION_REQUEST_ID', None)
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

    model_python = None
    if not reference_mode:
        provider = 'structured-data-models==0.3.0' if args.operation == 'car-kumo' else 'causilo==1.5.1'
        model_python = venv('models', [provider, 'torch==2.15.0', 'numpy==2.5.5', 'pandas==3.1.2',
                                   'scipy==1.18.1', 'scikit-learn==1.7.2', 'cleanlab==2.9.0',
                                   'catboost==1.2.8', 'openpyxl==3.1.5', 'safetensors==0.8.0',
                                   'huggingface_hub==2.6.0', 'psutil==7.2.2'])
    noise_requirements = ['numpy==1.26.4', 'pandas==2.2.3', 'scipy==1.11.4', 'scikit-learn==1.3.2']
    if reference_mode:
        noise_requirements += ['torch==2.14.1', 'torchvision==0.29.2', 'pydicom==3.0.2',
                               'Pillow==13.0.0', 'PyYAML==6.0.4', 'tqdm==4.67.1']
    noise_python = venv('noise', noise_requirements)
    env['PYTHONPATH'] = str(repo / 'src')
    source_root = result / 'sources'
    run([model_python or noise_python, '-m', 'tfm_toolkit.tools.evaluation.label_error_detection.fetch_sources',
                    '--dataset', 'car_evaluation', '--cpus', str(cpus), '--output-root', str(source_root)],
                   check=True, cwd=repo, env=env)
    aqua = scratch / 'aqua'
    run(['git', 'clone', '--filter=blob:none', '--no-checkout', 'https://github.com/autonlab/aqua.git', str(aqua)], check=True, env=env)
    run(['git', '-C', str(aqua), 'checkout', '--detach', '84d3abd1c6e64b09057de854c4f908e733598457'], check=True, env=env)
    noise_artifact = result / 'car-uniform-15-seed42.json'
    run([noise_python, '-m', 'tfm_toolkit.tools.evaluation.label_error_detection.prepare_noise',
                    '--dataset', 'car_evaluation', '--data-directory', str(source_root / 'car_evaluation'),
                    '--aqua-checkout', str(aqua), '--mechanism', 'uniform', '--nominal-rate', '.15',
                    '--seed', '42', '--cpus', str(cpus), '--output', str(noise_artifact)], check=True, cwd=repo, env=env)
    if args.operation == 'car-replay':
        for name in ('backend-oof.json', 'catboost-oof.json', 'result.json'):
            destination = result / 'car-cell' / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(args.replay_directory / name, destination)
        run([model_python, '-m', 'tfm_toolkit.tools.evaluation.label_error_detection.replay_cell',
             '--data-directory', str(source_root / 'car_evaluation'),
             '--noise-artifact', str(args.replay_directory / 'noise.json'),
             '--simifeat-artifact', str(args.replay_directory / 'simifeat.json'),
             '--source-receipt', str(source_root / 'car_evaluation/receipt.json'),
             '--cell-directory', str(result / 'car-cell'), '--cpus', str(cpus)],
            check=True, cwd=repo, env=env)
    elif args.operation == 'car-noise-contracts':
        records = []
        for mechanism in ('class_dependent', 'instance_dependent'):
            for rate in (.05, .15):
                for seed in (42, 43, 44):
                    output = result / f'car-{mechanism}-{rate}-{seed}.json'
                    command = [noise_python, '-m', 'tfm_toolkit.tools.evaluation.label_error_detection.' +
                               ('aqua_reference' if mechanism == 'instance_dependent' else 'prepare_noise'),
                               '--dataset', 'car_evaluation', '--data-directory', str(source_root / 'car_evaluation'),
                               '--aqua-checkout', str(aqua), '--seed', str(seed), '--cpus', str(cpus),
                               '--nominal-rate', str(rate), '--output', str(output)]
                    command += (['--operation', 'instance_noise', '--device', 'cuda:0', '--time-limit-seconds', '180']
                                if mechanism == 'instance_dependent' else ['--mechanism', mechanism])
                    run(command, check=True, cwd=repo, env=env)
                    artifact = json.loads(output.read_text())
                    records.append({'artifact': output.name, 'sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
                                    'mechanism': mechanism, 'nominal_rate': rate, 'seed': seed,
                                    'realized_flip_rate': artifact['noise_manifest']['realized_flip_rate'],
                                    'planted_count': artifact['noise_manifest']['planted_count'],
                                    'integrity': artifact['integrity']})
        (result / 'noise-preparation-summary.json').write_text(json.dumps(
            {'scope': 'single-table upstream execution contracts only', 'records': records,
             'job_id': context['job_id'], 'git_commit': args.source_commit, 'goal_complete': False}, indent=2) + '\n')
    elif args.operation == 'car-reference':
        run([noise_python, '-m', 'tfm_toolkit.tools.evaluation.label_error_detection.aqua_reference',
             '--operation', 'simifeat', '--dataset', 'car_evaluation',
             '--data-directory', str(source_root / 'car_evaluation'), '--aqua-checkout', str(aqua),
             '--noise-artifact', str(noise_artifact), '--seed', '42', '--device', 'cuda:0',
             '--cpus', str(cpus), '--time-limit-seconds', '700',
             '--output', str(result / 'car-simifeat.json')], check=True, cwd=repo, env=env)
    else:
        if args.operation == 'car-kumo':
            run([model_python, '-m', 'tfm_toolkit.tools.evaluation.label_error_detection.prepare_kumo',
                 '--cpus', str(cpus), '--output', str(result / 'kumo-checkpoint-receipt.json')],
                check=True, cwd=repo, env=env)
            env['HF_HUB_OFFLINE'] = '1'
        run([model_python, '-m', 'tfm_toolkit.tools.evaluation.label_error_detection.run_cell',
                    '--dataset', 'car_evaluation', '--data-directory', str(source_root / 'car_evaluation'),
                    '--noise-artifact', str(noise_artifact), '--backend',
                    'kumo_tabular' if args.operation == 'car-kumo' else 'causilo', '--device', 'cuda:0',
                    '--cpus', str(cpus), '--source-receipt', str(source_root / 'car_evaluation/receipt.json'),
                    '--output-directory', str(result / 'car-cell')], check=True, cwd=repo, env=env)
    for name, python in (('models', model_python), ('noise', noise_python)):
        if python is None:
            continue
        freeze_env = dict(env, PYTHONPATH=str(wheel))
        with (result / (name + '-freeze.txt')).open('w') as output:
            run([python, '-m', 'pip', 'freeze'], stdout=output, check=True, env=freeze_env)
    artifact_name = {'car-reference': 'car-simifeat.json',
                     'car-noise-contracts': 'noise-preparation-summary.json'}.get(args.operation, 'car-cell/result.json')
    print(json.dumps({'job_id': context['job_id'], 'request_id': context.get('request_id'), 'execution_trace_id': args.request_id, 'status': 'pilot_complete_not_adoption',
                      'result': str(result / artifact_name)}), flush=True)


if __name__ == '__main__':
    main()
