"""Prepare an evaluator artifact from actual AQuA noise on original train rows.

Run in the isolated upstream-compatible noise runtime. Instance-dependent noise
needs a pinned trained feature-model recipe and is deliberately not substituted.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from .datasets import load_aqua_dataset
from ._provenance import source_commit
from ._execution import worker_context
from ._artifact_contracts import seal_noise_artifact, validate_noise_recipe
from .noise import calibrated_class_matrix, inject_train_only, make_aqua_noise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--data-directory', type=Path, required=True)
    parser.add_argument('--aqua-checkout', type=Path, required=True)
    parser.add_argument('--mechanism', choices=['uniform', 'class_dependent', 'asymmetric'], required=True)
    parser.add_argument('--nominal-rate', type=float, choices=[.05, .15], required=True)
    parser.add_argument('--seed', type=int, choices=[42, 43, 44], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cpus', type=int, required=True)
    args = parser.parse_args()
    context = worker_context(args.cpus)
    data = load_aqua_dataset(args.dataset, args.data_directory)
    matrix = (calibrated_class_matrix(data.y_train, args.nominal_rate)
              if args.mechanism == 'class_dependent' else None)
    noise, source = make_aqua_noise(args.aqua_checkout, args.mechanism,
                                    n_classes=len(data.classes), nominal_rate=args.nominal_rate,
                                    transition_matrix=matrix)
    injected = inject_train_only(data.X_train, data.y_train, data.X_test, data.y_test,
                                  noise=noise, seed=args.seed, source_manifest=source)
    replay = inject_train_only(data.X_train, data.y_train, data.X_test, data.y_test,
                                noise=noise, seed=args.seed, source_manifest=source)
    if not injected.observed_labels.equals(replay.observed_labels):
        raise RuntimeError('Exact upstream noise failed deterministic replay.')
    encoded_manifest = json.dumps(data.manifest, sort_keys=True).encode()
    payload = {'dataset': args.dataset, 'row_ids': list(data.train_ids),
               'observed_labels': injected.observed_labels.tolist(),
               'data_manifest': data.manifest,
               'data_manifest_sha256': hashlib.sha256(encoded_manifest).hexdigest(),
               'noise_manifest': injected.manifest,
               'preparation_commit': source_commit(), 'execution_context': context,
               'scope': 'synthetic injection only; original labels retained by evaluator'}
    payload['integrity'] = seal_noise_artifact(payload, producer='prepare_noise', replay_verified=True)
    validate_noise_recipe(data, payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + '\n')
    print(json.dumps(injected.manifest, indent=2))


if __name__ == '__main__':
    main()
