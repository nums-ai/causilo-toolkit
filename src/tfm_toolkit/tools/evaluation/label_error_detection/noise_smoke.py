"""Small actual-upstream noise contracts, not dataset/model-quality evidence."""
import argparse
import json
import hashlib
from importlib.metadata import version
import platform
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from .noise import inject_train_only, make_aqua_noise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aqua-checkout', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    X = pd.DataFrame({'a': np.arange(120), 'b': np.arange(120) % 7})
    y = pd.Series(np.arange(120) % 3)
    Xt = pd.DataFrame({'a': np.arange(120, 150), 'b': np.arange(120, 150) % 7})
    yt = pd.Series(np.arange(30) % 3)
    runs = []
    for mechanism in ('uniform', 'asymmetric'):
        for rate in (.05, .15):
            for seed in (42, 43, 44):
                noise, manifest = make_aqua_noise(args.aqua_checkout, mechanism,
                                                 n_classes=3, nominal_rate=rate)
                first = inject_train_only(X, y, Xt, yt, noise=noise, seed=seed, source_manifest=manifest)
                second = inject_train_only(X, y, Xt, yt, noise=noise, seed=seed, source_manifest=manifest)
                pd.testing.assert_series_equal(first.observed_labels, second.observed_labels)
                if mechanism == 'asymmetric':
                    assert int(first.planted_mask.sum()) == int(rate * len(y))
                runs.append(first.manifest)
    result = {'scope': 'generated-120-row exact upstream noise correctness only',
              'adoption_gate': 'not_evaluated', 'runs': runs,
              'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
              'versions': {p: version(p) for p in ['numpy', 'pandas', 'scipy', 'scikit-learn']},
              'python_version': platform.python_version(), 'device': 'cpu', 'job_id': None,
              'execution_mode': 'small CPU correctness fixture',
              'features_sha256': hashlib.sha256(X.to_csv(index=False).encode()).hexdigest(),
              'untouched_test_sha256': hashlib.sha256((Xt.to_csv(index=False) + yt.to_csv(index=False)).encode()).hexdigest(),
              'missing_mechanisms': ['class_dependent', 'instance_dependent']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(f'Passed replay/protection checks for {len(runs)} actual upstream noise configurations.')


if __name__ == '__main__':
    main()
