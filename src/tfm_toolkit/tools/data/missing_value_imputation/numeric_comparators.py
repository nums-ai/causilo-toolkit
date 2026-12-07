"""Independent runtime bindings; upstream source must remain an external checkout.

No provider runtime is imported until an explicitly selected comparator is used.
"""
import hashlib
import json
from pathlib import Path
import random
import subprocess

import numpy as np
import pandas as pd

SOURCE_REVISIONS = {
    'tabimpute': 'd5039363df436b947ba8e4631bbd0488bb0d71d3',
    'matrixformer_plus': '2cf54ac47dbcc1154b35e875b527ed0c42a9f416',
}
CONFIGS = {
    'impute': '6981d286ef02b2c9261a8433ffb46a48a7fc68c65838e16895c6ad5888e7b07b',
    'recsys': 'b9201e53abbb6f6c7cc1e1699d4fe8fead48208f28a979c32e46f40431a9f6be',
}
CHECKPOINTS = {
    'tabimpute': 'b8bacc5f1b8274d2b5f98ef1e2e2ee6771a018dbb72849d9b3a4abaa807a9bb1',
    'impute': 'c0ddf75274c8ff92ca5fd22c1263369ffa7e55eb7cb85fe80961b0afa101f7a9',
    'recsys': '1fcadc0c5846f9c35fbbae4e3b519b9244b608272cb1eda68c0850132321f770',
}


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


class NumericComparator:
    """Lazily load a pinned model, including its first load in cold timing.

    The same object is retained for warm calls. All matrix-specific inference,
    preprocessing and observed-blend adaptation occur inside fit_transform.
    """
    def __init__(self, method, *, source, checkpoint, device):
        self.method, self.source = method, Path(source).resolve()
        self.checkpoint, self.device = Path(checkpoint).resolve(), device
        expected = SOURCE_REVISIONS[method]
        revision = subprocess.check_output(['git', '-C', str(self.source), 'rev-parse', 'HEAD'], text=True).strip()
        dirty = subprocess.check_output(['git', '-C', str(self.source), 'status', '--porcelain', '--untracked-files=no'], text=True)
        if revision != expected or dirty:
            raise ValueError('Comparator requires its clean, pinned external source revision')
        self.provenance_ = [dict(method=method, source_revision=revision, seed=0,
            source_url='https://github.com/jacobf18/tabular', checkpoint_files=[],
            observed_export_policy='restore_original_observed_cells',
            weights_revision='53c062ee6f9376bf8f346fb3cf0d2231392f8872')]
        self.model = None
        self._identity_files = {}
        self.fallback_columns_ = []

    def _verified_file(self, path, key):
        actual = digest(path)
        if actual != CHECKPOINTS[key]:
            raise ValueError(f'Pinned checkpoint digest differs: {key}')
        self._identity_files[Path(path)] = actual
        self.provenance_[0]['checkpoint_files'].append(dict(name=key, sha256=actual))
        return str(path)

    def _load(self):
        import tabimpute.interface
        expected_package = self.source / 'mcpfn' / 'src' / 'tabimpute'
        if Path(tabimpute.interface.__file__).resolve().parent != expected_package:
            raise ValueError('Imported tabimpute does not belong to the pinned external checkout')
        from tabimpute.interface import ImputePFN
        if self.method == 'tabimpute':
            from tabimpute.prepreocess import RandomColumnPermutation, RandomRowColumnPermutation, RandomRowPermutation
            return ImputePFN(device=self.device, nhead=2,
                checkpoint_path=self._verified_file(self.checkpoint, 'tabimpute'),
                preprocessors=[RandomRowColumnPermutation(), RandomRowColumnPermutation(),
                               RandomRowPermutation(), RandomColumnPermutation()])
        import torch
        from tabimpute.routing import TwoExpertRouter
        torch.backends.cuda.enable_cudnn_sdp(False)
        experts = []
        for name in ('impute', 'recsys'):
            folder = self.checkpoint / 'matrixformer' / name
            config_path = folder / 'config.json'
            if digest(config_path) != CONFIGS[name]:
                raise ValueError(f'Pinned comparator config digest differs: {name}')
            self._identity_files[config_path] = CONFIGS[name]
            config = json.loads(config_path.read_text())['model']
            self.provenance_[0].setdefault('config_files', []).append(
                dict(name=name, sha256=digest(config_path), model=config))
            experts.append(ImputePFN(device=self.device,
                checkpoint_path=self._verified_file(folder / 'best_validation_checkpoint.pth', name),
                entry_wise_features=False, json_config={'config': config},
                model_family='new_stable', precision_mode='amp_bfloat16', prediction_stat='mean',
                max_num_rows=None, max_num_cols=None, max_num_chunks=1, verbose=False))
        return TwoExpertRouter(*experts, policy='observed_blend', normalization='column')

    def validate_provenance(self):
        revision = subprocess.check_output(['git','-C',str(self.source),'rev-parse','HEAD'],text=True).strip()
        dirty = subprocess.check_output(['git','-C',str(self.source),'status','--porcelain','--untracked-files=no'],text=True)
        if revision != SOURCE_REVISIONS[self.method] or dirty:
            raise ValueError('External comparator source changed during the run')
        for path, expected in self._identity_files.items():
            if digest(path) != expected:
                raise ValueError('External comparator asset changed during the run')
        return dict(status='ok' if self.model is not None else 'not_loaded',
                    revalidated_files=len(self._identity_files))

    def fit_transform(self, frame):
        import torch
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        if self.model is None:
            self.model = self._load()
        original = frame.to_numpy(copy=True)
        values = np.asarray(self.model.impute(original.copy()))
        if values.shape != original.shape:
            raise ValueError('Comparator returned a different shape')
        observed = ~np.isnan(original)
        self.raw_observed_preserved_ = bool(np.array_equal(values[observed], original[observed]))
        values = values.astype(np.result_type(values.dtype, original.dtype), copy=True)
        values[observed] = original[observed]
        return pd.DataFrame(values, index=frame.index, columns=frame.columns)
