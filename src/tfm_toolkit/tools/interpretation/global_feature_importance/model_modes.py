"""Pinned local estimators for the Global Feature Importance benchmark.

Keep provider-specific probability and class-order handling here. The ranking
tool accepts a fitted prediction callable, independently of these packages.
"""

import os
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd


class IneligibleModelError(ValueError):
    """The split exceeds a documented limit of the selected execution mode."""


class ModelSetupError(RuntimeError):
    """The pinned local model mode is unavailable in this environment."""


_TABPFN_CHECKPOINT = "tabpfn-v3.5-20260909.safetensors"
_TABPFN_SHA256 = "ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3"
_MODEL_CONFIG = {
    "causilo": {
        "package": "causilo",
        "version": "1.5.1",
        "mode": "local/default ensemble/KV cache",
        "checkpoint": "nums-ai/causilo-1.5",
        "revision": "4ca2275bae85014a19422e8c18fcf8f24c5c14e1",
        "files": ["classifier/model.safetensors", "regressor/model.safetensors"],
        "weights_license": "Nums AI Model License",
    },
    "kumo": {
        "package": "structured-data-models",
        "version": "0.3.0",
        "mode": "local/small/8 estimators/context cache",
        "checkpoint": "nvidia/Kumo-Tabular",
        "revision": "3c3e10bbdb590ace29e7026847f92db3c603096d",
        "files": ["small/classifier.pt", "small/regressor.pt"],
        "weights_license": "OpenMDW 1.1",
        "regression_point": "mean of the 999 predicted quantiles",
    },
    "tabpfn": {
        "package": "tabpfn",
        "version": "9.0.0",
        "mode": "local/8 estimators/fit_preprocessors",
        "checkpoint": "Prior-Labs/tabpfn_3_5",
        "revision": "06bf2ba35c80a92a3b9abb436b99cf49e7a0365e",
        "files": [_TABPFN_CHECKPOINT],
        "sha256": _TABPFN_SHA256,
        "weights_license": "TABPFN-3.5 License v1.0",
    },
}


def prepare_kumo_cache(cache: Path) -> None:
    """Resolve SDM's release tag to the immutable benchmark checkpoint."""
    from huggingface_hub import hf_hub_download

    config = _MODEL_CONFIG["kumo"]
    repo, revision = config["checkpoint"], config["revision"]
    root = cache / "models--nvidia--Kumo-Tabular"
    snapshot = root / "snapshots" / revision
    for filename in ("config.json", *config["files"]):
        checked = Path(hf_hub_download(
            repo_id=repo, filename=filename, revision=revision, cache_dir=cache, token=False,
        ))
        if checked != snapshot / filename or not checked.is_file():
            raise ModelSetupError(f"Kumo download resolved outside pinned snapshot {revision}.")
    # SDM 0.3.0 addresses this release by tag; the Hub's offline cache
    # resolves the tag through this ref without consulting the remote.
    ref = root / "refs" / "v1.0.1"
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_text(revision)


def model_configuration(backend: str, device: str) -> dict:
    """Return the planned model identity and installed package version."""
    if backend not in _MODEL_CONFIG:
        raise ValueError(f"Unknown backend: {backend}")
    config = _MODEL_CONFIG[backend]
    try:
        installed_version = version(config["package"])
    except PackageNotFoundError:
        installed_version = None
    return {
        **config,
        "backend": backend,
        "device": device,
        "installed_version": installed_version,
    }


def create_model(backend: str, task: str, seed: int, device: str):
    """Construct an unfitted estimator with a sklearn-style prediction API."""
    if task not in ("binary", "multiclass", "regression"):
        raise ValueError(f"Unknown benchmark task: {task}")
    config = model_configuration(backend, device)
    if config["installed_version"] != config["version"]:
        raise ModelSetupError(
            f"{backend} requires {config['package']}=={config['version']}; "
            f"installed: {config['installed_version'] or 'none'}."
        )
    regression = task == "regression"
    if backend == "causilo":
        from causilo import CausiloClassifier, CausiloRegressor

        estimator = CausiloRegressor if regression else CausiloClassifier
        return estimator(
            device=device, model_version="1.5", random_state=seed, use_kv_cache=True
        )
    if backend == "kumo":
        return _KumoEstimator(regression=regression, seed=seed, device=device)

    from tabpfn import TabPFNClassifier, TabPFNRegressor

    estimator = TabPFNRegressor if regression else TabPFNClassifier
    options = {
        "device": device,
        "model_path": _tabpfn_checkpoint(),
        "random_state": seed,
        "n_estimators": 8,
        "auto_scale_n_estimators": False,
        "fit_mode": "fit_preprocessors",
    }
    return _TabPFNEstimator(estimator(**options))


@lru_cache(maxsize=2)
def _checkpoint_digest(path: Path, _size: int, _mtime_ns: int) -> str:
    # Size and mtime invalidate the cache if a checkpoint is replaced during a run.
    digest = sha256()
    with path.open("rb") as checkpoint:
        while chunk := checkpoint.read(2**20):
            digest.update(chunk)
    return digest.hexdigest()


def _tabpfn_checkpoint() -> Path:
    configured = os.environ.get("TABPFN_GFI_CHECKPOINT")
    if not configured:
        raise ModelSetupError(
            "Set TABPFN_GFI_CHECKPOINT to an approved local TabPFN 3.5 checkpoint."
        )
    path = Path(configured).expanduser()
    if path.name != _TABPFN_CHECKPOINT or not path.is_file():
        raise ModelSetupError(
            f"TABPFN_GFI_CHECKPOINT must point to an existing {_TABPFN_CHECKPOINT}."
        )
    metadata = path.stat()
    if _checkpoint_digest(path.resolve(), metadata.st_size, metadata.st_mtime_ns) != _TABPFN_SHA256:
        raise ModelSetupError("TABPFN_GFI_CHECKPOINT does not match the pinned SHA-256.")
    return path.absolute()


class _TabPFNEstimator:
    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X: pd.DataFrame, y: pd.Series):
        from tabpfn.errors import TabPFNValidationError

        try:
            self.estimator.fit(X, y)
        except (TabPFNValidationError, RuntimeError) as error:
            message = str(error)
            if "officially supported" in message or (
                message.startswith("Running on CPU with more than")
                and "samples is not allowed" in message
            ):
                raise IneligibleModelError(message) from error
            raise
        return self

    @property
    def classes_(self):
        return self.estimator.classes_

    def predict(self, X: pd.DataFrame):
        return self.estimator.predict(X)

    def predict_proba(self, X: pd.DataFrame):
        return self.estimator.predict_proba(X)


class _KumoEstimator:
    def __init__(self, *, regression: bool, seed: int, device: str):
        import sdm

        self.regression = regression
        self.seed = seed
        self.device = device
        task = "regression" if regression else "classification"
        self.estimator = sdm.models.KumoTabular(task=task, size="small", device=device)

    def fit(self, X: pd.DataFrame, y: pd.Series):
        import sdm
        import torch

        self.stypes = sdm.infer_stypes(X)
        unsupported = [
            column for column, stype in self.stypes.items()
            if stype not in ("numerical", "categorical")
        ]
        if unsupported:
            raise IneligibleModelError(
                f"Kumo Tabular's recipe supports numerical and categorical features. "
                f"Unsupported columns: {unsupported}."
            )
        target = pd.DataFrame({"target": np.asarray(y)})
        if self.regression:
            target_type = "numerical"
        else:
            self.classes_ = np.unique(y)
            if len(self.classes_) < 2:
                raise IneligibleModelError("Kumo classification requires at least two classes.")
            target_type = "categorical"
        self.estimator.fit(
            self._features(X),
            sdm.TableTensor.from_pandas(
                target, stypes={"target": target_type}, device=self.device
            ),
            num_estimators=8,
            generator=torch.Generator(device=self.device).manual_seed(self.seed),
        )
        return self

    def _features(self, X: pd.DataFrame):
        import sdm

        return sdm.TableTensor.from_pandas(X, stypes=self.stypes, device=self.device)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.regression:
            quantiles = self.estimator.predict(self._features(X)).numerical
            return quantiles.mean(dim=-1).detach().cpu().numpy()
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.regression:
            raise ValueError("Kumo's regression mode does not predict class probabilities.")
        probabilities = self.estimator.predict(self._features(X)).to_pandas()
        return probabilities.loc[:, [str(label) for label in self.classes_]].to_numpy()
