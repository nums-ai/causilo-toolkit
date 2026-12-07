"""Optional local model routes for the forecasting benchmark.

Use the pinned runtime for each arm. Place authorized weights in the local
cache before benchmarking. Checkpoint verification is preflight work and
belongs outside the measured forecast loop.
"""

import hashlib
from importlib.metadata import distribution, version
import json
from pathlib import Path

import numpy as np
import pandas as pd

TABPFN_VERSION = "9.2.0"
TABPFN_TS_VERSION = "1.4.0"
TABPFN_TS_REVISION = "543eaa7b35c73b8c68380eb43a43d1ad4c804029"
TABPFN_CHECKPOINT_NAME = "tabpfn-v3.5-20260909.safetensors"
TABPFN_CHECKPOINT_SHA256 = "ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3"
KUMO_CODE_REVISION = "2285ec9d99b483bf2f6a805e5fece78acb378460"
KUMO_CHECKPOINT_TAG = "v1.0.1"
KUMO_CHECKPOINT_REVISION = "3c3e10bbdb590ace29e7026847f92db3c603096d"
KUMO_CHECKPOINT_FILE = "large/regressor.pt"
KUMO_CHECKPOINT_SHA256 = "745e0e5d97e4256d8a24cb61c2eecbd1128da6c83938c196b7589ea6f62e7421"


def _require_version(package, expected):
    actual = version(package)
    if actual != expected:
        raise RuntimeError(f"Install {package}=={expected}; found {actual}.")


def _verify_sha256(path, expected):
    with path.open("rb") as checkpoint:
        digest = hashlib.sha256()
        for chunk in iter(lambda: checkpoint.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Unexpected SHA-256 for {path.name}; expected {expected}.")
    return path


def tabpfn_checkpoint(path):
    """Verify the user-provided v3.5 file for both local TabPFN arms."""
    _require_version("tabpfn", TABPFN_VERSION)
    path = Path(path).expanduser().absolute()
    # TabPFN v9.2.0 infers model version from the local filename.
    if path.name != TABPFN_CHECKPOINT_NAME:
        raise ValueError(f"Keep the official checkpoint filename {TABPFN_CHECKPOINT_NAME}.")
    return _verify_sha256(path, TABPFN_CHECKPOINT_SHA256)


def kumo_checkpoint():
    """Verify the prewarmed HF snapshot used by the pinned NVIDIA runtime."""
    from huggingface_hub import hf_hub_download

    direct_url = distribution("structured-data-models").read_text("direct_url.json")
    installed_revision = json.loads(direct_url or "{}").get("vcs_info", {}).get("commit_id")
    if installed_revision != KUMO_CODE_REVISION:
        raise RuntimeError(
            "Install structured-data-models from "
            f"git+https://github.com/NVIDIA/structured-data-models.git@{KUMO_CODE_REVISION}."
        )

    path = Path(hf_hub_download(
        repo_id="nvidia/Kumo-Tabular", filename=KUMO_CHECKPOINT_FILE,
        revision=KUMO_CHECKPOINT_TAG, local_files_only=True,
    ))
    # Check the snapshot before following its file symlink to a cached blob.
    if path.parents[1].name != KUMO_CHECKPOINT_REVISION:
        raise RuntimeError(f"Kumo's cached tag does not identify {KUMO_CHECKPOINT_REVISION}.")
    return _verify_sha256(path, KUMO_CHECKPOINT_SHA256)


class CausiloBackend:
    """Local Causilo 1.5 regression with the vendor's native quantiles."""

    def __init__(self, checkpoint, *, device, seed, reuse_weights=False):
        self.checkpoint = checkpoint
        self.device = device
        self.seed = seed
        self.reuse_weights = reuse_weights
        self._resident = None

    def _new_estimator(self):
        from causilo import CausiloRegressor

        return CausiloRegressor(
            model_version="1.5", checkpoint_path=self.checkpoint,
            device=self.device, random_state=self.seed,
        )

    def _fit(self, X_context, y_context):
        return self._new_estimator().fit(X_context, y_context)

    def forecast_quantiles(self, X_context, y_context, X_query, quantiles):
        """Refit each context while optionally retaining the loaded network.

        The pinned estimator's public fit replaces its previous context. This
        synchronous path never returns a callback bound to a mutable refit.
        """
        model = self._resident if self.reuse_weights else None
        if model is None:
            model = self._new_estimator()
            if self.reuse_weights:
                self._resident = model
        model.fit(X_context, y_context)
        return np.asarray(model.predict(X_query, output_type="quantiles", quantiles=list(quantiles))).T

    def prepare(self, X_context, y_context):
        model = self._fit(X_context, y_context)

        def predict(X_query):
            return pd.Series(model.predict(X_query, output_type="median"), index=X_query.index)

        return predict

    def prepare_quantiles(self, X_context, y_context, quantiles):
        model = self._fit(X_context, y_context)

        def predict(X_query):
            return np.asarray(model.predict(
                X_query, output_type="quantiles", quantiles=list(quantiles),
            )).T

        return predict


class TabPFNBackend:
    """Local TabPFN v3.5 regression for the shared reduction."""

    def __init__(self, checkpoint, *, device, seed):
        _require_version("tabpfn", TABPFN_VERSION)
        self.checkpoint = checkpoint
        self.device = device
        self.seed = seed

    def _fit(self, X_context, y_context):
        from tabpfn import TabPFNRegressor

        model = TabPFNRegressor(
            model_path=self.checkpoint, device=self.device, random_state=self.seed,
        )
        return model.fit(X_context, y_context)

    def prepare(self, X_context, y_context):
        model = self._fit(X_context, y_context)

        def predict(X_query):
            return pd.Series(model.predict(X_query, output_type="median"), index=X_query.index)

        return predict

    def prepare_quantiles(self, X_context, y_context, quantiles):
        model = self._fit(X_context, y_context)

        def predict(X_query):
            return np.asarray(model.predict(X_query, output_type="quantiles", quantiles=list(quantiles)))

        return predict


class KumoTabularBackend:
    """Local Kumo Tabular Large regression (direct ICL, four estimators)."""

    def __init__(self, *, device, seed):
        import torch
        from sdm.models import KumoTabular

        self.device = torch.device(device)
        self.seed = seed
        self.model = KumoTabular(
            task="regression", size="large", pretrained=True, device=self.device,
        ).eval()

    def prepare(self, X_context, y_context):
        quantile_predict = self.prepare_quantiles(X_context, y_context, (0.5,))

        def predict(X_query):
            return pd.Series(quantile_predict(X_query)[0], index=X_query.index)

        return predict

    def prepare_quantiles(self, X_context, y_context, quantiles):
        import torch

        # The vendor assigns q001 through q999 to the output columns.
        columns = [f"q{round(1000 * q):03}" for q in quantiles]
        context = torch.as_tensor(X_context.to_numpy(dtype=np.float32), device=self.device)
        labels = torch.as_tensor(y_context.to_numpy(dtype=np.float32)[:, None], device=self.device)

        def predict(X_query):
            query = torch.as_tensor(X_query.to_numpy(dtype=np.float32), device=self.device)
            generator = torch.Generator(device=self.device).manual_seed(self.seed)
            with torch.inference_mode(), torch.amp.autocast(
                self.device.type, torch.float16, enabled=self.device.type == "cuda",
            ):
                result = self.model(
                    x_context=context, y_context=labels, x_query=query,
                    num_estimators=4, generator=generator,
                )
            selected = result.select_columns(columns)
            order = [selected.numerical_columns.index(column) for column in columns]
            return selected.numerical[:, order].float().cpu().numpy().T

        return predict


class TabPFNTimeSeries:
    """Official v1.4.0 LOCAL specialist at release defaults, one worker."""

    def __init__(self, checkpoint, *, device, seed):
        _require_version("tabpfn", TABPFN_VERSION)
        _require_version("tabpfn-time-series", TABPFN_TS_VERSION)
        from tabpfn_time_series import DEFAULT_QUANTILE_CONFIG, TabPFNMode, TabPFNTSPipeline

        self.quantiles = tuple(DEFAULT_QUANTILE_CONFIG)
        self.pipeline = TabPFNTSPipeline(
            tabpfn_mode=TabPFNMode.LOCAL,
            tabpfn_model_config={"model_path": checkpoint, "device": device, "random_state": seed},
        )

    def reset(self):
        """The specialist pipeline builds its forecast from each supplied history."""

    def forecast(self, batch):
        history, future = [], []
        keys_by_window = []
        for window in batch:
            origin = window.history.index[-1]
            timestamps = pd.date_range(origin, periods=window.horizon + 1, freq=window.freq)[1:]
            history.append(pd.DataFrame({
                "item_id": window.series_id, "timestamp": window.history.index,
                "target": window.history.to_numpy(),
            }))
            future.append(pd.DataFrame({"item_id": window.series_id, "timestamp": timestamps}))
            keys_by_window.append(pd.DataFrame({
                "series_id": window.series_id, "origin": origin, "timestamp": timestamps,
                "horizon": np.arange(1, window.horizon + 1),
            }))
        if not history:
            return []
        future_df = pd.concat(future, ignore_index=True)
        prediction = self.pipeline.predict_df(
            pd.concat(history, ignore_index=True), future_df=future_df,
            quantiles=list(self.quantiles),
        )
        expected = pd.MultiIndex.from_frame(future_df)
        if (
            not expected.is_unique or not prediction.index.is_unique
            or len(expected) != len(prediction) or not expected.isin(prediction.index).all()
        ):
            raise ValueError("TabPFN-TS returned unexpected forecast keys.")
        # v1.4.0 uses float labels internally even though its public docstring
        # illustrates string labels.
        prediction = prediction.reindex(expected).rename(columns=str)
        values = prediction[[str(q) for q in self.quantiles]].to_numpy(dtype=float).T
        if not np.isfinite(values).all():
            raise ValueError("TabPFN-TS returned nonfinite forecasts.")
        positions = np.cumsum([len(keys) for keys in keys_by_window[:-1]], dtype=int)
        return list(zip(keys_by_window, np.split(values, positions, axis=1), strict=True))
