"""Pinned, anonymous Kumo staging and synchronous native-quantile invocation.

This helper imports no provider at module load. Staging imports the installed
SDM class but never constructs a model or requests a device. Call it while Hub
network access is explicitly enabled, then use the returned verified checkpoint
with the external provider and switch Hub access offline for inference.
"""

from collections.abc import Mapping
from hashlib import sha1, sha256
from importlib import import_module
from importlib.metadata import distribution
import json
import os
from pathlib import Path


CODE_REVISION = "2285ec9d99b483bf2f6a805e5fece78acb378460"
MODEL_REPOSITORY = "nvidia/Kumo-Tabular"
MODEL_TAG = "v1.0.1"
MODEL_REVISION = "3c3e10bbdb590ace29e7026847f92db3c603096d"
CHECKPOINT_FILE = "large/regressor.pt"
CHECKPOINT_SHA256 = "745e0e5d97e4256d8a24cb61c2eecbd1128da6c83938c196b7589ea6f62e7421"
CHECKPOINT_BYTES = 862909259


def _field(value, name):
    return value.get(name) if isinstance(value, Mapping) else getattr(value, name, None)


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def _installed_code():
    installed = distribution("structured-data-models")
    direct = json.loads(installed.read_text("direct_url.json") or "{}")
    vcs = direct.get("vcs_info", {})
    _require(vcs.get("vcs") == "git" and vcs.get("commit_id") == CODE_REVISION,
             f"Install structured-data-models from its pinned Git revision {CODE_REVISION}.")
    # Import capability only; constructing KumoTabular belongs to GPU execution.
    _require(callable(getattr(import_module("sdm.models"), "KumoTabular", None)),
             "Installed sdm.models does not expose KumoTabular.")
    return installed.version


def _metadata_weight(info):
    siblings = _field(info, "siblings")
    if siblings is None:
        return None
    matches = [item for item in siblings if _field(item, "rfilename") == CHECKPOINT_FILE]
    _require(len(matches) == 1, "Pinned Hub metadata does not list exactly one Kumo checkpoint.")
    item = matches[0]
    lfs = _field(item, "lfs")
    digest = _field(lfs, "sha256")
    if digest is not None:
        _require(digest == CHECKPOINT_SHA256, "Published Kumo LFS SHA256 differs from the approved checkpoint.")
    for size in (_field(item, "size"), _field(lfs, "size")):
        if size is not None:
            _require(type(size) is int and size == CHECKPOINT_BYTES,
                     "Published Kumo checkpoint size differs from the approved checkpoint.")
    return item


def _snapshot_path(path, filename, cache):
    path = Path(path).absolute()
    _require(path.is_relative_to(cache) and ".." not in path.parts,
             "Hub returned a checkpoint outside the requested cache.")
    cursor = path
    for component in reversed(Path(filename).parts):
        _require(cursor.name == component, "Hub returned an unexpected Kumo file path.")
        cursor = cursor.parent
    # Validate the returned snapshot path BEFORE following its blob symlink.
    _require(cursor.name == MODEL_REVISION and cursor.parent.name == "snapshots",
             "Kumo tag download did not resolve to the approved snapshot revision.")
    return path


def _file_digest(path):
    digest, count = sha256(), 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
            count += len(block)
    return digest.hexdigest(), count


def prepare_kumo(cache_root):
    """Stage verified public weights under HF_HOME=cache_root, without inference.

    The caller must set HF_HOME before importing provider/Hub modules so the
    external provider's later local-only lookup uses the same ``hub`` cache.
    Anonymous requests use the release TAG; both returned snapshot paths and the
    actual checkpoint bytes are independently checked against immutable pins.
    """
    _require(os.environ.get("HF_HUB_OFFLINE", "0").strip().upper() not in {"1", "ON", "YES", "TRUE"},
             "Set HF_HUB_OFFLINE=0 during explicit Kumo staging; restore offline mode for inference.")
    installed_version = _installed_code()
    from huggingface_hub import HfApi, hf_hub_download

    info = HfApi(token=False).model_info(MODEL_REPOSITORY, revision=MODEL_TAG,
                                        files_metadata=True, token=False)
    _require(_field(info, "sha") == MODEL_REVISION,
             "Kumo release tag no longer resolves to the approved immutable revision.")
    published = _metadata_weight(info)
    cache = (Path(cache_root).expanduser().absolute() / "hub").resolve()
    cache.mkdir(parents=True, exist_ok=True)
    paths = {}
    for filename in ("config.json", CHECKPOINT_FILE):
        downloaded = hf_hub_download(repo_id=MODEL_REPOSITORY, filename=filename,
            revision=MODEL_TAG, cache_dir=str(cache), token=False, local_files_only=False)
        paths[filename] = _snapshot_path(downloaded, filename, cache)
    checkpoint = paths[CHECKPOINT_FILE]
    checksum, size = _file_digest(checkpoint)
    _require(checksum == CHECKPOINT_SHA256 and size == CHECKPOINT_BYTES,
             "Downloaded Kumo checkpoint checksum or size differs from the approved file.")
    config = paths["config.json"]
    config_checksum, config_bytes = _file_digest(config)
    _require(config_bytes > 0, "Downloaded Kumo config is empty.")
    siblings = _field(info, "siblings") or ()
    config_records = [item for item in siblings if _field(item, "rfilename") == "config.json"]
    if len(config_records) == 1:
        blob = _field(config_records[0], "blob_id")
        if blob is not None:
            digest = sha1(f"blob {config_bytes}\0".encode())
            with config.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            _require(digest.hexdigest() == blob, "Downloaded Kumo config differs from its pinned Git blob.")
    return dict(checkpoint=str(checkpoint), sha256=checksum, bytes=size,
        code_revision=CODE_REVISION, distribution_version=installed_version,
        model_revision=MODEL_REVISION, model_repository=MODEL_REPOSITORY, tag=MODEL_TAG,
        cache_root=str(cache.parent), cache_dir=str(cache),
        config=str(config), config_sha256=config_checksum, config_bytes=config_bytes,
        anonymous=True, published_weight_metadata=dict(available=published is not None,
            lfs_sha256=_field(_field(published, "lfs"), "sha256"),
            bytes=_field(published, "size")))


class SynchronousKumoBackend:
    """Keep one external native provider and consume prepared callbacks inline.

    Each call supplies its complete fresh context. No context-bound prediction
    callback escapes this synchronous method. Intended for sequential workloads;
    concurrency and output validation belong to the surrounding forecast bridge.
    """

    def __init__(self, providers, *, device, seed):
        self._backend = providers.KumoTabularBackend(device=device, seed=seed)

    def forecast_quantiles(self, X_context, y_context, X_query, levels):
        prepared = self._backend.prepare_quantiles(X_context, y_context, levels)
        _require(callable(prepared), "External Kumo prepare_quantiles did not return a callable.")
        return prepared(X_query)
