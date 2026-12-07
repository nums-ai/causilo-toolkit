"""Optional, version-pinned scalar predictors for attribution experiments.

These factories do not change Predictor's label-returning classification API.
Importing this module does not import or download any model runtime. Package
versions are checked when a factory is used. Causilo/TabPFN local bytes are
verified against immutable Hub metadata; only small config/metadata responses
are fetched by verification. Callers own checkpoint approval and batch parity.
Kumo's package-pinned tag is checked against immutable checkpoint hashes too.
"""

from dataclasses import dataclass
from functools import lru_cache
import errno
import hashlib
from importlib import import_module, metadata
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from typing import Callable
from urllib.parse import quote
from urllib.request import urlopen
from weakref import finalize

import numpy as np
import pandas as pd


_VERSIONS = {"causilo": ("causilo", "1.5.1"),
             "tabpfn": ("tabpfn", "10.3.0"),
             "kumo": ("structured-data-models", "0.3.0")}
_CAUSILO_REVISION = "4ca2275bae85014a19422e8c18fcf8f24c5c14e1"


def _immutable_revision(value):
    if (not isinstance(value, str) or len(value) != 40
            or any(c not in "0123456789abcdef" for c in value.lower())):
        raise ValueError("checkpoint_revision must be an immutable 40-character commit.")
    return value.lower()


@lru_cache(maxsize=32)
def _hub_metadata(repository, revision):
    """Fetch metadata only, with explicit failures; never fetch model bytes."""
    revision = _immutable_revision(revision)
    url = f"https://huggingface.co/api/models/{repository}/revision/{revision}?blobs=true"
    try:
        with urlopen(url, timeout=30) as response:
            record = json.load(response)
    except (OSError, ValueError) as error:
        raise RuntimeError(f"Checkpoint verification setup blocked: metadata lookup {url}: {error}") from error
    if record.get("sha") != revision or not isinstance(record.get("siblings"), list):
        raise ValueError("Checkpoint metadata does not resolve the requested immutable revision.")
    return record


def _sha256_file(path):
    digest = hashlib.sha256()
    before = path.stat()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("Checkpoint changed while its SHA256 was being verified.")
    return digest.hexdigest()


def _lfs_hash(record):
    value = record.get("lfs", {}).get("sha256")
    if (not isinstance(value, str) or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)):
        raise ValueError("Checkpoint metadata has no usable SHA256; cannot verify model bytes.")
    return value


def _verify_tabpfn(paths, revision):
    repository = "Prior-Labs/tabpfn_3_5"
    revision = _immutable_revision(revision)
    record = _hub_metadata(repository, revision)
    # The 3.5 source in pinned TabPFN10.3.0 is multitask: both estimator types
    # use these same checkpoints. Old classifier/regressor files and 3.5-Fast
    # are distinct versions and are not accepted under a 3.5 claim.
    eligible = [r for r in record["siblings"]
                if r["rfilename"].startswith("tabpfn-v3.5-")
                and not r["rfilename"].startswith("tabpfn-v3.5-fast-")
                and r["rfilename"].endswith(".safetensors")]
    if not eligible:
        raise ValueError("Revision has no qualifying TabPFN3.5 multitask checkpoints.")
    paths = paths if isinstance(paths, list) else [paths]
    if not paths or any(not isinstance(p, (str, Path)) for p in paths):
        raise ValueError("TabPFN model_path must be a local path or nonempty list of local paths.")
    verified = []
    for value in paths:
        path = Path(value).expanduser().resolve(strict=True)
        if not path.is_file():
            raise ValueError("TabPFN model_path must identify a checkpoint file.")
        candidates = [r for r in eligible if r.get("size") == path.stat().st_size]
        observed = _sha256_file(path) if candidates else None
        match = next((r for r in candidates if _lfs_hash(r) == observed), None)
        if match is None:
            raise ValueError("TabPFN checkpoint SHA256/size does not match the approved 3.5 revision.")
        verified.append({"path": str(path), "repository_file": match["rfilename"],
                         "sha256": observed, "bytes": path.stat().st_size})
    return {"checkpoint_repository": repository, "checkpoint_revision": revision,
            "model_version": "3.5", "checkpoint_files": verified,
            "checkpoint_verification": "local_sha256_matches_immutable_hub_metadata"}



def _stage_tabpfn_paths(paths, verified_files):
    """Keep safetensors format dispatch after TabPFN10.3 resolves symlinks.

    Only immutable-hash-verified files reach here. A hardlink retains the bytes
    without a model-sized copy; cross-filesystem staging copies as a fallback.
    The returned TemporaryDirectory owner must outlive all lazy predictions.
    """
    values = paths if isinstance(paths, list) else [paths]
    if len(values) != len(verified_files):
        raise ValueError("TabPFN staging requires one verified record per configured checkpoint.")
    staged, records, owner = [], [], None
    try:
        for index, (configured, verified) in enumerate(zip(values, verified_files)):
            source = Path(configured).expanduser().resolve(strict=True)
            if str(source) != verified["path"]:
                raise ValueError("TabPFN checkpoint target changed after immutable verification.")
            actual, method = configured, "unchanged"
            if source.suffix != ".safetensors":
                if owner is None:
                    owner = TemporaryDirectory(prefix="tfm-attribution-tabpfn-")
                folder = Path(owner.name) / str(index)
                folder.mkdir()
                actual = folder / Path(verified["repository_file"]).name
                try:
                    os.link(source, actual)
                    method = "hardlink"
                except OSError as error:
                    if error.errno != errno.EXDEV:
                        raise
                    shutil.copyfile(source, actual)
                    method = "copy_cross_filesystem"
                if actual.is_symlink() or actual.suffix != ".safetensors":
                    raise ValueError("TabPFN staged checkpoint must be a regular .safetensors file.")
                if actual.stat().st_size != verified["bytes"] or _sha256_file(actual) != verified["sha256"]:
                    raise ValueError("TabPFN staged checkpoint SHA256/size changed after verification.")
                actual = str(actual)
            staged.append(actual)
            records.append({"configured_path": str(configured), "verified_resolved_path": str(source),
                            "actual_path": str(Path(actual).expanduser().resolve(strict=True)),
                            "method": method, "sha256": verified["sha256"], "bytes": verified["bytes"]})
        return (staged if isinstance(paths, list) else staged[0]), owner, records
    except BaseException:
        if owner is not None:
            owner.cleanup()
        raise

def _verify_causilo(task, value=None, revision=_CAUSILO_REVISION):
    repository = "nums-ai/causilo-1.5"
    revision = _immutable_revision(revision)
    folder = "classifier" if task == "classification" else "regressor"
    if value is None:
        hub = import_module("huggingface_hub")
        value = hub.try_to_load_from_cache(repository, f"{folder}/model.safetensors", revision=revision)
        if not isinstance(value, str):
            raise RuntimeError("Checkpoint verification setup blocked: fitted Causilo checkpoint is absent from the pinned Hub cache.")
        # The Hub cache path is a symlink to a blob: retain the snapshot's
        # sibling config path until after resolving the two paths separately.
    weights = Path(value).expanduser()
    if weights.is_dir():
        weights = weights / "model.safetensors"
    config = weights.with_name("config.json")
    weights, config = weights.resolve(strict=True), config.resolve(strict=True)
    config_bytes = config.read_bytes()
    config_record = json.loads(config_bytes)
    if config_record.get("architecture") != "causilo-v1.5" or config_record.get("task") != task:
        raise ValueError("Causilo checkpoint architecture/task must match causilo-v1.5 and the requested task.")
    record = _hub_metadata(repository, revision)
    indexed = {r["rfilename"]: r for r in record["siblings"]}
    file_name = f"{folder}/model.safetensors"
    expected = indexed.get(file_name)
    if expected is None or expected.get("size") != weights.stat().st_size:
        raise ValueError("Causilo checkpoint size/task does not match the approved revision.")
    weight_hash = _sha256_file(weights)
    if weight_hash != _lfs_hash(expected):
        raise ValueError("Causilo checkpoint SHA256 does not match the approved revision.")
    config_name = f"{folder}/config.json"
    config_url = f"https://huggingface.co/{repository}/raw/{revision}/{quote(config_name, safe='/')}"
    try:
        with urlopen(config_url, timeout=30) as response:
            expected_config = response.read(1024 * 1024 + 1)
    except OSError as error:
        raise RuntimeError(f"Checkpoint verification setup blocked: config metadata lookup {config_url}: {error}") from error
    if len(expected_config) > 1024 * 1024:
        raise ValueError("Checkpoint config metadata exceeds the allowed size.")
    config_hash = hashlib.sha256(config_bytes).hexdigest()
    if config_hash != hashlib.sha256(expected_config).hexdigest():
        raise ValueError("Causilo config SHA256 does not match the approved revision.")
    return {"checkpoint_repository": repository, "checkpoint_revision": revision,
            "model_version": "1.5", "checkpoint_verification": "local_sha256_matches_immutable_hub_metadata",
            "checkpoint_files": [{"path": str(weights), "repository_file": file_name,
                                   "sha256": weight_hash, "bytes": weights.stat().st_size},
                                  {"path": str(config), "repository_file": config_name,
                                   "sha256": config_hash, "bytes": len(config_bytes)}]}


def _verify_kumo(task, size):
    """Verify the exact tag-cached file loaded by pinned SDM, without downloads."""
    repository = "nvidia/Kumo-Tabular"
    revision = "3c3e10bbdb590ace29e7026847f92db3c603096d"
    filename = f"{size}/{'classifier' if task == 'classification' else 'regressor'}.pt"
    hub = import_module("huggingface_hub")
    cached = hub.try_to_load_from_cache(repository, filename, revision="v1.0.1")
    if not isinstance(cached, str):
        raise RuntimeError("Checkpoint verification setup blocked: fitted Kumo tag-cached file is unavailable.")
    path = Path(cached).resolve(strict=True)
    record = _hub_metadata(repository, revision)
    expected = next((r for r in record["siblings"] if r["rfilename"] == filename), None)
    if expected is None or expected.get("size") != path.stat().st_size:
        raise ValueError("Kumo checkpoint size/task does not match the approved revision.")
    observed = _sha256_file(path)
    if observed != _lfs_hash(expected):
        raise ValueError("Kumo checkpoint SHA256 does not match the approved immutable revision.")
    return {"checkpoint_repository": repository, "checkpoint_revision": revision,
            "checkpoint_tag": "v1.0.1", "checkpoint_verification": "local_sha256_matches_immutable_hub_metadata",
            "checkpoint_files": [{"path": str(path), "repository_file": filename,
                                  "sha256": observed, "bytes": path.stat().st_size}]}


def _version(name):
    package, expected = _VERSIONS[name]
    try:
        actual = metadata.version(package)
    except metadata.PackageNotFoundError as error:
        raise ImportError(f"Install {package}=={expected} explicitly before this run.") from error
    if actual != expected:
        raise ValueError(f"Attribution backend requires {package}=={expected}; found {actual}.")
    return expected


def _array(value, queries, *, matrix=False):
    if isinstance(value, (pd.Series, pd.DataFrame)) and not value.index.equals(queries.index):
        raise ValueError("Backend output index must match the query index.")
    result = np.asarray(value, dtype=float)
    if result.ndim != (2 if matrix else 1) or len(result) != len(queries):
        raise ValueError("Backend output shape does not match query rows.")
    if not np.isfinite(result).all():
        raise ValueError("Backend output must be finite.")
    return result


@dataclass(frozen=True)
class BoundScalar:
    """A row-bound class probability or regression callable, in query order."""

    _call: Callable
    class_index: int | None = None
    class_label: object = None

    def __call__(self, queries):
        return self._call(queries)

    def predict(self, queries):
        return self(queries)


def _native_batch_rows(value):
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
        raise ValueError("native_batch_rows must be a positive integer or None.")
    return value


class PreparedAttributionBackend:
    """Prepared model with a fixed original-column mapping and scalar output."""

    def __init__(self, task, columns, predict, *, classes=None, predict_label=None,
                 provenance=None, native_batch_rows=None):
        self.task = task
        self.columns = columns.copy()
        self._predict = predict
        self.classes_ = None if classes is None else np.asarray(classes).copy()
        self._predict_label = predict_label
        self.native_batch_rows = _native_batch_rows(native_batch_rows)
        self.provenance = dict(provenance or {})
        self.provenance["execution_mode"] = {
            "dispatch": "native" if native_batch_rows is None else "fixed_native_batch",
            "native_batch_rows": native_batch_rows,
            "padding": None if native_batch_rows is None else "repeat_last_row",
            "native_index": "requested_index" if native_batch_rows is None else "zero_based_range_per_batch",
            "returned_index": "requested_index",
            "feature_schema": "original_columns_and_pandas_dtypes_preserved",
            "prediction_identity": "selected_dispatch_mode; equivalence_to_native_M1_not_claimed",
        }
        self.requests = 0
        self.scored_rows = 0

    def _invoke(self, callable_, queries):
        if self.native_batch_rows is None:
            self.requests += 1
            self.scored_rows += len(queries)
            return callable_(queries)
        # This defines a separate prediction mode. Bind the original class and
        # score every masked row through the same fixed native query shape.
        if queries.empty:
            return np.empty(0)
        outputs = []
        for first in range(0, len(queries), self.native_batch_rows):
            chunk = queries.iloc[first:first + self.native_batch_rows]
            positions = np.r_[np.arange(len(chunk)),
                              np.repeat(len(chunk) - 1, self.native_batch_rows - len(chunk))]
            native = chunk.iloc[positions].reset_index(drop=True)
            self.requests += 1
            self.scored_rows += len(native)
            result = callable_(native)
            if isinstance(result, (pd.Series, pd.DataFrame)) and not result.index.equals(native.index):
                raise ValueError("Native backend output index must match the padded query index.")
            values = np.asarray(result)
            if values.ndim not in (1, 2) or values.shape[0] != len(native):
                raise ValueError("Native backend output must have one row per padded query row.")
            if isinstance(result, (pd.Series, pd.DataFrame)):
                trimmed = result.iloc[:len(chunk)].copy()
                trimmed.index = chunk.index
            else:
                trimmed = values[:len(chunk)]
            outputs.append(trimmed)
        if isinstance(outputs[0], (pd.Series, pd.DataFrame)):
            if not all(type(value) is type(outputs[0]) for value in outputs):
                raise ValueError("Native backend output type changed between fixed batches.")
            if isinstance(outputs[0], pd.DataFrame) and any(
                    not value.columns.equals(outputs[0].columns) for value in outputs):
                raise ValueError("Native backend output columns changed between fixed batches.")
            return pd.concat(outputs)
        return np.concatenate(outputs, axis=0)

    def _queries(self, queries):
        if (not isinstance(queries, pd.DataFrame) or not queries.columns.is_unique
                or set(queries.columns) != set(self.columns)):
            raise ValueError("Queries must have exactly the original context feature columns.")
        return queries.reindex(columns=self.columns)

    def predict(self, queries):
        """Regression output only; classifiers require scalar_for(original_row)."""
        if self.task != "regression":
            raise ValueError("Use scalar_for(query) to bind a classification probability.")
        queries = self._queries(queries)
        if queries.empty:
            return pd.Series(index=queries.index, dtype=float, name="prediction")
        return pd.Series(_array(self._invoke(self._predict, queries), queries), index=queries.index,
                         name="prediction")

    def _probabilities(self, queries):
        queries = self._queries(queries)
        values = _array(self._invoke(self._predict, queries), queries, matrix=True)
        if (self.classes_ is None or values.shape[1] != len(self.classes_)
                or np.any(values < 0) or np.any(values > 1)
                or not np.allclose(values.sum(axis=1), 1, rtol=1e-5, atol=1e-6)):
            raise ValueError("Backend must return class-aligned normalized probabilities.")
        return values

    def scalar_for(self, query):
        """Bind the unmodified row's predicted class once, before any masking."""
        query = self._queries(query)
        if len(query) != 1:
            raise ValueError("scalar_for requires exactly one unmodified query row.")
        if self.task == "regression":
            return BoundScalar(self.predict)
        probabilities = self._probabilities(query)
        position = int(np.argmax(probabilities[0]))
        if self._predict_label is not None:
            label = self._invoke(self._predict_label, query)
            if isinstance(label, pd.Series) and not label.index.equals(query.index):
                raise ValueError("Backend output index must match the query index.")
            label = np.asarray(label)
            if label.shape != (1,):
                raise ValueError("Backend class prediction must have one label per query.")
            positions = np.flatnonzero(self.classes_ == label[0])
            if len(positions) != 1:
                raise ValueError("Predicted class is absent from the fitted class ordering.")
            position = int(positions[0])

        def predict_probability(queries):
            queries = self._queries(queries)
            if queries.empty:
                return pd.Series(index=queries.index, dtype=float, name="probability")
            values = self._probabilities(queries)[:, position]
            return pd.Series(values, index=queries.index, name="probability")

        return BoundScalar(predict_probability, position, self.classes_[position])


def prepare_attribution_backend(name, task, X_context, y_context, *,
                                device="cuda", seed=42, **options):
    """Fit an optional scalar backend without changing shared model contracts.

    Supported names are ``causilo``, ``tabpfn`` and ``kumo``. TabPFN requires
    caller-supplied ``model_path`` plus immutable ``checkpoint_revision``;
    local bytes must match a 3.5 multitask checkpoint at that revision. Local
    Causilo ``checkpoint_path`` defaults to the package-pinned 1.5 revision;
    ``checkpoint_revision`` may select another approved immutable revision.
    Default Causilo downloads are verified from the fitted cache after fit. Kumo
    0.3.0 loads its built-in v1.0.1 checkpoints; regression explains ``q500``
    (the median), selectable with ``regression_output``. Backend constructor
    options remain explicit; Kumo additionally accepts ``num_estimators``.
    Optional ``native_batch_rows`` defines a separate fixed-size native dispatch:
    partial chunks repeat their last row, and counters include all padded rows.
    Class binding uses this mode too; equivalence to native singleton output is
    not assumed. The default None leaves native dispatch unchanged.
    """
    if name not in _VERSIONS:
        raise ValueError(f"Unsupported attribution backend: {name!r}.")
    if task not in ("classification", "regression"):
        raise ValueError("task must be classification or regression.")
    if (not isinstance(X_context, pd.DataFrame) or X_context.empty
            or not X_context.columns.is_unique):
        raise ValueError("Context must contain rows and unique original feature columns.")
    if (not isinstance(y_context, pd.Series) or not y_context.index.equals(X_context.index)
            or y_context.isna().any()):
        raise ValueError("Context labels must be nonmissing and have the same index as context.")
    if task == "classification" and y_context.nunique() < 2:
        raise ValueError("Classification context needs at least two classes.")
    native_batch_rows = _native_batch_rows(options.pop("native_batch_rows", None))
    version = _version(name)
    features, labels = X_context.copy(), y_context.copy()
    provenance = {"backend": name, "package_version": version, "device": device,
                  "seed": seed, "task": task, "options": dict(options)}
    if name == "kumo":
        return _prepare_kumo(task, features, labels, device, seed, options, provenance,
                             native_batch_rows=native_batch_rows)

    checkpoint_staging = None
    module = import_module(name)
    prefix = "Causilo" if name == "causilo" else "TabPFN"
    if name == "tabpfn":
        revision = options.pop("checkpoint_revision", None)
        if (not isinstance(revision, str) or len(revision) != 40
                or any(c not in "0123456789abcdef" for c in revision.lower())
                or options.get("model_path") in (None, "auto")):
            raise ValueError("TabPFN requires explicit model_path and immutable checkpoint_revision.")
        provenance.update(_verify_tabpfn(options["model_path"], revision))
        options["model_path"], checkpoint_staging, staged_paths = _stage_tabpfn_paths(
            options["model_path"], provenance["checkpoint_files"])
        provenance["checkpoint_path_staging"] = staged_paths
    else:
        if options.get("model_version", "1.5") != "1.5":
            raise ValueError("Causilo attribution requires model_version='1.5'.")
        options["model_version"] = "1.5"
        revision = _immutable_revision(options.pop("checkpoint_revision", _CAUSILO_REVISION))
        if options.get("checkpoint_path") is None and revision != _CAUSILO_REVISION:
            raise ValueError("A nondefault Causilo revision requires explicit checkpoint_path.")
        if options.get("checkpoint_path") is not None:
            provenance.update(_verify_causilo(task, options["checkpoint_path"], revision))
        provenance["checkpoint_revision"] = revision
        provenance["model_version"] = "1.5"
    try:
        options.setdefault("random_state", seed)
        if options["random_state"] != seed:
            raise ValueError("Set random_state through seed so provenance stays consistent.")
        estimator = getattr(module, prefix + ("Classifier" if task == "classification" else "Regressor"))(
            device=device, **options)
        estimator.fit(features, labels)
        if name == "causilo" and options.get("checkpoint_path") is None:
            provenance.update(_verify_causilo(task, revision=revision))
        provenance["effective_options"] = (estimator.get_params(deep=False)
                                            if hasattr(estimator, "get_params")
                                            else {"device": device, **options})
        provenance["resolved_attributes"] = {
            attr: getattr(estimator, attr) for attr in ("n_estimators_", "n_features_in_", "n_train_samples_")
            if hasattr(estimator, attr)}
        predict = estimator.predict_proba if task == "classification" else estimator.predict
        prepared = PreparedAttributionBackend(task, features.columns, predict,
                                              classes=getattr(estimator, "classes_", None),
                                              predict_label=estimator.predict if task == "classification" else None,
                                              provenance=provenance, native_batch_rows=native_batch_rows)
        prepared._checkpoint_staging = checkpoint_staging
        if checkpoint_staging is not None:
            prepared._checkpoint_staging_cleanup = finalize(prepared, checkpoint_staging.cleanup)
        return prepared
    except BaseException:
        if checkpoint_staging is not None:
            checkpoint_staging.cleanup()
        raise


def _kumo_feature_observer(callback_base, original_columns):
    """Observe public SDM0.3 fit callbacks without changing any tensor/object.

    Matching only exact internal names and their ``__count`` derivative is an
    observation of processed inputs, not proof that any other original player
    is null. Other transformations are retained as unmapped column names.
    """
    features = [{"original_position": i, "original_column": column,
                 "internal_name": f"feature_{i}", "direct_member_indices": [],
                 "count_member_indices": [], "any_member_indices": []}
                for i, column in enumerate(original_columns)]
    observation = {"callback_api": "sdm.models.Callback.on_context_preprocessing_end",
        "scope": "processed_member_input_column_observations_only",
        "mapping": "exact internal_name or internal_name + '__count'",
        "interpretation": "No feature elimination or certified-null-player claim; scoring is unchanged.",
        "member_count": 0, "members": [], "original_features": features}
    mapped_names = {name for feature in features for name in
                    (feature["internal_name"], feature["internal_name"] + "__count")}

    class PassiveFeatureObserver(callback_base):
        def on_context_preprocessing_end(self, model, x, y, x_context_only, related_tables):
            column_names = list(x.column_names)
            member = len(observation["members"])
            present = set(column_names)
            observation["members"].append({"member_index": member, "column_names": column_names,
                "unmapped_column_names": [name for name in column_names if name not in mapped_names]})
            observation["member_count"] = len(observation["members"])
            for feature in features:
                direct = feature["internal_name"] in present
                count = feature["internal_name"] + "__count" in present
                if direct:
                    feature["direct_member_indices"].append(member)
                if count:
                    feature["count_member_indices"].append(member)
                if direct or count:
                    feature["any_member_indices"].append(member)
            return x, y, x_context_only, related_tables

    return PassiveFeatureObserver(), observation


def _prepare_kumo(task, features, labels, device, seed, options, provenance, *,
                  native_batch_rows=None):
    sdm, torch = import_module("sdm"), import_module("torch")
    names = [f"feature_{i}" for i in range(len(features.columns))]
    raw = features.set_axis(names, axis=1)
    # Infer semantic types only on the official context. Every mask uses this
    # frozen mapping; internal names cannot collide with a target column.
    stypes = sdm.infer_stypes(raw)
    if any(getattr(value, "value", value) not in ("numerical", "categorical")
           for value in stypes.values()):
        raise NotImplementedError("Kumo attribution currently supports numerical/categorical columns only.")
    tensor = lambda frame: sdm.TableTensor.from_pandas(
        frame.set_axis(names, axis=1), stypes=stypes, device=device)
    classes = None
    if task == "classification":
        codes, classes = pd.factorize(labels, sort=True)
        target = pd.DataFrame({"target": codes})
    else:
        target = labels.reset_index(drop=True).to_frame("target")
    target_tensor = sdm.TableTensor.from_pandas(
        target, stypes={"target": "categorical" if task == "classification" else "numerical"},
        device=device)
    num_estimators = options.pop("num_estimators", 8)
    if options.get("pretrained", True) is not True:
        raise ValueError("Kumo attribution requires pretrained checkpoint weights.")
    output = options.pop("regression_output", "q500")
    if not isinstance(output, str) or output not in {f"q{i:03d}" for i in range(1, 1000)}:
        raise ValueError("Kumo regression_output must be q001 through q999.")
    model = sdm.models.KumoTabular(task=task, device=device, **options)
    provenance.update(_verify_kumo(task, options.get("size", "large")))
    model.eval()
    observer, observation = _kumo_feature_observer(sdm.models.Callback, features.columns)
    provenance["kumo_feature_preprocessing"] = observation
    with torch.inference_mode():
        model.fit(x=tensor(features), y=target_tensor, num_estimators=num_estimators,
                  generator=torch.Generator(device=device).manual_seed(seed), callbacks=[observer])

    def predict(queries):
        with torch.inference_mode():
            frame = model.predict(tensor(queries)).to_pandas()
        if len(frame) != len(queries):
            raise ValueError("Kumo output shape does not match query rows.")
        if task == "classification":
            expected = [str(i) for i in range(len(classes))]
            if set(frame.columns) != set(expected):
                raise ValueError("Kumo output classes do not match the fixed target encoding.")
            return frame[expected].to_numpy()
        return frame[output].to_numpy()

    provenance.update(regression_output=output,
                      num_estimators=num_estimators,
                      effective_options={"task": task, "size": "large", "pretrained": True,
                                         "device": device, **options,
                                         "num_estimators": num_estimators,
                                         "regression_output": output})
    return PreparedAttributionBackend(task, features.columns, predict,
                                      classes=classes, provenance=provenance,
                                      native_batch_rows=native_batch_rows)
