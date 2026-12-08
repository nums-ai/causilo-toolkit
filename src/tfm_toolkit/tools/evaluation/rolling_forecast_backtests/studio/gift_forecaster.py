"""Lazy, pinned native forecast profiles for the real GIFT streaming worker.

Building a suite validates local metadata/bytes without loading a network onto a
device, seeding global RNGs, or forecasting. Each profile retains one native
backend after its first valid call. Every call creates a fresh context builder
and provenance-checking adapter before backend creation or invocation. Callers
own synthetic warmups, global RNG seeding, device availability, and timing.
"""

from collections.abc import Mapping
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import distribution, version
import json
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter
import types
from typing import Any, Callable, Sequence
from uuid import uuid4

from .. import context_bridge
from ..context_bridge import ForecastContextAdapter, SynchronousQuantileBackendForecast
from ..replay import Forecast, ForecastInput, ForecastSpec
from . import kumo_runtime


SOURCE_REPOSITORY = "https://github.com/nums-ai/tfm-toolkit"
SOURCE_PATHS = dict(
    context="src/tfm_toolkit/tools/context/time_series_forecasting_context/__init__.py",
    providers="src/tfm_toolkit/tools/context/time_series_forecasting_context/provider_arms.py")
PINS = dict(causilo=dict(package="causilo", code_revision="9507adc1a700b8f39a80355f7e18be3eb232b85c",
    repository="nums-ai/causilo-1.5", model_revision="4ca2275bae85014a19422e8c18fcf8f24c5c14e1",
    sha256="0f4e40f1ca671dd5d85cbb159e7e638606274f02bc73cdf861265a10fedbf3be", bytes=None),
    kumo=dict(package="structured-data-models", code_revision=kumo_runtime.CODE_REVISION,
    repository=kumo_runtime.MODEL_REPOSITORY, model_revision=kumo_runtime.MODEL_REVISION,
    sha256=kumo_runtime.CHECKPOINT_SHA256, bytes=kumo_runtime.CHECKPOINT_BYTES))
LEVELS = tuple(i / 10 for i in range(1, 10))
FREQUENCY_POLICY = "original Period frequency from configuration dataset/frequency/term; Period-start adapter"
CAP_POLICY = "min(raw_profile_budget,max(1,max_context_rows//horizon)); one row per horizon is the floor, not a hard total-row cap"
ForecastProfile = tuple[ForecastSpec, Callable[[ForecastInput], Forecast]]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _hash_file(path: Path) -> tuple[str, int]:
    digest, count = sha256(), 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
            count += len(chunk)
    return digest.hexdigest(), count


def _vendor_pin(pin: dict[str, Any]) -> None:
    direct = json.loads(distribution(pin["package"]).read_text("direct_url.json") or "{}")
    vcs = direct.get("vcs_info", {})
    _require(vcs.get("vcs") == "git" and vcs.get("commit_id") == pin["code_revision"],
             f"Install {pin['package']} from pinned Git revision {pin['code_revision']}.")


def _load_dependencies(manifest: Mapping[str, Any] | str | Path, root: str | Path):
    payload = json.loads(Path(manifest).read_text()) if isinstance(manifest, (str, Path)) else deepcopy(manifest)
    _require(isinstance(payload, Mapping) and isinstance(payload.get("dependencies"), Mapping),
             "Dependency manifest requires a dependencies mapping.")
    records = payload["dependencies"]
    _require(set(records) == set(SOURCE_PATHS), "Pin exactly the context and providers dependencies.")
    root = Path(root).resolve(strict=True)
    sources, clean = {}, {}
    commits = set()
    for name, expected_path in SOURCE_PATHS.items():
        record = records[name]
        _require(isinstance(record, Mapping), "Invalid dependency record.")
        commit, checksum = record.get("git_commit"), record.get("source_sha256")
        _require(record.get("repository") == SOURCE_REPOSITORY and record.get("path") == expected_path
                 and isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}", commit) is not None
                 and isinstance(checksum, str) and re.fullmatch(r"[0-9a-f]{64}", checksum) is not None,
                 f"Invalid pinned dependency identity: {name}.")
        path = (root / expected_path).resolve(strict=True)
        _require(path.is_relative_to(root), "Dependency source escapes its checkout.")
        source = path.read_bytes()
        _require(sha256(source).hexdigest() == checksum, f"Dependency source checksum differs: {name}.")
        committed = subprocess.check_output(["git", "-C", str(root), "show", f"{commit}:{expected_path}"])
        _require(source == committed, f"Dependency source differs from its declared Git blob: {name}.")
        sources[name] = source
        clean[name] = dict(repository=SOURCE_REPOSITORY, path=expected_path, git_commit=commit, source_sha256=checksum)
        commits.add(commit)
    head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    _require(commits == {head}, "Dependency checkout HEAD differs from its declared common Git commit.")
    modules = {}
    # Validate BOTH files before executing either. Module UUIDs never enter a spec.
    for name, source in sources.items():
        module_name = "_tfm_rolling_gift_" + name + "_" + uuid4().hex
        module = types.ModuleType(module_name)
        sys.modules[module_name] = module
        try:
            exec(compile(source, clean[name]["path"] + "@" + head, "exec"), module.__dict__)
        except BaseException:
            sys.modules.pop(module_name, None)
            raise
        modules[name] = module
    _require(callable(getattr(modules["context"], "ForecastContextBuilder", None)),
             "Pinned context source lacks ForecastContextBuilder.")
    return modules, clean, str(root)


class _LazyBackend:
    def __init__(self, create):
        self._create = create
        self._backend = None
        self.diagnostics = dict(construction_attempts=0, construction_count=0,
                                construction_seconds=0., native_call_attempts=0)

    def forecast_quantiles(self, X_context, y_context, X_query, levels):
        if self._backend is None:
            self.diagnostics["construction_attempts"] += 1
            started = perf_counter()
            try:
                self._backend = self._create()
            finally:
                self.diagnostics["construction_seconds"] += perf_counter() - started
            self.diagnostics["construction_count"] += 1
        self.diagnostics["native_call_attempts"] += 1
        return self._backend.forecast_quantiles(X_context, y_context, X_query, levels)


class _ProfileForecast:
    def __init__(self, context, lazy_backend, *, raw_budget, max_context_rows):
        self._context = context
        self._backend = lazy_backend
        self.raw_budget = raw_budget
        self.max_context_rows = max_context_rows

    def __call__(self, inputs: ForecastInput) -> Forecast:
        _require(isinstance(inputs, ForecastInput), "Supply a ForecastInput.")
        parts = inputs.configuration.split("/") if isinstance(inputs.configuration, str) else ()
        _require(len(parts) == 3 and all(parts), "Configuration must be dataset/frequency/term.")
        horizon = len(inputs.timestamps)
        _require(horizon > 0, "Forecast horizon must be nonempty.")
        effective = min(self.raw_budget, max(1, self.max_context_rows // horizon))
        builder = self._context.ForecastContextBuilder(lags=(0,1,2,7),
            max_rows_per_horizon=effective, reuse=False, pad_initial_lags=True)
        adapter = ForecastContextAdapter(builder, period_frequency=parts[1], missing="ffill_zero")
        # The bridge validates inputs and all table provenance before invoking
        # the proxy, so even lazy model CONSTRUCTION happens after validation.
        return SynchronousQuantileBackendForecast(self._backend, adapter, LEVELS)(inputs)


def build_native_suite(backend: str, checkpoint_path: str | Path,
                       dependency_manifest: Mapping[str, Any] | str | Path,
                       dependency_root: str | Path, *, device: str = "cuda", seed: int = 42,
                       row_budgets: Sequence[int] = (4,8,16), changed_budget: int = 24,
                       max_context_rows: int = 4096
                       ) -> tuple[list[ForecastProfile], ForecastProfile, dict[str, Any]]:
    """Return (original three spec/callables, changed first profile, provenance).

    Specs are global across configurations and relocated checkouts. They include
    only relative source identities/hashes, model/code/runtime pins and algorithm
    policies; no local paths, current frequency/horizon, dataset revisions, target
    labels, module UUIDs or hardware UUIDs enter an identity. Device is a logical
    ``cuda``/``cpu`` policy; the worker records actual execution hardware separately.

    Effective rows per horizon follow CAP_POLICY. For horizons larger than the
    nominal cap, the one-row-per-horizon floor can exceed that total-row cap.
    ``provenance['profile_setup']`` diagnostics update during caller-owned warmups;
    neither their timings nor mutable construction state enters any ForecastSpec.
    """
    started = perf_counter()
    _require(backend in PINS, "Select the causilo or kumo shared native backend.")
    _require(device in ("cuda", "cpu"), "Device must be the stable cuda or cpu algorithm policy.")
    _require(type(seed) is int and 0 <= seed < (1 << 32), "Use a uint32 seed.")
    budgets = tuple(row_budgets)
    _require(len(budgets) == 3 and all(type(value) is int and value > 0 for value in budgets)
             and len(set(budgets)) == 3,
             "Supply three distinct positive integer row budgets.")
    _require(type(changed_budget) is int and changed_budget > 0 and changed_budget not in budgets,
             "Changed budget must have a new positive profile identity.")
    _require(type(max_context_rows) is int and max_context_rows > 0, "Use a positive integer context cap.")
    pin = PINS[backend]
    _vendor_pin(pin)
    # Preserve a vendor-significant snapshot filename (e.g. .safetensors), while
    # streaming its actual bytes and comparing resolved Kumo cache bindings.
    checkpoint = Path(checkpoint_path).expanduser().absolute()
    _require(checkpoint.is_file(), "Native checkpoint must be an existing file.")
    checksum, size = _hash_file(checkpoint)
    _require(checksum == pin["sha256"] and (pin["bytes"] is None or size == pin["bytes"]),
             "Native checkpoint checksum or size differs from its approved pin.")
    modules, dependencies, root = _load_dependencies(dependency_manifest, dependency_root)
    providers = modules["providers"]
    if backend == "causilo":
        _require(callable(getattr(providers, "CausiloBackend", None))
                 and callable(getattr(providers.CausiloBackend, "forecast_quantiles", None)),
                 "Provider lacks synchronous CausiloBackend.")
    else:
        _require(callable(getattr(providers, "KumoTabularBackend", None))
                 and callable(getattr(providers.KumoTabularBackend, "prepare_quantiles", None))
                 and callable(getattr(providers, "kumo_checkpoint", None)), "Provider lacks pinned Kumo capabilities.")
    packages = (pin["package"], "numpy", "pandas", "torch", "scipy", "scikit-learn", "safetensors")
    if backend == "kumo":
        packages += ("polars", "huggingface-hub")
    runtime = {name: version(name) for name in packages}
    implementation = {"gift_forecaster.py": _hash_file(Path(__file__))[0],
                      "context_bridge.py": _hash_file(Path(context_bridge.__file__))[0]}
    if backend == "kumo":
        implementation["kumo_runtime.py"] = _hash_file(Path(kumo_runtime.__file__))[0]

    def create_backend():
        if backend == "causilo":
            return providers.CausiloBackend(str(checkpoint), device=device, seed=seed, reuse_weights=True)
        selected = Path(providers.kumo_checkpoint()).resolve(strict=True)
        _require(selected == checkpoint.resolve(strict=True), "Kumo provider selected a different cache checkpoint than the verified file.")
        return kumo_runtime.SynchronousKumoBackend(providers, device=device, seed=seed)

    diagnostics = []
    def configured(raw_budget: int) -> ForecastProfile:
        lazy = _LazyBackend(create_backend)
        forecast = _ProfileForecast(modules["context"], lazy, raw_budget=raw_budget,
                                    max_context_rows=max_context_rows)
        settings = dict(seed=seed, device_policy=device, raw_rows_per_horizon=raw_budget,
            max_context_rows=max_context_rows, context_cap_policy=CAP_POLICY,
            frequency_policy=FREQUENCY_POLICY, lags=[0,1,2,7], reuse=False,
            pad_initial_lags=True, missing="ffill_zero", quantiles=LEVELS, point_statistic="native median",
            resident_weights=True, context_binding="refit every context" if backend == "causilo" else "in-context forward per context",
            dtype_policy=dict(adapter="float64", native="vendor-controlled by pinned source and runtime",
                provider_inputs="float32" if backend == "kumo" else "vendor-controlled",
                autocast="CUDA float16" if backend == "kumo" and device == "cuda" else "vendor-controlled"),
            checkpoint=dict(repository=pin["repository"], revision=pin["model_revision"], sha256=checksum),
            vendor_code_revision=pin["code_revision"], runtime=runtime,
            dependencies=dependencies, implementation_hashes=implementation)
        spec = ForecastSpec("nums:" + backend, pin["model_revision"], "gift-shared-native-quantile-v1",
                            json.dumps(settings, sort_keys=True))
        diagnostics.append(dict(raw_budget=raw_budget, backend_setup=lazy.diagnostics))
        return spec, forecast

    original = [configured(value) for value in budgets]
    changed = configured(changed_budget)
    provenance = dict(backend=backend, checkpoint_path=str(checkpoint), checkpoint_sha256=checksum,
        checkpoint_bytes=size, model_revision=pin["model_revision"], vendor_code_revision=pin["code_revision"],
        dependency_root=root, dependencies=dependencies, implementation_hashes=implementation,
        runtime=runtime, device_policy=device, seed=seed, row_budgets=list(budgets),
        changed_budget=changed_budget, max_context_rows=max_context_rows, context_cap_policy=CAP_POLICY,
        frequency_policy=FREQUENCY_POLICY, setup_seconds=perf_counter()-started,
        profile_setup=diagnostics, forecasts_computed_during_build=0,
        warmup_policy="caller-owned synthetic nonbenchmark inputs; global RNG seeding and actual hardware metadata are caller-owned")
    return original, changed, provenance
