"""Opt-in resolved code/checkpoint identities for reproducible benchmark runs."""
import dataclasses
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path

_DIGEST_CACHE = {}


def file_identity(path):
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    digest = _DIGEST_CACHE.get(key)
    if digest is None:
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
                h.update(block)
        digest = h.hexdigest()
        _DIGEST_CACHE[key] = digest
    return dict(path=str(path), size_bytes=stat.st_size, sha256=digest)


def plain(value):
    if dataclasses.is_dataclass(value):
        return plain(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def capture(package, module, expected_version, checkpoints, configuration):
    version = importlib.metadata.version(package)
    if version != expected_version:
        raise ValueError(f'Benchmark pin requires {package}=={expected_version}; found {version}')
    spec = importlib.util.find_spec(module)
    if spec is None or not spec.origin:
        raise ValueError(f'Cannot resolve installed code for {module}')
    root = Path(spec.origin).parent
    source = [(p.relative_to(root).as_posix(), file_identity(p)['sha256'])
              for p in sorted(root.rglob('*.py'))]
    paths = list(checkpoints)
    if not paths:
        raise ValueError('No actual resolved checkpoint files were captured')
    return dict(package=package, version=version,
                source_tree_sha256=hashlib.sha256(json.dumps(source, separators=(',', ':')).encode()).hexdigest(),
                checkpoints=[file_identity(path) for path in paths], configuration=plain(configuration))
