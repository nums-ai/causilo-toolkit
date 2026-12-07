"""Merge immutable Pool capture indexes without loading probability arrays.

Prepared/unexecuted transport tooling; this is not evaluation or a quality claim.
Stage original capture trees UNDER one root, then pass their directories through
--capture-dir with matching --source-index-sha256 values from the saved dispatch
receipts. Files and original indexes are preserved. Symlinks escaping root,
duplicates, unexpected official splits, missing original hashes, altered bytes,
identity mismatches and mixed frozen configurations within a backend are errors.

The merged record-index.json is CaptureRecords-compatible. By default require
all 4,338 attempted backend/split identities, INCLUDING recorded failures; an
explicit --allow-partial produces a missing-coverage report without claiming a
full attempt. The lightweight scanner extracts root identity/status only and
hashes every byte. It skips probability arrays lexically rather than building
them. Full JSON and scientific validation remain the streaming replay's job.
Never combine alternative attempts selected by their test scores. A later retry
must have an explicit external replacement decision and retain both originals.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

from .benchmark import BACKENDS, _strict_json, read_official_manifest
from .pool import atomic_json, digest
from .source import file_hash

IDENTITY = ("backend", "dataset", "split_id")
SPECIAL = re.compile(r'[{}\[\]"]')
STRING_SPECIAL = re.compile(r'["\\]')


class _Reader:
    """Fixed-size UTF-8 reader with a hash bound to the scanned file bytes."""
    def __init__(self, path):
        self.stream = Path(path).open("rb")
        self.buffer, self.position = "", 0
        self.hasher = hashlib.sha256()

    def fill(self):
        if self.position < len(self.buffer):
            return True
        chunk = self.stream.read(65536)
        self.hasher.update(chunk)
        # latin1 is an exact byte mapping; strings are decoded from UTF-8 below.
        self.buffer, self.position = chunk.decode("latin1"), 0
        return bool(chunk)

    def peek(self):
        return self.buffer[self.position] if self.fill() else ""

    def pop(self):
        value = self.peek()
        self.position += bool(value)
        return value

    def space(self):
        while self.peek() and self.peek() in " \r\n\t":
            self.pop()

    def string(self, capture=False):
        if self.pop() != '"':
            raise ValueError("Expected a JSON string.")
        pieces = ['"'] if capture else None
        length = 0
        while self.fill():
            match = STRING_SPECIAL.search(self.buffer, self.position)
            end = match.start() if match else len(self.buffer)
            if pieces is not None:
                pieces.append(self.buffer[self.position:end])
                length += end-self.position
                if length > 8192:
                    raise ValueError("Capture identity/key is excessively long.")
            self.position = end
            if match is None:
                continue
            char = self.pop()
            if pieces is not None:
                pieces.append(char)
            if char == '"':
                if pieces is not None:
                    return json.loads("".join(pieces).encode("latin1").decode("utf-8"))
                return None
            escaped = self.pop()
            if not escaped:
                raise ValueError("Truncated JSON string escape.")
            if pieces is not None:
                pieces.append(escaped)
        raise ValueError("Truncated JSON string.")

    def value(self, capture=False):
        self.space()
        if self.peek() == '"':
            return self.string(capture)
        if capture:
            raise ValueError("Capture identity/status values must be strings.")
        if self.peek() in ("[", "{"):
            stack = [self.pop()]
            while stack and self.fill():
                match = SPECIAL.search(self.buffer, self.position)
                if match is None:
                    self.position = len(self.buffer)
                    continue
                self.position = match.start()
                char = self.peek()
                if char == '"':
                    self.string()
                elif char in "[{":
                    stack.append(self.pop())
                else:
                    self.pop()
                    if stack.pop() != {"}": "{", "]": "["}[char]:
                        raise ValueError("Unbalanced capture JSON container.")
                if len(stack) > 128:
                    raise ValueError("Excessively nested capture JSON.")
            if stack:
                raise ValueError("Truncated capture JSON container.")
            return None
        token = []
        while self.peek() and self.peek() not in ",} \r\n\t":
            token.append(self.pop())
            if len(token) > 256:
                raise ValueError("Invalid capture JSON scalar.")
        json.loads("".join(token))
        return None


def scan_record(path):
    """Extract root identity/status and content hash, without arrays or labels."""
    reader = _Reader(path)
    identity, seen = {}, set()
    try:
        reader.space()
        if reader.pop() != "{":
            raise ValueError("Capture record must be a JSON object.")
        reader.space()
        if reader.peek() == "}":
            raise ValueError("Capture record cannot be empty.")
        while True:
            key = reader.string(capture=True)
            if key in seen:
                raise ValueError("Duplicate root key in capture record.")
            seen.add(key)
            reader.space()
            if reader.pop() != ":":
                raise ValueError("Malformed capture record field.")
            capture = key in (*IDENTITY, "status")
            value = reader.value(capture)
            if capture:
                identity[key] = value
            reader.space()
            delimiter = reader.pop()
            if delimiter == "}":
                break
            if delimiter != ",":
                raise ValueError("Malformed capture record object.")
            reader.space()
        reader.space()
        if reader.peek():
            raise ValueError("Trailing bytes after capture record.")
        if any(not isinstance(identity.get(key), str) or not identity[key] for key in IDENTITY):
            raise ValueError("Capture record lacks its root identity.")
        return identity, reader.hasher.hexdigest()
    finally:
        reader.stream.close()


def inside(root, path):
    resolved = Path(path).resolve(strict=True)
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError("Source indexes and records must be files inside merge root.")
    return resolved


def merge_indexes(root, directories, expected, *, expected_index_hashes, require_full=True):
    root = Path(root).resolve(strict=True)
    expected_index_hashes = {str(Path(path).resolve(strict=True)): value
                             for path, value in expected_index_hashes.items()}
    full_expected = {(backend, dataset, split) for backend in BACKENDS for dataset, split in expected}
    seen, paths, entries, sources, configurations, status_counts = set(), set(), [], [], {}, {}
    common = None
    for directory in sorted(Path(d).resolve(strict=True) for d in directories):
        index_path = inside(root, directory / "record-index.json")
        if index_path == root / "record-index.json":
            raise ValueError("Merged output cannot also be a source index.")
        content = index_path.read_bytes()
        original_digest = hashlib.sha256(content).hexdigest()
        if expected_index_hashes.get(str(directory)) != original_digest:
            raise ValueError("Original index hash is missing or differs from its dispatch receipt.")
        index = _strict_json(content)
        if index.get("schema_version") != 1 or not isinstance(index.get("metadata"), dict):
            raise ValueError("Invalid original capture index schema.")
        config_path = inside(root, directory / "capture-config.json")
        config = _strict_json(config_path.read_bytes())
        if config != index["metadata"]:
            raise ValueError("Original index metadata differs from its frozen config.")
        backend = config.get("backend")
        if backend not in BACKENDS:
            raise ValueError("Source config has an unexpected backend.")
        if backend in configurations and configurations[backend] != config:
            raise ValueError("Mixed frozen capture configuration within a backend.")
        configurations[backend] = config
        shared = {key: config.get(key) for key in ("git_commit", "seed", "pool_fraction", "cpus",
                  "metadata_revision", "metadata_sha256", "official_revision", "official_sha256",
                  "tool_source_sha256")}
        if common is not None and shared != common:
            raise ValueError("Source, partition protocol or metadata differs across backend captures.")
        common = shared
        original_entries = index.get("records")
        if not isinstance(original_entries, list):
            raise ValueError("Source capture index must contain a record list.")
        for entry in original_entries:
            key = tuple(entry.get(name) for name in IDENTITY)
            if key not in full_expected or key[0] != backend:
                raise ValueError("Unexpected backend/dataset/official split in source index.")
            if key in seen:
                raise ValueError("Duplicate backend/dataset/split; select attempts explicitly before merging.")
            relative = entry.get("path")
            if (not isinstance(relative, str) or not relative or "\\" in relative
                    or Path(relative).is_absolute() or ".." in Path(relative).parts):
                raise ValueError("Invalid original record path.")
            record_path = inside(root, directory / relative)
            if not record_path.is_relative_to(directory) or record_path in paths:
                raise ValueError("Record path escapes its source capture or is duplicated.")
            identity, actual_hash = scan_record(record_path)
            if any(identity[name] != entry[name] for name in IDENTITY):
                raise ValueError("Original record identity differs from its index.")
            if entry.get("sha256") != actual_hash:
                raise ValueError("Original record hash is missing or differs from its index.")
            status = identity.get("status", "ok")
            if status not in ("ok", "failed", "ineligible"):
                raise ValueError("Unknown original capture record status.")
            status_counts[status] = status_counts.get(status, 0) + 1
            seen.add(key)
            paths.add(record_path)
            entries.append({name: identity[name] for name in IDENTITY} | {
                "path": record_path.relative_to(root).as_posix(), "sha256": actual_hash})
        sources.append({"index_path": index_path.relative_to(root).as_posix(),
                        "index_sha256": original_digest,
                        "config_path": config_path.relative_to(root).as_posix(),
                        "config_sha256": file_hash(config_path), "backend": backend,
                        "records": len(original_entries)})
    if not seen:
        raise ValueError("A merged capture needs at least one original attempted record.")
    missing = sorted(full_expected - seen)
    report = {"expected_records": len(full_expected), "attempted_records": len(seen),
              "full_attempted_coverage": not missing, "status_counts": status_counts,
              "missing": [dict(zip(IDENTITY, key)) for key in missing],
              "source_indexes": sources}
    atomic_json(root / "merge-report.json", report)
    if require_full and missing:
        raise ValueError(f"Full attempted coverage requires {len(full_expected)} identities; {len(missing)} missing.")
    metadata = {"pool_merge_schema_version": 1, "full_attempted_coverage": not missing,
                "source_indexes": sources, "backend_configs": configurations,
                "common_capture_config": common,
                "source_index_set_sha256": digest(sources),
                "note": "Attempted coverage includes failures; quality requires source-verified replay."}
    atomic_json(root / "record-index.json", {"schema_version": 1, "metadata": metadata,
                "records": sorted(entries, key=lambda entry: tuple(entry[k] for k in IDENTITY))})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--capture-dir", type=Path, action="append", required=True)
    parser.add_argument("--source-index-sha256", action="append", required=True,
                        help="Original dispatch receipt hash, one per capture-dir in the same order")
    parser.add_argument("--official-splits", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    if len(args.capture_dir) != len(args.source_index_sha256):
        parser.error("Supply exactly one source index hash per capture-dir.")
    bindings = {str(path.resolve(strict=True)): value for path, value in
                zip(args.capture_dir, args.source_index_sha256)}
    result = merge_indexes(args.root, args.capture_dir, read_official_manifest(args.official_splits),
                           expected_index_hashes=bindings, require_full=not args.allow_partial)
    print(json.dumps({key: result[key] for key in ("expected_records", "attempted_records", "full_attempted_coverage")}))


if __name__ == "__main__":
    main()
