"""Capture the complete pinned Core2K classification inventory, one backend.

Use only approved, receipt-verified published assets in an isolated compute job.
The metadata CSV is supplied separately with a required checksum and source
revision. It identifies regimes and metadata columns; it cannot replace the
pinned official split inventory. This runner never downloads datasets or models.
Interrupted runs resume identical completed records, including failures. Use a
new output directory to change the model, data, seed or protocol.
"""
import argparse
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import shutil
import time


from .benchmark import (PINNED_REVISION, PINNED_SPLIT_SHA256, read_official_manifest,
                        read_official_partition_hashes)
from .capture import capture
from .provenance import stable_provenance, runtime_provenance
from .source import file_hash, load_metadata, load_published, prepare_plan, resolve_source_commit


def freeze_config(path, config):
    """Do not rewrite a validated existing config; create new configs atomically."""
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text()) != config:
            raise ValueError("Output belongs to a different frozen capture config; choose a new directory.")
        return
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(config, indent=2, allow_nan=False))
    temporary.replace(path)


def record_entry(root, path, identity, record=None):
    """Validate a durable record before including it in a replay index."""
    if record is None:
        record = json.loads(path.read_text())
    if any(record.get(key) != identity[key] for key in ("backend", "dataset", "split_id")):
        raise ValueError("Durable record identity does not match its capture task.")
    return {key: record[key] for key in ("backend", "dataset", "split_id")} | {
        "path": path.relative_to(root).as_posix(), "sha256": file_hash(path)}


def write_record_index(root, config, entries):
    path = root / "record-index.json"
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps({"schema_version": 1, "metadata": config,
                                     "records": entries}, indent=2, allow_nan=False))
    temporary.replace(path)


def write_bundle(root, config, entries):
    """Optional transport export; copy record bytes without loading all arrays."""
    path = root / "probabilities.json"
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("wb") as output:
        output.write(b'{"schema_version":1,"metadata":')
        output.write(json.dumps(config, allow_nan=False).encode())
        output.write(b',"records":[')
        for i, entry in enumerate(entries):
            source = (root / entry["path"]).resolve()
            if not source.is_relative_to(root.resolve()):
                raise ValueError("Record paths must stay inside the capture directory.")
            if file_hash(source) != entry["sha256"]:
                raise ValueError("Durable record changed after its index was written.")
            if i:
                output.write(b",")
            with source.open("rb") as stream:
                shutil.copyfileobj(stream, output, length=1024*1024)
        output.write(b"]}")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--official-splits", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--metadata-sha256", required=True)
    parser.add_argument("--metadata-revision", required=True)
    parser.add_argument("--backend", choices=("causilo", "kumo", "tabpfn"), required=True)
    parser.add_argument("--factory", required=True)
    parser.add_argument("--model-options", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--source-commit", help="Submitted Git SHA when executing a source archive")
    parser.add_argument("--cpus", type=int, default=1, help="Bound native CPU thread pools")
    parser.add_argument("--dataset", action="append", help="Explicit pilot subset; default all 98")
    parser.add_argument("--max-splits", type=int, help="Explicit pilot cap")
    parser.add_argument("--write-bundle", action="store_true",
                        help="Also export a single JSON bundle; default is indexed split files")
    parser.add_argument("--time-budget-seconds", type=float, default=0,
                        help="Stop before starting a new split after this budget (0=none)")
    args = parser.parse_args()
    if args.cpus < 1:
        parser.error("--cpus must be positive")
    allocation = os.environ.get("SLURM_CPUS_PER_TASK")
    if allocation and args.cpus > int(allocation):
        parser.error("--cpus exceeds the Slurm allocation")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = str(args.cpus)
    from threadpoolctl import threadpool_limits
    thread_limits = threadpool_limits(limits=args.cpus)
    expected = sorted(read_official_manifest(args.official_splits))
    official_hashes = read_official_partition_hashes(args.official_splits)
    if args.dataset:
        unknown = set(args.dataset) - {d for d, _ in expected}
        if unknown:
            parser.error(f"Unknown official datasets: {sorted(unknown)}")
        expected = [(d, s) for d, s in expected if d in args.dataset]
    if args.max_splits is not None:
        if args.max_splits < 1:
            parser.error("--max-splits must be positive")
        expected = expected[:args.max_splits]
    metadata = load_metadata(args.metadata, args.metadata_sha256)
    options = json.loads(args.model_options.read_text())
    provenance = json.loads(args.provenance.read_text())
    module, name = args.factory.split(":")
    factory = getattr(importlib.import_module(module), name)
    commit = resolve_source_commit(args.source_commit)
    config = {"backend": args.backend, "factory": args.factory, "model_options": options,
              "seed": args.seed, "pool_fraction": .25, "provenance": stable_provenance(provenance),
              "cpus": args.cpus,
              "git_commit": commit, "metadata_revision": args.metadata_revision,
              "metadata_sha256": args.metadata_sha256, "official_revision": PINNED_REVISION,
              "official_sha256": PINNED_SPLIT_SHA256}
    config["tool_source_sha256"] = {path.name: file_hash(path)
                                     for path in sorted(Path(__file__).parent.glob("*.py"))}
    factory_path = inspect.getsourcefile(factory)
    config["factory_source_sha256"] = file_hash(factory_path) if factory_path else None
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output / "capture-config.json"
    freeze_config(config_path, config)
    records_dir = args.output / "records"
    records_dir.mkdir(exist_ok=True)
    started = time.monotonic()
    cached_dataset, cached = None, None
    paths = []
    entries = {}
    index_path = args.output / "record-index.json"
    if index_path.exists():
        old_index = json.loads(index_path.read_text())
        if old_index.get("schema_version") != 1 or old_index.get("metadata") != config:
            raise ValueError("Record index belongs to a different frozen capture config.")
        for entry in old_index["records"]:
            key = tuple(entry[k] for k in ("backend", "dataset", "split_id"))
            path = (args.output / entry["path"]).resolve()
            if key in entries or not path.is_relative_to(args.output.resolve()):
                raise ValueError("Invalid duplicate or external record index path.")
            if file_hash(path) != entry["sha256"]:
                raise ValueError("Durable record differs from its frozen index hash.")
            entries[key] = entry
    for dataset, split_id in expected:
        filename = hashlib.sha256(json.dumps((args.backend, dataset, split_id)).encode()).hexdigest()+".json"
        path = records_dir / filename
        identity = {"backend": args.backend, "dataset": dataset, "split_id": split_id,
                    "regime": {"random": "iid"}.get(metadata.get(dataset, {}).get("task_type"),
                               metadata.get(dataset, {}).get("task_type", "iid"))}
        key = args.backend, dataset, split_id
        if path.exists():
            if key not in entries:
                entries[key] = record_entry(args.output, path, identity)
                write_record_index(args.output, config, list(entries.values()))
            paths.append(path)
            continue
        if args.time_budget_seconds and time.monotonic()-started >= args.time_budget_seconds:
            break
        run_provenance = {**runtime_provenance(provenance), "git_commit": commit, "seed": args.seed,
                          "metadata_revision": args.metadata_revision,
                          "metadata_sha256": args.metadata_sha256}
        try:
            if dataset != cached_dataset:
                cached = load_published(args.asset_root, dataset, metadata[dataset])
                cached_dataset = dataset
            frame, labels, splits, receipt = cached
            prepared, plan, target = prepare_plan(dataset, split_id, metadata[dataset],
                                                   frame, labels, splits, args.seed,
                                                   official_hashes[(dataset, split_id)])
            plan["backend"] = args.backend
            run_provenance["dataset_receipt"] = receipt
            record = capture(prepared, target, plan, factory, options, run_provenance)
            json.dumps(record, allow_nan=False)  # Unsupported label types are split failures.
        except Exception as error:
            record = {**identity, "status": "failed", "reason": f"{type(error).__name__}: {error}",
                      "provenance": run_provenance}
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, allow_nan=False))
        temporary.replace(path)
        entries[key] = record_entry(args.output, path, identity, record)
        write_record_index(args.output, config, list(entries.values()))
        paths.append(path)
        print(json.dumps({**identity, "status": record.get("status", "ok"),
                          "reason": record.get("reason"), "record": str(path)}), flush=True)
        del record
        if "prepared" in locals():
            del prepared
    write_record_index(args.output, config, list(entries.values()))
    if args.write_bundle:
        write_bundle(args.output, config, list(entries.values()))
    print(json.dumps({"attempted": len(paths), "requested": len(expected),
                      "full_official_inventory": len(expected) == 1446,
                      "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
