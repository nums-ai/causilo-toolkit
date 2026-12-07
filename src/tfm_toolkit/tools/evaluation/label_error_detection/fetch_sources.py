"""Acquire declared original sources inside an allocated remote CPU job only.

No models, authentication, or license acceptance. UCI receipts record an
observed publisher CC BY 4.0 statement; unresolved sources remain unapproved.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import tempfile
from urllib.parse import urlparse
from urllib.request import urlopen
import zipfile

from .datasets import (ADULT_COLUMNS, BEAN_COLUMNS, CAR_COLUMNS, COMPAS_COLUMNS,
                       CREDIT_COLUMNS, MUSHROOM_COLUMNS)

UCI_BASE = "https://archive.ics.uci.edu/ml/machine-learning-databases/"
FAIRML_REVISION = "bb04b103ddb442925ca25fc79b271ea1d53bfed1"
COMPAS_SHA256 = "efc28b32b72462af9a07236bfe04b2a9ac07971fad35f87704b2b92bbfe6cf06"
DRY_BEAN_URL = "https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip"
DRY_BEAN_MEMBER = "DryBeanDataset/Dry_Bean_Dataset.xlsx"
CC_BY_URL = "https://creativecommons.org/licenses/by/4.0/"
MAX_DOWNLOAD = 200 * 1024 * 1024
MAX_ARCHIVE = 10 * 1024 * 1024
MAX_XLSX = 10 * 1024 * 1024
SOURCES = {
    "adult": {"urls": {"adult.data": UCI_BASE + "adult/adult.data", "adult.test": UCI_BASE + "adult/adult.test"},
              "rows": {"adult.data": 32561, "adult.test": 16281}, "columns": ADULT_COLUMNS,
              "header": False, "uci_page": "https://archive.ics.uci.edu/dataset/2/adult"},
    "mushrooms": {"urls": {"agaricus-lepiota.data": UCI_BASE + "mushroom/agaricus-lepiota.data"},
                  "rows": {"agaricus-lepiota.data": 8124}, "columns": MUSHROOM_COLUMNS,
                  "header": False, "uci_page": "https://archive.ics.uci.edu/dataset/73/mushroom"},
    "car_evaluation": {"urls": {"car.data": UCI_BASE + "car/car.data"},
                       "rows": {"car.data": 1728}, "columns": CAR_COLUMNS,
                       "header": False, "uci_page": "https://archive.ics.uci.edu/dataset/19/car+evaluation"},
    "dry_bean": {"urls": {"Dry_Bean_Dataset.xlsx": DRY_BEAN_URL},
                 "rows": {"Dry_Bean_Dataset.xlsx": 13611}, "columns": BEAN_COLUMNS,
                 "uci_page": "https://archive.ics.uci.edu/dataset/602/dry+bean+dataset"},
    "compas": {"urls": {"propublica_data_for_fairml.csv":
                         f"https://raw.githubusercontent.com/adebayoj/fairml/{FAIRML_REVISION}/doc/example_notebooks/propublica_data_for_fairml.csv"},
               "rows": {"propublica_data_for_fairml.csv": 6172}, "columns": COMPAS_COLUMNS, "header": True},
    "credit_fraud": {"urls": {}, "rows": {"creditcard.csv": 284807},
                     "columns": CREDIT_COLUMNS, "header": True,
                     "claimed_source": "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/versions/3"},
}


def _allocated_cpu_context(cpus):
    if isinstance(cpus, bool) or not isinstance(cpus, int) or not 1 <= cpus <= 13:
        raise RuntimeError("Explicit cpus must be an integer in [1,13].")
    job = os.environ.get("SLURM_JOB_ID", "")
    if platform.system() != "Linux" or not re.fullmatch(r"\d+(?:_\d+)?", job):
        raise RuntimeError("Source acquisition requires an allocated remote Linux Slurm job; never run on the Mac/submission host.")
    worker = os.environ.get("SLURMD_NODENAME", "")
    node_list = os.environ.get("SLURM_JOB_NODELIST", "")
    if not worker or not node_list:
        raise RuntimeError("Require Slurm worker context (SLURMD_NODENAME and SLURM_JOB_NODELIST), not a submission-host allocation shell.")
    allocated = os.environ.get("SLURM_CPUS_PER_TASK", "")
    if not allocated.isdigit() or int(allocated) != cpus:
        raise RuntimeError("Explicit cpus must equal allocated SLURM_CPUS_PER_TASK.")
    return {"job_id": job, "cpus_per_task": cpus, "host": platform.node(), "slurmd_node": worker, "job_node_list": node_list, "system": "Linux"}


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(url, path, *, limit, cpus):
    _allocated_cpu_context(cpus)
    # No arbitrary URLs, auth, cookies or mirror fallback are accepted by callers.
    with urlopen(url, timeout=60) as response:
        if response.status != 200:
            raise RuntimeError("Expected a complete HTTP 200 source response.")
        resolved = response.geturl()
        if urlparse(resolved).scheme != "https" or urlparse(resolved).hostname != urlparse(url).hostname:
            raise RuntimeError("Source redirected away from its declared HTTPS authority.")
        size = 0
        with path.open("xb") as destination:
            while block := response.read(1024 * 1024):
                size += len(block)
                if size > limit:
                    raise ValueError("Source exceeds bounded download size.")
                destination.write(block)
        return {"requested_url": url, "resolved_url": resolved, "bytes": size,
                "sha256": _sha256(path), "etag": response.headers.get("ETag"),
                "last_modified": response.headers.get("Last-Modified")}


def _extract_bean(archive, destination, *, cpus):
    _allocated_cpu_context(cpus)
    with zipfile.ZipFile(archive) as zipped:
        matches = [entry for entry in zipped.infolist() if entry.filename == DRY_BEAN_MEMBER]
        if len(matches) != 1 or matches[0].is_dir() or matches[0].file_size > MAX_XLSX:
            raise ValueError("Dry Bean archive must contain exactly one bounded original XLSX member.")
        # Extract only the exact declared member; never trust archive paths.
        with zipped.open(matches[0]) as source, destination.open("xb") as target:
            total = 0
            while block := source.read(1024 * 1024):
                total += len(block)
                if total > MAX_XLSX:
                    raise ValueError("Dry Bean extracted member exceeds size limit.")
                target.write(block)


def _rows(path, *, columns, header, adult_test=False, cpus):
    _allocated_cpu_context(cpus)
    if path.suffix == ".xlsx":
        from openpyxl import load_workbook
        book = load_workbook(path, read_only=True, data_only=True)
        try:
            sheet = book.active
            records = sheet.iter_rows(values_only=True)
            if list(next(records, ())) != columns:
                raise ValueError("Unexpected original Dry Bean spreadsheet schema.")
            count = 0
            for row in records:
                if len(row) != len(columns) or any(value is None for value in row):
                    raise ValueError("Unexpected missing or malformed spreadsheet row.")
                count += 1
            return count
        finally:
            book.close()
    with path.open(newline="", encoding="utf-8") as stream:
        records = csv.reader(stream)
        if adult_test:
            first = next(records, [])
            if len(first) != 1 or not first[0].startswith("|1x3 Cross validator"):
                raise ValueError("Original adult.test comment is missing.")
        if header and next(records, []) != columns:
            raise ValueError(f"Unexpected original CSV schema: {path.name}.")
        count, saw_blank = 0, False
        for row in records:
            if not row:
                saw_blank = True
                continue
            if saw_blank:
                raise ValueError("Unexpected blank record inside the original table.")
            if len(row) != len(columns) or any(not field for field in row):
                raise ValueError(f"Malformed original row: {path.name}.")
            count += 1
        return count


def acquire_source(name, output_root, *, cpus, prepared_credit=None, expected_hashes=None):
    """Acquire one declared source into a new directory with an immutable receipt.

    expected_hashes optionally pins a previous receipt's exact source_sha256.
    Row counts validate coverage, not source authority or permission by themselves.
    """
    context = _allocated_cpu_context(cpus)
    if name not in SOURCES:
        raise ValueError("Unknown declared AQuA source.")
    spec = SOURCES[name]
    if name == "credit_fraud" and prepared_credit is None:
        raise RuntimeError("Credit Fraud requires an explicitly user-prepared official version-3 creditcard.csv; no login/terms automation.")
    if name != "credit_fraud" and prepared_credit is not None:
        raise ValueError("prepared_credit is only applicable to credit_fraud.")
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    final = root / name
    if final.exists():
        raise FileExistsError("Source directory already exists; receipts/files are never overwritten.")
    if expected_hashes is not None and set(expected_hashes) != set(spec["rows"]):
        raise ValueError("Expected hashes must specify exactly the declared original filenames.")
    with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=root) as scratch:
        stage = Path(scratch)
        retrievals = []
        if name == "credit_fraud":
            original = Path(prepared_credit)
            if original.name != "creditcard.csv" or not original.is_file():
                raise ValueError("Supply an existing original file named creditcard.csv.")
            if original.stat().st_size > MAX_DOWNLOAD:
                raise ValueError("Prepared Credit Fraud file exceeds the bounded source size.")
            _allocated_cpu_context(cpus)
            shutil.copyfile(original, stage / original.name)
            retrievals.append({"mode": "user_prepared_copy", "claimed_source_url": spec["claimed_source"],
                               "authority_verification": "pending; content hash/count do not prove official origin"})
        elif name == "dry_bean":
            archive = stage / "dry+bean+dataset.zip"
            retrievals.append(_download(DRY_BEAN_URL, archive, limit=MAX_ARCHIVE, cpus=cpus))
            _extract_bean(archive, stage / "Dry_Bean_Dataset.xlsx", cpus=cpus)
        else:
            for filename, url in spec["urls"].items():
                retrievals.append(_download(url, stage / filename, limit=MAX_DOWNLOAD, cpus=cpus))
        hashes, counts = {}, {}
        for filename, expected_count in spec["rows"].items():
            path = stage / filename
            hashes[filename] = _sha256(path)
            counts[filename] = _rows(path, columns=spec["columns"], header=spec.get("header", True), adult_test=filename == "adult.test", cpus=cpus)
            if counts[filename] != expected_count:
                raise ValueError(f"{filename}: expected full {expected_count} records; observed {counts[filename]}.")
            if expected_hashes is not None and hashes[filename] != expected_hashes[filename]:
                raise ValueError(f"{filename}: changed from the expected immutable local source hash.")
        if name == "compas" and hashes["propublica_data_for_fairml.csv"] != COMPAS_SHA256:
            raise ValueError("Pinned fairml COMPAS source SHA256 mismatch.")
        receipt = {"receipt_version": 1, "dataset": name,
                   "acquired_at_utc": datetime.now(timezone.utc).isoformat(), "execution": context,
                   "source_sha256": hashes, "observed_rows": counts, "expected_full_rows": spec["rows"],
                   "row_count_verification": "matched full declared record counts; not proof of source permission",
                   "retrievals": retrievals, "terms_verification": "pending",
                   "source_authority_verification": "pending", "coverage_claim": "not established by acquisition alone"}
        if "uci_page" in spec:
            evidence = stage / "publisher-terms.html"
            observed_terms = _download(spec["uci_page"], evidence, limit=MAX_ARCHIVE, cpus=cpus)
            html = evidence.read_text(encoding="utf-8").lower().replace('\\/', '/')
            if "creativecommons.org/licenses/by/4.0" not in html:
                raise RuntimeError("Current official UCI page does not expose the expected CC BY 4.0 statement; do not approve silently.")
            receipt.update({"source_authority_verification": "retrieved from declared official UCI HTTPS endpoint",
                            "terms_verification": "publisher CC BY 4.0 statement observed; retain attribution and identify changes",
                            "permitted_use": "research_benchmark",
                            "provenance_urls": [*spec["urls"].values(), spec["uci_page"]],
                            "terms_evidence": [spec["uci_page"], CC_BY_URL],
                            "terms_page_observation": observed_terms})
        elif name == "compas":
            receipt.update({"source_authority_verification": "exact pinned fairml processed artifact hash matched",
                            "source_revision": FAIRML_REVISION,
                            "terms_verification": "pending separate third-party data rights; software MIT alone is insufficient"})
        # Approval fields deliberately remain absent for COMPAS/prepared Kaggle.
        with (stage / "receipt.json").open("x") as stream:
            json.dump(receipt, stream, indent=2)
            stream.write("\n")
        _allocated_cpu_context(cpus)
        # New destination only: existing local receipt history is immutable.
        stage.rename(final)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=SOURCES, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--cpus", type=int, required=True)
    parser.add_argument("--prepared-credit", type=Path)
    parser.add_argument("--expected-receipt", type=Path,
                        help="Require byte identity with this previous acquisition receipt.")
    args = parser.parse_args()
    hashes = None
    if args.expected_receipt:
        old = json.loads(args.expected_receipt.read_text())
        if old.get("dataset") != args.dataset:
            parser.error("Expected receipt belongs to another dataset.")
        hashes = old["source_sha256"]
    receipt = acquire_source(args.dataset, args.output_root, cpus=args.cpus,
                             prepared_credit=args.prepared_credit, expected_hashes=hashes)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
