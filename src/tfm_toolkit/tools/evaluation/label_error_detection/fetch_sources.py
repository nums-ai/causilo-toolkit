"""Acquire declared original sources inside an allocated remote CPU job only.

No models, authentication, or license acceptance. UCI receipts record an
observed publisher CC BY 4.0 statement; unresolved sources remain unapproved.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
from http.client import HTTPException
from importlib.resources import files
import json
import os
from pathlib import Path
import platform
import re
import shutil
import tempfile
from urllib.parse import urlparse, urlunparse
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener, urlopen
import zipfile

from ._execution import worker_context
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
KAGGLE_METADATA_URL = "https://www.kaggle.com/api/v1/datasets/view/mlg-ulb/creditcardfraud"
KAGGLE_DOWNLOAD_URL = "https://www.kaggle.com/api/v1/datasets/download/mlg-ulb/creditcardfraud?datasetVersionNumber=3"
KAGGLE_OBJECT_PATH = "/kaggle-data-sets/310/23498/bundle/archive.zip"
KAGGLE_LICENSE = "Database: Open Database, Contents: Database Contents"
KAGGLE_CSV_BYTES = 150828752
MAX_KAGGLE_ARCHIVE = 128 * 1024 * 1024
MAX_KAGGLE_METADATA = 2 * 1024 * 1024
ODBL_URL = "https://opendatacommons.org/licenses/odbl/1-0/"
DBCL_URL = "https://opendatacommons.org/licenses/dbcl/1-0/"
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
    return worker_context(cpus)


def _load_source_locks():
    path = files('tfm_toolkit.tools.evaluation.label_error_detection').joinpath('dataset_sources.lock.json')
    if not path.is_file():
        raise ValueError('Required packaged dataset_sources.lock.json is missing; source acquisition cannot disable canonical verification.')
    lock = json.loads(path.read_text())
    if not isinstance(lock, dict) or lock.get('version') != 1 or not isinstance(lock.get('datasets'), dict):
        raise ValueError('Unsupported/malformed repository source lock; do not acquire without its verification.')
    entries = lock['datasets']
    required = {'adult', 'mushrooms', 'car_evaluation', 'dry_bean'}
    if not required.issubset(entries):
        raise ValueError('Repository source lock must retain every established UCI dataset pin.')
    for name, entry in entries.items():
        hashes = entry.get('sha256') if isinstance(entry, dict) else None
        if (name not in SOURCES or not isinstance(hashes, dict) or set(hashes) != set(SOURCES[name]['rows']) or
                any(not isinstance(value, str) or re.fullmatch('[0-9a-f]{64}', value) is None for value in hashes.values()) or
                entry.get('full_source_rows') != SOURCES[name]['rows']):
            raise ValueError('Repository source lock contains malformed hashes or record inventories.')
    return entries


def _canonical_hashes(name, spec):
    entry = _load_source_locks().get(name)
    if entry is None:
        return None
    hashes = entry.get('sha256') if isinstance(entry, dict) else None
    if (not isinstance(hashes, dict) or set(hashes) != set(spec['rows']) or
            any(not isinstance(value, str) or re.fullmatch('[0-9a-f]{64}', value) is None for value in hashes.values()) or
            entry.get('full_source_rows') != spec['rows']):
        raise ValueError('Repository canonical source lock schema/record counts differ from the declared source.')
    return hashes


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


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _kaggle_open(url, *, cpus):
    _allocated_cpu_context(cpus)
    # No environment proxy credentials, cookie jar, auth handlers, credential
    # files, login, clickwrap, or automatic redirect traversal. A publisher-
    # issued signed object URL is an opaque public retrieval capability only.
    opener = build_opener(ProxyHandler({}), _NoRedirect())
    try:
        return opener.open(Request(url, headers={"Accept-Encoding": "identity"}, method="GET"), timeout=60)
    except HTTPError as error:
        if error.code == 302:
            return error
        # Never expose a signed query through exception URLs/tracebacks.
        status = error.code
        error.close()
        raise RuntimeError(f"Official Kaggle acquisition returned HTTP {status}.") from None
    except (URLError, OSError, ValueError, HTTPException, UnicodeError):
        raise RuntimeError("Official Kaggle acquisition connection failed; signed URLs are not logged.") from None


def _stream_kaggle(response, destination, *, limit, cpus):
    _allocated_cpu_context(cpus)
    declared = response.headers.get("Content-Length")
    if declared is not None and (not declared.isdigit() or int(declared) > limit):
        raise ValueError("Official Kaggle response has invalid/oversized Content-Length.")
    total = 0
    try:
        with destination.open("xb") as stream:
            while block := response.read(1024 * 1024):
                total += len(block)
                if total > limit:
                    raise ValueError("Official Kaggle response exceeds bounded download size.")
                stream.write(block)
    except (URLError, OSError, HTTPException):
        raise RuntimeError("Official Kaggle streaming failed; signed URLs are not logged.") from None
    if declared is not None and total != int(declared):
        raise ValueError("Official Kaggle response was truncated or differs from Content-Length.")
    return total


def _extract_credit(archive, destination, *, cpus):
    _allocated_cpu_context(cpus)
    with zipfile.ZipFile(archive) as zipped:
        matches = [item for item in zipped.infolist() if item.filename == "creditcard.csv"]
        if (len(matches) != 1 or matches[0].is_dir() or matches[0].flag_bits & 1 or
                matches[0].file_size != KAGGLE_CSV_BYTES or matches[0].file_size > MAX_DOWNLOAD):
            raise ValueError("Official Kaggle archive needs exactly one unencrypted root creditcard.csv at the pinned size.")
        total = 0
        with zipped.open(matches[0]) as source, destination.open("xb") as target:
            while block := source.read(1024 * 1024):
                total += len(block)
                if total > KAGGLE_CSV_BYTES or total > MAX_DOWNLOAD:
                    raise ValueError("Extracted Credit Fraud CSV exceeds the pinned size.")
                target.write(block)
        if total != KAGGLE_CSV_BYTES:
            raise ValueError("Extracted Credit Fraud CSV differs from the pinned byte count.")


def _official_credit(stage, *, cpus):
    _allocated_cpu_context(cpus)
    metadata_path = stage / "publisher-metadata.json"
    with _kaggle_open(KAGGLE_METADATA_URL, cpus=cpus) as response:
        if response.status != 200 or response.geturl() != KAGGLE_METADATA_URL:
            raise RuntimeError("Official Kaggle metadata must return HTTP200 without redirect.")
        metadata_bytes = _stream_kaggle(response, metadata_path, limit=MAX_KAGGLE_METADATA, cpus=cpus)
    try:
        metadata = json.loads(metadata_path.read_bytes())
    except (ValueError, UnicodeError):
        raise ValueError("Official Kaggle metadata is not valid JSON.") from None
    if (not isinstance(metadata, dict) or metadata.get("ownerRef") != "mlg-ulb" or
            metadata.get("ref") != "mlg-ulb/creditcardfraud" or
            type(metadata.get("currentVersionNumber")) is not int or metadata["currentVersionNumber"] != 3 or
            type(metadata.get("totalBytes")) is not int or metadata["totalBytes"] != KAGGLE_CSV_BYTES or
            metadata.get("licenseName") != KAGGLE_LICENSE or
            not isinstance(metadata.get("versions"), list) or
            not any(isinstance(item, dict) and type(item.get("versionNumber")) is int and
                    item["versionNumber"] == 3 and item.get("status") == "Ready" for item in metadata["versions"])):
        raise ValueError("Official Kaggle owner/version/Ready/size/license identity differs from the frozen source.")
    with _kaggle_open(KAGGLE_DOWNLOAD_URL, cpus=cpus) as response:
        if response.status != 302 or response.geturl() != KAGGLE_DOWNLOAD_URL:
            raise RuntimeError("Expected the exact official version-3 API redirect; no alternate route is accepted.")
        location = response.headers.get("Location", "")
    try:
        target = urlparse(location)
        allowed = (target.scheme == "https" and target.hostname == "storage.googleapis.com" and
                   target.port in (None, 443) and target.path == KAGGLE_OBJECT_PATH and
                   not target.username and not target.password and not target.fragment)
    except ValueError:
        allowed = False
    if not allowed:
        raise RuntimeError("Official Kaggle redirect is outside the pinned HTTPS object authority/path.")
    archive = stage / "archive.zip"
    with _kaggle_open(location, cpus=cpus) as response:
        # A second redirect is never followed, even on the allowed host.
        if response.status != 200 or response.geturl() != location:
            raise RuntimeError("Pinned Kaggle object must return HTTP200 without another redirect.")
        archive_bytes = _stream_kaggle(response, archive, limit=MAX_KAGGLE_ARCHIVE, cpus=cpus)
    _extract_credit(archive, stage / "creditcard.csv", cpus=cpus)
    public_object_url = urlunparse(("https", "storage.googleapis.com", KAGGLE_OBJECT_PATH, "", "", ""))
    return {
        "retrievals": [
            {"mode": "official_anonymous_metadata", "requested_url": KAGGLE_METADATA_URL,
             "resolved_url": KAGGLE_METADATA_URL, "bytes": metadata_bytes, "sha256": _sha256(metadata_path)},
            {"mode": "official_anonymous_versioned_redirect", "requested_url": KAGGLE_DOWNLOAD_URL,
             "resolved_url": public_object_url, "bytes": archive_bytes, "sha256": _sha256(archive),
             "redirect_query": "omitted; signed capability was never recorded"},
        ],
        "archive_sha256": {"archive.zip": _sha256(archive)},
        "publisher_metadata_sha256": _sha256(metadata_path),
        "publisher_identity": {"ownerRef": "mlg-ulb", "ref": "mlg-ulb/creditcardfraud", "version": 3,
                               "version_status": "Ready", "totalBytes": KAGGLE_CSV_BYTES, "licenseName": KAGGLE_LICENSE},
    }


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


def acquire_source(name, output_root, *, cpus, prepared_credit=None, expected_hashes=None, official_credit=False):
    """Acquire one declared source into a new directory with an immutable receipt.

    expected_hashes optionally pins a previous receipt's exact source_sha256.
    Row counts validate coverage, not source authority or permission by themselves.
    """
    context = _allocated_cpu_context(cpus)
    if name not in SOURCES:
        raise ValueError("Unknown declared AQuA source.")
    spec = SOURCES[name]
    canonical = _canonical_hashes(name, spec)
    if canonical is not None and expected_hashes is not None and expected_hashes != canonical:
        raise ValueError("Explicit expected_hashes cannot override the repository canonical source lock.")
    if type(official_credit) is not bool:
        raise ValueError("official_credit must be an explicit Boolean.")
    if official_credit and (name != "credit_fraud" or prepared_credit is not None):
        raise ValueError("official_credit is only for credit_fraud and cannot be combined with prepared_credit.")
    if name == "credit_fraud" and prepared_credit is None and not official_credit:
        raise RuntimeError("Credit Fraud requires explicit official_credit or a user-prepared original version-3 creditcard.csv; no login/terms automation.")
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
        official = None
        if name == "credit_fraud" and official_credit:
            official = _official_credit(stage, cpus=cpus)
            retrievals.extend(official["retrievals"])
        elif name == "credit_fraud":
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
            if canonical is not None and hashes[filename] != canonical[filename]:
                raise ValueError(f"{filename}: canonical repository source SHA256 mismatch.")
            if expected_hashes is not None and hashes[filename] != expected_hashes[filename]:
                raise ValueError(f"{filename}: changed from the expected immutable local source hash.")
        if name == "compas" and hashes["propublica_data_for_fairml.csv"] != COMPAS_SHA256:
            raise ValueError("Pinned fairml COMPAS source SHA256 mismatch.")
        receipt = {"receipt_version": 1, "dataset": name,
                   "acquired_at_utc": datetime.now(timezone.utc).isoformat(), "execution": context,
                   "source_sha256": hashes, "observed_rows": counts, "expected_full_rows": spec["rows"],
                   "canonical_source_sha256": canonical,
                   "canonical_lock_verification": "matched reviewed repository source lock" if canonical is not None else "no repository lock entry; observed snapshot only",
                   "row_count_verification": "matched full declared record counts; not proof of source permission",
                   "retrievals": retrievals, "terms_verification": "pending",
                   "source_authority_verification": "pending", "coverage_claim": "not established by acquisition alone"}
        if official is not None:
            receipt.update({k: v for k, v in official.items() if k != "retrievals"})
            receipt.update({"source_authority_verification": "official anonymous Kaggle version-3 API and exact HTTPS GCS object path observed",
                            "terms_verification": "official publisher metadata declares database ODbL/contents DbCL; retain attribution; no raw redistribution",
                            "permitted_use": "research_benchmark",
                            "publication_scope": "aggregate_results_only; no raw data or per-row records redistributed",
                            "attribution": "Machine Learning Group - ULB / Worldline; official Kaggle mlg-ulb/creditcardfraud version 3",
                            "provenance_urls": [KAGGLE_METADATA_URL, KAGGLE_DOWNLOAD_URL],
                            "terms_evidence": [KAGGLE_METADATA_URL, ODBL_URL, DBCL_URL],
                            "canonical_csv_sha256_known": canonical is not None,
                            "source_hash_status": "matched reviewed repository source lock" if canonical is not None else "observed official retrieval; first local snapshot, not independently canonical CSV hash"})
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
    credit = parser.add_mutually_exclusive_group()
    credit.add_argument("--prepared-credit", type=Path)
    credit.add_argument("--official-credit", action="store_true",
                        help="Explicit anonymous official version-3 acquisition inside the allocated worker only.")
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
                             prepared_credit=args.prepared_credit, expected_hashes=hashes,
                             official_credit=args.official_credit)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
