"""Record staged source identity and remote execution receipts explicitly."""

import hashlib
import os
from pathlib import Path
import re
import subprocess


def python_source_identity(package_root=None):
    """Hash relative Python source paths and bytes, independent of mount paths."""
    root = Path(package_root) if package_root else Path(__file__).resolve().parents[3]
    digest = hashlib.sha256()
    files = sorted(root.rglob("*.py"))
    if not files:
        raise ValueError("No Python source files found for fingerprinting.")
    for path in files:
        data = path.read_bytes()
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(len(data).to_bytes(8, "little"))
        digest.update(data)
    return {"python_source_sha256": digest.hexdigest(), "python_source_files": len(files)}


def verify_source(commit, expected_sha256=None):
    """Validate local Git when present; staged code also needs an expected hash.

    NUMS source bundles need not include .git. In that case the request receipt
    is the authority for the commit and this independently verifies code bytes.
    """
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Record the full 40-character source Git commit.")
    identity = python_source_identity()
    if expected_sha256 is not None and identity["python_source_sha256"] != expected_sha256:
        raise ValueError("Staged Python source differs from the pre-submission fingerprint.")
    root = next((p for p in Path(__file__).resolve().parents if (p / ".git").exists()), None)
    if root:
        actual = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"], text=True).strip()
        if actual != commit or dirty:
            raise ValueError("Benchmark must use the declared clean Git checkout.")
        verification = "clean_git_checkout_and_python_fingerprint"
    else:
        if expected_sha256 is None:
            raise ValueError("A staged source bundle requires --source-sha256 from the committed checkout.")
        verification = "python_fingerprint_matches; commit_requires_scheduler_receipt"
    return {"commit": commit, **identity, "source_verification": verification}


def execution_identity(target="studio", request_id=None):
    """Use Slurm identity for Studio and a declared NUMS receipt ID for Pool.

    The Pool request ID is checked against its scheduler receipt by the lead;
    setting an environment variable alone is not an acceptance proof.
    """
    slurm_id = os.environ.get("SLURM_JOB_ID")
    receipt = bool(request_id and re.fullmatch(r"[0-9a-f]{32}", request_id))
    output = os.environ.get("RESULT_DIR") or os.environ.get("NUMS_RESULT_DIR")
    if target == "studio":
        if not slurm_id and not (receipt and output and Path(output).is_dir()):
            raise RuntimeError("Studio requires Slurm identity or a managed NUMS request receipt and result mount.")
    elif target == "pool":
        if not receipt:
            raise ValueError("Pool execution requires the exact NUMS request ID.")
        if not output or not Path(output).is_dir():
            raise RuntimeError("Pool execution requires its persistent RESULT_DIR mount.")
    else:
        raise ValueError("Execution target must be studio or pool.")
    return {"execution_target": target, "job_id": slurm_id,
            "request_id": request_id,
            "identity_verification": "slurm_environment" if slurm_id else "scheduler_receipt_required"}
