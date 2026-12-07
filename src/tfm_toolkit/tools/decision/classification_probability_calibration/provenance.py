"""Separate reproducible model configuration from the current compute identity."""
import os
import re

RUN_IDENTITY_FIELDS = frozenset(("job_id", "request_id", "scheduler_job_id", "job_identity_source"))


def job_identity(request_id=None, environ=None):
    """Record managed-container identity without assuming Slurm env forwarding."""
    environ = os.environ if environ is None else environ
    inherited = environ.get("NUMS_REQUEST_ID")
    for value in (request_id, inherited):
        if value is not None and (not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{32}", value)):
            raise ValueError("Expected the exact 32-character Studio request ID.")
    if request_id and inherited and request_id != inherited:
        raise ValueError("Explicit and inherited Studio request IDs disagree.")
    request_id = request_id or inherited
    scheduler_id = environ.get("SLURM_JOB_ID")
    if not scheduler_id and not request_id:
        raise RuntimeError("Supply --request-id when the managed job omits scheduler identity.")
    return {"job_id": scheduler_id or f"request:{request_id}",
            "request_id": request_id,
            "scheduler_job_id": scheduler_id,
            "job_identity_source": "SLURM_JOB_ID" if scheduler_id else "Studio request ID"}


def stable_provenance(provenance):
    """Freeze model/data/runtime settings while allowing a new compute request."""
    return {key: value for key, value in provenance.items() if key not in RUN_IDENTITY_FIELDS}


def runtime_provenance(provenance, environ=None):
    """Keep current authoritative environment identity on each attempted split."""
    environ = os.environ if environ is None else environ
    result = dict(provenance)
    request = environ.get("NUMS_REQUEST_ID") or result.get("request_id")
    if request or environ.get("SLURM_JOB_ID"):
        result.update(job_identity(request, environ))
    return result
