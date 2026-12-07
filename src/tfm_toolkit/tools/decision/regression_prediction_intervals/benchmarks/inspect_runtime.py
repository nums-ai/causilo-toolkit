"""Record the actual selected interpreter's packages without GPU inference."""
import importlib.metadata as metadata
import json
import os
import sys
from pathlib import Path

packages={}
for name in ("causilo","structured-data-models","tabpfn","pyarrow","skrub","pydantic","pydantic-settings","lightgbm","torch","numpy","pandas","scipy","scikit-learn","safetensors","huggingface-hub","psutil","MAPIE"):
    try:packages[name]=metadata.version(name)
    except metadata.PackageNotFoundError:packages[name]=None
result={"python":sys.version,"executable":sys.executable,"packages":packages,
        "resolved_distributions":{name:metadata.version(name) for name in sorted({
            d.metadata["Name"] for d in metadata.distributions() if d.metadata.get("Name")})},
        "source_commit":os.environ.get("TFM_SOURCE_COMMIT"),"request_id":os.environ.get("TFM_REQUEST_ID"),
        "slurm_job_id":os.environ.get("SLURM_JOB_ID"),"cpu_affinity":sorted(os.sched_getaffinity(0))}
Path(sys.argv[1]).write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result),flush=True)
