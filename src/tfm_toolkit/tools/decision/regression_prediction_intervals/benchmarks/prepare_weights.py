"""Download one pinned research checkpoint into private worker scratch."""
import hashlib
import json
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

config=json.loads(Path(sys.argv[1]).read_text())
root=Path(sys.argv[2])
backend=config["backend"]
repo="nvidia/Kumo-Tabular" if backend=="kumo" else "Prior-Labs/tabpfn_3_5"
filename="small/regressor.pt" if backend=="kumo" else "tabpfn-v3.5-20260909.safetensors"
path=Path(hf_hub_download(repo,filename,revision=config["checkpoint_revision"],cache_dir=root/"hub"))
digest=hashlib.sha256()
with path.open("rb") as stream:
    for block in iter(lambda:stream.read(1024*1024),b""):
        digest.update(block)
if digest.hexdigest()!=config["checkpoint_sha256"]:
    raise ValueError("Downloaded checkpoint differs from pinned checksum.")
if path != root/config["checkpoint_file"]:
    raise ValueError("Unexpected checkpoint cache layout.")
if backend=="kumo":
    # SDM resolves this SDK-pinned tag. Keep it frozen to the audited commit,
    # then perform all model inference with HF_HUB_OFFLINE=1.
    ref=root/"hub/models--nvidia--Kumo-Tabular/refs/v1.0.1"
    ref.parent.mkdir(parents=True,exist_ok=True)
    ref.write_text(config["checkpoint_revision"])
print(json.dumps({"repo":repo,"revision":config["checkpoint_revision"],"sha256":digest.hexdigest()}),flush=True)
