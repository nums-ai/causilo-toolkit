"""Run CPU validation inside an existing bounded Linux cgroup and retain evidence.

Launch this module through a time-limited user service with explicit CPUQuota,
MemoryMax and TasksMax. It refuses unbounded CPU/memory execution. It never
requests GPUs or changes scheduler/service state.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import subprocess
from time import perf_counter


def cgroup_path():
    lines = Path("/proc/self/cgroup").read_text().splitlines()
    unified = [line.split(":", 2)[2] for line in lines if line.startswith("0::")]
    if len(unified) != 1:
        raise RuntimeError("This audit requires a unified Linux cgroup.")
    return Path("/sys/fs/cgroup") / unified[0].lstrip("/")


def write(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("Supply a CPU validation command after --.")
    group = cgroup_path()
    cpu_max = (group / "cpu.max").read_text().strip()
    memory_max = (group / "memory.max").read_text().strip()
    pids_max = (group / "pids.max").read_text().strip()
    if cpu_max.split()[0] == "max" or memory_max == "max" or pids_max == "max":
        raise RuntimeError("CPU, memory and task limits must be explicit before running an audit.")
    metadata = dict(execution_mode="bounded_remote_cpu_cgroup", host=platform.node(),
        started_at_UTC=datetime.now(timezone.utc).isoformat(),
        python=platform.python_version(), cpu_max=cpu_max, memory_max_bytes=int(memory_max),
        pids_max=int(pids_max), cgroup=str(group), command=command,
        toolkit_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        unit=os.environ.get("TFM_CPU_UNIT"), state="running")
    write(args.metadata, metadata)
    started = perf_counter()
    result = subprocess.run(command, check=False)
    metadata.update(state="complete" if result.returncode == 0 else "failed",
                    exit_code=result.returncode, elapsed_seconds=perf_counter() - started,
                    finished_at_UTC=datetime.now(timezone.utc).isoformat())
    for filename in ("memory.peak", "memory.events", "cpu.stat"):
        file = group / filename
        metadata[filename.replace(".", "_")] = file.read_text().strip() if file.exists() else None
    write(args.metadata, metadata)
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
