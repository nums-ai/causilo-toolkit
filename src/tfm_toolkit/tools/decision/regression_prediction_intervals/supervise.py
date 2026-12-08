"""Bound this capture's process group without changing CUDA virtual mappings."""

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path


def group_rss_bytes(group):
    total=0
    for folder in Path("/proc").iterdir():
        if not folder.name.isdigit():continue
        try:
            stat=(folder/"stat").read_text()
            fields=stat[stat.rfind(")")+2:].split()
            if int(fields[2])!=group:continue
            for line in (folder/"status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    total+=int(line.split()[1])*1024
                    break
        except (OSError,ValueError,IndexError):
            continue
    return total


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds",type=int,required=True)
    parser.add_argument("--rss-gib",type=int,required=True)
    parser.add_argument("--audit",type=Path,required=True)
    parser.add_argument("command",nargs=argparse.REMAINDER)
    args=parser.parse_args()
    command=args.command[1:] if args.command[:1]==["--"] else args.command
    if not command or args.seconds<=0 or args.rss_gib<=0:
        parser.error("A command and positive resource limits are required.")
    if not Path("/proc").is_dir():
        parser.error("The resource supervisor requires a Linux worker with /proc.")
    if hasattr(os,"sched_getaffinity"):
        os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
    process=subprocess.Popen(command,start_new_session=True)
    start=time.monotonic();peak=0;reason="exited"
    while process.poll() is None:
        peak=max(peak,group_rss_bytes(process.pid))
        if time.monotonic()-start>args.seconds:reason="walltime_limit"
        elif peak>args.rss_gib*1024**3:reason="rss_limit"
        else:
            time.sleep(1)
            continue
        try:os.killpg(process.pid,signal.SIGTERM)
        except ProcessLookupError:pass
        try:process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:os.killpg(process.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            process.wait()
        break
    args.audit.parent.mkdir(parents=True,exist_ok=True)
    args.audit.write_text(json.dumps({"reason":reason,"exit_code":process.returncode,
        "elapsed_seconds":time.monotonic()-start,"peak_sampled_group_rss_bytes":peak,
        "rss_budget_gib":args.rss_gib,"walltime_budget_seconds":args.seconds,
        "cpu_affinity":sorted(os.sched_getaffinity(0)),"rss_sample_seconds":1},indent=2)+"\n")
    raise SystemExit(process.returncode if reason=="exited" and process.returncode>=0 else 124)


if __name__=="__main__":main()
