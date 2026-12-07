"""Run the fixed eight-case Diamonds cohort inside one allocated NUMS Pool node.

This controller does not allocate resources or submit jobs. A complete process
receipt establishes execution only, never the full benchmark success criterion.
Each invocation requires a fresh output directory; failed work is not restarted.
"""

import argparse
import functools
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import uuid


LICENSE = "https://github.com/tidyverse/ggplot2/blob/main/LICENSE.md"
BENCHMARK_TIMEOUT = 84000
REGISTRY = Path("/opt/tabular-eval/runtime/registry.json")
PROBE = "import json, torch; print(json.dumps({'cuda_available': torch.cuda.is_available(), 'device_count': torch.cuda.device_count()}))"
CASES = tuple({"name": f"causilo-r0f{fold}-k{k}", "backend": "causilo", "fold": fold, "k": k}
              for fold in (0, 1) for k in (256, 512, 1024)) + (
    {"name": "kumo-r0f0-k1024", "backend": "kumo", "fold": 0, "k": 1024},
    {"name": "tabpfn-r0f0-k1024", "backend": "tabpfn", "fold": 0, "k": 1024})


def _write(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _absolute(value, name):
    value = str(value)
    if not Path(value).is_absolute():
        raise ValueError(f"{name} must be an absolute path.")
    return value


def registered_model_python(registry=REGISTRY):
    data = json.loads(Path(registry).read_text())
    runtime = data.get("beyondarena", data.get("tabarena"))
    if not isinstance(runtime, dict) or not runtime.get("python"):
        raise ValueError("Registered runtime lacks its BeyondArena model Python.")
    return _absolute(runtime["python"], "Model Python")


def _gpus(env):
    raw = env.get("CUDA_VISIBLE_DEVICES")
    mapping = raw.split(",") if raw is not None else [str(i) for i in range(8)]
    if (len(mapping) != 8 or any(not token or token != token.strip() or token == "-1" for token in mapping)
            or len(set(mapping)) != 8):
        raise ValueError("Require exactly eight distinct CUDA_VISIBLE_DEVICES entries, or an unset mapping for 0..7.")
    return mapping


def _affinity():
    try:
        return sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return None


def _cpu_sets(available):
    if available is None:
        return [None] * 8
    cpus = list(available)
    if any(isinstance(cpu, bool) or not isinstance(cpu, int) or cpu < 0 for cpu in cpus):
        raise ValueError("Allocated CPU affinity must contain nonnegative integer CPU IDs.")
    cpus = sorted(set(cpus))
    if len(cpus) < 8:
        raise ValueError("Allocated CPU affinity must provide at least one CPU for each of eight children.")
    # Each child receives disjoint CPUs; leave excess CPUs unused above 13/child.
    cpus = cpus[:8 * 13]
    return [cpus[i::8] for i in range(8)]


def _set_affinity(cpus):
    os.sched_setaffinity(0, set(cpus))


def _stop(processes, *, signal_group, clock):
    """Terminate only groups created by this invocation, with one shared grace."""
    for process in processes:
        try:
            signal_group(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = clock() + 10
    for process in processes:
        try:
            process.wait(timeout=max(0.01, deadline - clock()))
        except subprocess.TimeoutExpired:
            pass
        # A terminal leader can leave descendants behind in its owned group.
        try:
            signal_group(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)


def run_cohort(source_commit, output_root, *, model_python, controller_python=None,
               worker_script=None, case_timeout=BENCHMARK_TIMEOUT, env=None, scratch_root=None,
               probe_runner=subprocess.run, process_factory=subprocess.Popen,
               affinity_getter=_affinity, signal_group=os.killpg,
               clock=time.monotonic, sleep=time.sleep):
    """Launch all eight cases, retain every terminal state, and return the receipt.

    Inputs target an already allocated eight-GPU node. Dependency hooks permit
    small fake-process tests without importing torch or starting real workers.
    Temporary downloads stay in a unique scratch session outside output_root;
    the controller records scratch paths but never copies or deletes their data.
    Nonzero child exits do not cancel independent cases. Launch/controller errors
    and interrupts terminate all still-owned groups and preserve their receipts.
    """
    if not isinstance(source_commit, str) or not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise ValueError("Expected a frozen 40-character lowercase source commit.")
    if (isinstance(case_timeout, bool) or not isinstance(case_timeout, int)
            or not 1 <= case_timeout <= BENCHMARK_TIMEOUT):
        raise ValueError("case_timeout must be within 1..84000 seconds, including setup.")
    output = Path(_absolute(output_root, "Output root"))
    model_python = _absolute(model_python, "Model Python")
    controller_python = _absolute(controller_python or sys.executable, "Controller Python")
    worker = Path(_absolute(worker_script or Path(__file__).with_name("portable_large_pool.py"), "Worker script"))
    environment = dict(os.environ if env is None else env)
    scratch_base = Path(_absolute(scratch_root if scratch_root is not None else environment.get("TMPDIR", "/tmp"), "Scratch root"))
    if scratch_base.resolve().is_relative_to(output.resolve()):
        raise ValueError("Scratch root must be outside the output root to avoid retaining datasets/model weights as results.")
    scratch = scratch_base / f"context-pool-cohort-{uuid.uuid4().hex}"
    mapping = _gpus(environment)
    cpu_sets = _cpu_sets(affinity_getter())
    output.mkdir(parents=True, exist_ok=False)
    receipt = {"schema_version": 1, "source_commit": source_commit,
        "scope": "eight-official-diamonds-cases-not-full-gate", "full_success_verified": False,
        "case_timeout_seconds": case_timeout, "benchmark_timeout_seconds": BENCHMARK_TIMEOUT,
        "gpu_mapping": mapping, "model_python": model_python, "controller_python": controller_python,
        "scratch_root": str(scratch), "scratch_base": str(scratch_base),
        "status": "probing", "cases": []}
    for index, spec in enumerate(CASES):
        relative = Path("cases") / spec["name"]
        argv = [controller_python, "-I", str(worker), "--backend", spec["backend"],
            "--k", str(spec["k"]), "--dataset", "diamonds", "--repeat", "0", "--fold", str(spec["fold"]),
            "--license", LICENSE, "--code-revision", source_commit,
            "--benchmark-timeout", str(BENCHMARK_TIMEOUT)]
        cpus = cpu_sets[index]
        receipt["cases"].append({**spec, "source_commit": source_commit, "dataset": "diamonds", "repeat": 0,
            "license": LICENSE, "argv": argv, "gpu": mapping[index], "cpu_affinity": cpus,
            "cpu_budget": len(cpus) if cpus is not None else None, "status": "planned", "elapsed_seconds": 0.0,
            "scratch_path": str(scratch / spec["name"]),
            "artifact_relative_path": str(relative / "results"), "worker_log": str(relative / "worker.log")})
    path = output / "cohort.json"
    save = lambda: _write(path, receipt)
    save()
    probe_env = {**environment, "CUDA_VISIBLE_DEVICES": ",".join(mapping)}
    probe_argv = [model_python, "-I", "-c", PROBE]
    receipt["gpu_probe"] = {"argv": probe_argv, "timeout_seconds": 30, "log": "gpu-probe.log"}
    processes, logs = [], []
    start = clock()
    try:
        probe = probe_runner(probe_argv, env=probe_env, capture_output=True, text=True, timeout=30)
        (output / "gpu-probe.log").write_text((probe.stdout or "") + (probe.stderr or ""))
        receipt["gpu_probe"]["returncode"] = probe.returncode
        observed = json.loads(probe.stdout)
        receipt["gpu_probe"]["observed"] = observed
        if (probe.returncode != 0 or observed.get("cuda_available") is not True
                or type(observed.get("device_count")) is not int or observed["device_count"] != 8):
            raise ValueError("Registered model Python must confirm exactly eight available CUDA GPUs.")
        receipt["status"] = "launching"
        scratch.mkdir(parents=True, exist_ok=False)
        for index, case in enumerate(receipt["cases"]):
            directory = output / Path(case["artifact_relative_path"]).parent
            temporary, results = Path(case["scratch_path"]), directory / "results"
            temporary.mkdir()
            results.mkdir(parents=True)
            argv = case["argv"]
            cpus = case["cpu_affinity"]
            child_env = {**environment, "CUDA_VISIBLE_DEVICES": mapping[index],
                "TMPDIR": str(temporary), "NUMS_RESULT_DIR": str(results), "RESULT_DIR": str(results),
                "OMP_NUM_THREADS": "6", "MKL_NUM_THREADS": "6", "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "6"}
            case["status"] = "launching"
            save()
            log = (directory / "worker.log").open("xb")
            logs.append(log)
            options = {"env": child_env, "stdout": log, "stderr": subprocess.STDOUT,
                       "start_new_session": True, "cwd": str(worker.parents[5])}
            if cpus is not None:
                options["preexec_fn"] = functools.partial(_set_affinity, cpus)
            process = process_factory(argv, **options)
            processes.append((process, case, clock()))
            case.update(pid=process.pid, status="running")
            save()
        receipt["status"] = "running"
        save()
        remaining = list(processes)
        while remaining:
            for entry in list(remaining):
                process, case, launched = entry
                elapsed = clock() - launched
                code = process.poll()
                if code is not None:
                    if code != 0:
                        _stop([process], signal_group=signal_group, clock=clock)
                    case.update(status="complete" if code == 0 else "failed", returncode=code, elapsed_seconds=elapsed)
                    remaining.remove(entry)
                    save()
                elif elapsed >= case_timeout:
                    _stop([process], signal_group=signal_group, clock=clock)
                    case.update(status="timeout", returncode=process.poll(), elapsed_seconds=clock() - launched)
                    remaining.remove(entry)
                    save()
            if remaining:
                sleep(0.2)
        receipt["status"] = "complete" if all(case["status"] == "complete" for case in receipt["cases"]) else "failed"
    except BaseException as error:
        # Entries with terminal leaders may still own descendants; stop only the
        # invocation's groups, never scheduler jobs or unrelated process IDs.
        owned = [process for process, case, _ in processes if case["status"] == "running"]
        try:
            _stop(owned, signal_group=signal_group, clock=clock)
        finally:
            for process, case, launched in processes:
                if case["status"] == "running":
                    case.update(status="interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "cancelled",
                                returncode=process.poll(), elapsed_seconds=clock() - launched)
            for case in receipt["cases"]:
                if case["status"] in ("launching", "planned"):
                    case["status"] = "launch_failed" if case["status"] == "launching" else "not_launched"
            receipt.update(status="interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "controller_failed",
                           error=f"{type(error).__name__}: {error}")
            receipt["elapsed_seconds"] = clock() - start
            save()
        raise
    finally:
        for log in logs:
            log.close()
    receipt["elapsed_seconds"] = clock() - start
    save()
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-revision", required=True)
    parser.add_argument("--case-timeout", type=int, default=BENCHMARK_TIMEOUT)
    parser.add_argument("--output-root")
    parser.add_argument("--scratch-root", help="Allocated scratch base outside results; defaults to TMPDIR or /tmp.")
    parser.add_argument("--controller-python", default=sys.executable)
    parser.add_argument("--model-python")
    args = parser.parse_args()
    result_root = Path(os.environ.get("NUMS_RESULT_DIR", os.environ.get("RESULT_DIR", "/results")))
    def interrupted(signum, frame):
        raise SystemExit(128 + signum)

    previous_term = signal.signal(signal.SIGTERM, interrupted)
    try:
        receipt = run_cohort(args.code_revision, args.output_root or result_root / "context-pool-cohort",
            model_python=args.model_python or registered_model_python(), controller_python=args.controller_python,
            case_timeout=args.case_timeout, scratch_root=args.scratch_root)
    finally:
        signal.signal(signal.SIGTERM, previous_term)
    if receipt["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
