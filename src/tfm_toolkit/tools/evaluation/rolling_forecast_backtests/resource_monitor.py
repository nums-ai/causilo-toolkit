"""Scenario-local own-process RSS measurement, without child/GPU scans.

Linux 4.0+ permits resetting VmHWM to current RSS by writing 5 to
/proc/self/clear_refs. This is a kernel-reported high water mark, NOT an exact
physical-memory measurement: Linux documents asynchronous RSS accounting.
See https://man7.org/linux/man-pages/man5/proc_pid_clear_refs.5.html and
https://docs.kernel.org/filesystems/proc.html#process-specific-subdirectories .
Fallback sampling is approximate and can miss peaks between samples.
Resetting the mm high-water counter can also affect Linux ru_maxrss readbacks;
do not treat later ru_maxrss as an untouched process-lifetime peak.
"""

from copy import deepcopy
import math
import os
from pathlib import Path
import platform
import re
import threading
from time import perf_counter


_ACTIVE = threading.Lock()
_RESET_TOLERANCE_BYTES = 1024*1024


def _proc_status():
    result = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        pieces = line.split()
        if pieces and pieces[0] in ("VmRSS:","VmHWM:"):
            if len(pieces) != 3 or not pieces[1].isdigit() or pieces[2] != "kB" or pieces[0] in result:
                raise ValueError("Invalid own-process proc RSS fields.")
            result[pieces[0]] = int(pieces[1])*1024
    if set(result) != {"VmRSS:","VmHWM:"}:
        raise ValueError("Own-process VmRSS/VmHWM fields are unavailable.")
    return dict(rss=result["VmRSS:"],hwm=result["VmHWM:"])


def _reset_hwm():
    if Path("/proc/self/clear_refs").write_text("5\n") != 2:
        raise OSError("Short write while resetting own-process VmHWM.")


def _psutil_reader(pid):
    import psutil
    process = psutil.Process(pid)
    return lambda:process.memory_info().rss


class ScenarioMemoryMonitor:
    """Measure one nonoverlapping scenario; inspect ``result`` after context exit.

    Absolute RSS includes allocations retained from setup and all threads in the
    current process. It excludes children, GPU memory and cgroup/kernel caches.
    The monitor never reads other PIDs or resets another process's counters.
    Process-wide high-water state makes nesting/concurrent monitors unsupported.
    The sampling thread, when needed, stores only a count and maximum.
    A hard process exit/kill cannot produce a context-exit result; use separate
    scheduler/cgroup accounting for that case.
    """

    def __init__(self, sample_interval=.02):
        if (type(sample_interval) not in (int,float) or not math.isfinite(sample_interval)
                or not 0 < sample_interval <= threading.TIMEOUT_MAX):
            raise ValueError("sample_interval must be finite, positive and supported by threading.")
        self.sample_interval = float(sample_interval)
        self._state,self._result = "new",None
        self._thread,self._reader,self._stop = None,None,threading.Event()
        self._samples,self._peak,self._start_rss,self._end_rss = 0,None,None,None
        self._errors = []
        self._kernel = False
        self._before,self._after = None,None
        self._reset_status = "not_attempted"
        self._owned = False

    @property
    def result(self):
        if self._state != "finished":
            raise RuntimeError("Memory result is available only after context exit.")
        return deepcopy(self._result)

    def _sample(self):
        value = self._reader()
        if type(value) is not int or value < 0:
            raise ValueError("Own-process RSS sample must be a nonnegative byte count.")
        self._samples += 1
        self._peak = value if self._peak is None else max(self._peak,value)
        return value

    def _sampling_loop(self):
        while not self._stop.wait(self.sample_interval):
            try:
                self._sample()
            except Exception as error:
                self._errors.append(type(error).__name__+": "+str(error))
                return

    def __enter__(self):
        if self._state != "new":
            raise RuntimeError("A scenario memory monitor is single-use.")
        if not _ACTIVE.acquire(blocking=False):
            raise RuntimeError("Scenario memory monitors cannot overlap in one process.")
        self._owned,self._state,self._pid = True,"running",os.getpid()
        self._started = perf_counter()
        try:
            release = re.match(r"^(\d+)\.(\d+)",platform.release())
            if platform.system() == "Linux" and release and tuple(map(int,release.groups())) >= (4,0):
                try:
                    self._before = _proc_status()
                    self._start_rss = self._before["rss"]
                    _reset_hwm()
                    self._after = _proc_status()
                    baseline = max(self._before["rss"],self._after["rss"])
                    if not self._after["rss"] <= self._after["hwm"] <= baseline+_RESET_TOLERANCE_BYTES:
                        raise ValueError("Post-reset VmHWM is not consistent with current RSS.")
                    self._start_rss = self._after["rss"]
                    self._reset_status,self._kernel = "succeeded_consistent",True
                except Exception as error:
                    self._reset_status = "unavailable_or_unverified"
                    self._reset_error = type(error).__name__+": "+str(error)
            else:
                self._reset_status = "not_attempted_non_linux_or_pre_4_kernel"
            if not self._kernel:
                try:
                    self._reader = _psutil_reader(self._pid)
                    self._start_rss = self._sample()  # Always sample before the body.
                    self._thread = threading.Thread(target=self._sampling_loop,daemon=True,name="scenario-rss")
                    self._thread.start()
                except Exception as error:
                    self._errors.append(type(error).__name__+": "+str(error))
            return self
        except BaseException:
            self._state = "failed_to_enter"
            self._stop.set()
            _ACTIVE.release()
            self._owned = False
            raise

    def __exit__(self, kind, value, traceback):
        if self._state != "running":
            return False
        complete = True
        method = "linux_proc_reset_vmhwm" if self._kernel else "psutil_rss_sampling"
        try:
            if os.getpid() != self._pid:
                raise RuntimeError("Scenario monitor crossed a fork/process boundary.")
            if self._kernel:
                end = _proc_status()
                self._end_rss = end["rss"]
                if end["hwm"] < end["rss"] or end["hwm"] < self._after["hwm"]:
                    raise ValueError("Kernel RSS high-water counter became inconsistent or was reset externally.")
                self._peak = end["hwm"]
            else:
                self._stop.set()
                if self._thread is not None and self._thread.ident is not None:
                    self._thread.join(timeout=1.)
                    if self._thread.is_alive():
                        raise RuntimeError("RSS sampling thread did not stop within one second.")
                if self._reader is not None:
                    self._end_rss = self._sample()  # Always include the endpoint.
                complete = bool(self._samples >= 2 and not self._errors)
        except Exception as error:
            complete = False
            self._errors.append(type(error).__name__+": "+str(error))
            if self._kernel:
                # A sampler cannot retroactively recover a failed final HWM read.
                self._peak = None
                method = "unavailable_kernel_end_read"
        finally:
            self._stop.set()
            limitations = ["Own-process absolute RSS only; child processes, GPU memory and cgroup/kernel caches are excluded.",
                "Retained setup allocations and all current-process threads are included; this is not incremental allocation size.",
                "Monitor bookkeeping is included; uncoordinated external resets can invalidate kernel high-water measurement."]
            if self._kernel:
                limitations.append("Kernel-reported VmHWM/VmRSS use asynchronous RSS accounting and are not exact physical-memory measurements.")
                limitations.append("Resetting this high-water counter can affect subsequent Linux ru_maxrss; it is not an untouched lifetime peak.")
            else:
                limitations.append("Sampling is approximate, may miss short peaks, and is subject to thread scheduling; samples are a lower bound.")
                if self._samples == 0:
                    method = "unavailable"
            self._result = dict(method=method,measurement_complete=complete,peak_rss_bytes=self._peak,
                current_start_bytes=self._start_rss,current_end_bytes=self._end_rss,reset_status=self._reset_status,
                reset_error=getattr(self,"_reset_error",None),reset_before=self._before,reset_after=self._after,
                reset_validation_tolerance_bytes=_RESET_TOLERANCE_BYTES if self._kernel else None,
                sampling_approximate=not self._kernel,sample_interval_seconds=None if self._kernel else self.sample_interval,
                samples=self._samples,errors=list(self._errors),limitations=limitations,
                own_process_pid=self._pid,elapsed_seconds=perf_counter()-self._started,
                scenario_exception=None if kind is None else kind.__name__)
            self._state = "finished"
            if self._owned:
                self._owned = False
                _ACTIVE.release()
        return False
