"""Linux stage supervisor; caller must verify its allocated worker first.

RSS is a polling watchdog, NOT a kernel-hard limit: short spikes, descendants
that escape/reparent between samples, shared-page double counting and GPU memory
are not controlled by it. The authoritative Pool allocation is the outer hard
bound. No RLIMIT_AS is used (CUDA may reserve large virtual address spaces).
Main-thread calls catch SIGINT/SIGTERM. Signals cannot interrupt Python worker
threads; the coordinator routes cancellation through cancel_event for them.
Commands must not daemonize/escape the owned process group. Commands are recorded
verbatim; callers must keep credentials out of command arguments and stage logs.
No environment values are written to receipts.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import platform
import selectors
import signal
import subprocess
import sys
import threading
import time


class _Interrupted(BaseException):
    pass


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _validate(command, cwd, env, log_path, receipt_path, timeout_seconds,
              cpu_ids, memory_mib, log_limit_bytes, poll_seconds, parent_affinity):
    if (not isinstance(command, (list, tuple)) or not command or
            not all(isinstance(arg, str) and arg and '\0' not in arg for arg in command)):
        raise ValueError('Command must be a nonempty argv sequence; no shell is used.')
    cwd = Path(cwd)
    if not cwd.is_absolute() or not cwd.is_dir():
        raise ValueError('cwd must be an existing absolute directory.')
    if not isinstance(env, dict) or not all(isinstance(k, str) and k and '=' not in k and '\0' not in k
                                           and isinstance(v, str) and '\0' not in v for k, v in env.items()):
        raise ValueError('env must be an explicit valid string mapping.')
    if (not isinstance(cpu_ids, (list, tuple, set, frozenset)) or not cpu_ids or
            not all(type(cpu) is int and cpu >= 0 for cpu in cpu_ids) or
            len(cpu_ids) != len(set(cpu_ids)) or not set(cpu_ids) <= set(parent_affinity)):
        raise ValueError('CPU IDs must be unique, nonempty and within actual parent affinity.')
    if (not _positive(timeout_seconds) or not _positive(poll_seconds) or
            type(memory_mib) is not int or memory_mib < 1 or
            type(log_limit_bytes) is not int or log_limit_bytes < 1):
        raise ValueError('Require positive finite time bounds and integer memory/log bounds.')
    paths = [Path(log_path), Path(receipt_path)]
    if any(not p.is_absolute() or not p.parent.is_dir() for p in paths):
        raise ValueError('Output paths must be absolute with existing parent directories.')
    if paths[0].resolve() == paths[1].resolve():
        raise ValueError('Log and receipt paths must be distinct.')
    if any(p.exists() or p.is_symlink() for p in paths):
        raise FileExistsError('Retained stage logs/receipts must never be overwritten.')
    return cwd, paths[0], paths[1], sorted(cpu_ids)


def _parse_stat(text, page_size):
    # comm may contain spaces and parentheses; fields after its final ')' start
    # at proc field 3. starttime identifies an observed PID against PID reuse.
    end = text.rfind(')')
    if end < 0:
        raise ValueError('Invalid proc stat.')
    fields = text[end + 1:].split()
    return {'state': fields[0], 'ppid': int(fields[1]), 'pgrp': int(fields[2]),
            'starttime': int(fields[19]), 'rss_bytes': max(0, int(fields[21])) * page_size}


def _read_process_table():
    table = {}
    page_size = os.sysconf('SC_PAGE_SIZE')
    _parse_stat(Path('/proc/self/stat').read_text(), page_size)
    for path in Path('/proc').iterdir():
        if path.name.isdigit():
            try:
                table[int(path.name)] = _parse_stat((path / 'stat').read_text(), page_size)
            except (OSError, ValueError, IndexError):
                # A process may exit while /proc is being read.
                continue
    return table


def _sample_tree(root_pid, group_id, known):
    table = _read_process_table()
    owned = {pid for pid, stat in table.items() if pid in known and stat['starttime'] == known[pid]}
    # Initial sample occurs before poll/wait reaps the Popen leader, so its PID
    # can be anchored safely. Later samples must not adopt a reused root/PGID.
    initial_root = root_pid not in known and root_pid in table
    group_anchor = initial_root or any(table[pid]['pgrp'] == group_id for pid in owned)
    if initial_root:
        owned.add(root_pid)
    if group_anchor:
        owned.update(pid for pid, stat in table.items() if stat['pgrp'] == group_id)
    while True:
        children = {pid for pid, stat in table.items() if stat['ppid'] in owned}
        new = children - owned
        if not new:
            break
        owned.update(new)
    known = dict(known)
    known.update({pid: table[pid]['starttime'] for pid in owned})
    living = {pid for pid in owned if table[pid]['state'] not in ('Z', 'X')}
    return sum(table[pid]['rss_bytes'] for pid in living), known, living, table


def _signal_owned(process, known, sig):
    _, known, living, table = _sample_tree(process.pid, process.pid, known)
    # start_new_session=True makes pid the process-group ID. Group signaling
    # also catches children born between /proc samples, without killing parent.
    if any(table[pid]['pgrp'] == process.pid for pid in living):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            pass
    for pid in living:
        if table[pid]['pgrp'] != process.pid:
            try:
                current = _parse_stat(Path(f'/proc/{pid}/stat').read_text(), os.sysconf('SC_PAGE_SIZE'))
                if current['starttime'] == known[pid]:
                    os.kill(pid, sig)
            except (OSError, ValueError, IndexError):
                pass
    return known


def _cleanup(process, known):
    known = _signal_owned(process, known, signal.SIGTERM)
    deadline = time.monotonic() + 1.0
    living = set()
    while time.monotonic() < deadline:
        process.poll()
        _, known, living, _ = _sample_tree(process.pid, process.pid, known)
        if not living:
            break
        time.sleep(.02)
    if living:
        known = _signal_owned(process, known, signal.SIGKILL)
    try:
        process.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        pass
    _, _, living, _ = _sample_tree(process.pid, process.pid, known)
    return not living


def run_bounded(command, *, cwd, env, log_path, receipt_path, timeout_seconds,
                cpu_ids, memory_mib, log_limit_bytes=64 * 1024**2, poll_seconds=.2,
                cancel_event=None):
    """Run one stage and return its exclusively created aggregate receipt.

    Invalid arguments/preexisting paths raise before launch; they do not modify
    retained artifacts. After both output paths are claimed, stage outcomes
    (including launch failure and interruption) produce a receipt. cleanup_complete
    must be checked by the matrix controller before starting another stage.
    Logs are capped as they are drained, independently of RSS polling frequency.
    """
    if platform.system() != 'Linux' or not hasattr(os, 'sched_getaffinity'):
        raise RuntimeError('Bounded stages require Linux; caller verifies allocated-worker authority.')
    if cancel_event is not None and not callable(getattr(cancel_event, 'is_set', None)):
        raise ValueError('cancel_event must provide is_set(), or be None.')
    cwd, log_path, receipt_path, cpu_ids = _validate(
        command, cwd, env, log_path, receipt_path, timeout_seconds, cpu_ids,
        memory_mib, log_limit_bytes, poll_seconds, os.sched_getaffinity(0))
    # O_EXCL protects against concurrent callers as well as preflight races.
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    log_fd = os.open(log_path, flags, 0o600)
    try:
        receipt_fd = os.open(receipt_path, flags, 0o600)
    except BaseException:
        os.close(log_fd)
        log_path.unlink()  # Only our exclusively created, never-launched log.
        raise
    started = time.monotonic()
    process, known, selector, launch_read, launch_write = None, {}, None, None, None
    status, error_type, cleanup_complete = 'launch_error', None, True
    peak_rss, log_bytes, log_truncated = 0, 0, False
    pipe_eof = False
    previous = {}

    def interrupt(_signum, _frame):
        raise _Interrupted()

    def drain():
        nonlocal log_bytes, log_truncated, pipe_eof
        # Bound draining work so a noisy process cannot starve time/RSS checks.
        for _ in range(16):
            try:
                chunk = os.read(process.stdout.fileno(), 65536)
            except BlockingIOError:
                break
            if not chunk:
                pipe_eof = True
                break
            remaining = log_limit_bytes - log_bytes
            kept = chunk[:remaining]
            if kept:
                log.write(kept)
                log_bytes += len(kept)
            if len(chunk) > remaining:
                log_truncated = True

    with os.fdopen(log_fd, 'wb', buffering=0) as log, os.fdopen(receipt_fd, 'w') as receipt_file:
        try:
            if cancel_event is not None and cancel_event.is_set():
                raise _Interrupted()
            main_thread = threading.current_thread() is threading.main_thread()
            if main_thread:
                for sig in (signal.SIGINT, signal.SIGTERM):
                    previous[sig] = signal.signal(sig, interrupt)
            launch_read, launch_write = os.pipe2(os.O_CLOEXEC | os.O_NONBLOCK)
            # A separate isolated Python bootstrap avoids preexec_fn's unsafe
            # post-fork Python execution in a multithreaded controller. Its
            # error pipe closes atomically on successful exec of the real argv.
            bootstrap = ('import json,os,signal,sys\n'
                         'fd=int(sys.argv[1]); os.set_inheritable(fd,False)\n'
                         'try:\n'
                         ' signal.pthread_sigmask(signal.SIG_SETMASK,json.loads(sys.argv[4]))\n'
                         ' os.sched_setaffinity(0,json.loads(sys.argv[2]))\n'
                         ' argv=json.loads(sys.argv[3]); os.execvpe(argv[0],argv,os.environ)\n'
                         'except BaseException as error:\n'
                         ' os.write(fd,type(error).__name__.encode()); os._exit(127)\n')
            # Defer main-thread interruption until the Popen handle is owned.
            inherited_mask = signal.pthread_sigmask(signal.SIG_BLOCK, set())
            old_mask = (signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM})
                        if main_thread else None)
            try:
                process = subprocess.Popen([sys.executable, '-I', '-c', bootstrap, str(launch_write),
                                            json.dumps(cpu_ids), json.dumps(list(command)),
                                            json.dumps(sorted(inherited_mask))],
                                           cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                           start_new_session=True, pass_fds=(launch_write,))
            finally:
                os.close(launch_write)
                launch_write = None
                if old_mask is not None:
                    signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)
            os.set_blocking(process.stdout.fileno(), False)
            selector = selectors.DefaultSelector()
            selector.register(process.stdout, selectors.EVENT_READ)
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    status = 'interrupted'
                    break
                rss, known, _, _ = _sample_tree(process.pid, process.pid, known)
                peak_rss = max(peak_rss, rss)
                drain()
                if log_truncated:
                    status = 'log_limit'
                    break
                if rss > memory_mib * 1024**2:
                    status = 'memory_watchdog'
                    break
                # Observe exit without reaping the leader. Its unreused PID
                # anchors the process group until cleanup has sampled/killed
                # children that inherited stdout and outlived their parent.
                exited = os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
                if exited is not None:
                    code = exited.si_status if exited.si_code == os.CLD_EXITED else -exited.si_status
                    launch_error = os.read(launch_read, 256)
                    error_type = launch_error.decode('ascii', errors='replace') or None
                    status = 'launch_error' if launch_error else ('completed' if code == 0 else 'nonzero_exit')
                    break
                if time.monotonic() - started >= timeout_seconds:
                    status = 'timeout'
                    break
                wait = min(poll_seconds, max(0, timeout_seconds - (time.monotonic() - started)))
                if pipe_eof:
                    time.sleep(wait)
                else:
                    selector.select(timeout=wait)
        except (_Interrupted, KeyboardInterrupt, SystemExit):
            status = 'interrupted'
        except Exception as error:
            error_type = type(error).__name__  # No command/environment/error-string leakage.
            status = 'launch_error'
        finally:
            # A second interruption must not skip owned-child cleanup/receipt.
            for sig in previous:
                signal.signal(sig, signal.SIG_IGN)
            if process is not None:
                try:
                    # Anchor before cleanup if interruption arrived immediately
                    # after Popen, before the normal first RSS sample.
                    if process.pid not in known:
                        _, known, _, _ = _sample_tree(process.pid, process.pid, known)
                    cleanup_complete = _cleanup(process, known)
                    drain()
                    if log_truncated and status in ('completed', 'nonzero_exit'):
                        status = 'log_limit'
                except Exception as error:
                    cleanup_complete = False
                    error_type = type(error).__name__
                if process.stdout is not None:
                    process.stdout.close()
            if selector is not None:
                selector.close()
            for fd in (launch_read, launch_write):
                if fd is not None:
                    os.close(fd)
            child_code = process.returncode if process is not None else None
            result = dict(status=status, exit_code=child_code if status != 'launch_error' else None,
                          supervisor_child_exit_code=child_code,
                          wall_seconds=time.monotonic() - started, command=list(command),
                          limits=dict(timeout_seconds=timeout_seconds, cpu_ids=cpu_ids,
                                      memory_watchdog_mib=memory_mib, log_limit_bytes=log_limit_bytes,
                                      poll_seconds=poll_seconds, term_grace_seconds=1., kill_wait_seconds=1.),
                          memory_enforcement='sampled aggregate descendant RSS watchdog; not kernel-hard; '
                                             'Pool allocation is the outer hard bound; excludes GPU memory',
                          observed_peak_rss_bytes=peak_rss, log_bytes=log_bytes,
                          log_truncated=log_truncated, cleanup_complete=cleanup_complete,
                          error_type=error_type,
                          supervisor_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
            try:
                receipt_file.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
                receipt_file.flush()
                os.fsync(receipt_file.fileno())
            finally:
                for sig, handler in previous.items():
                    signal.signal(sig, handler)
    return result
