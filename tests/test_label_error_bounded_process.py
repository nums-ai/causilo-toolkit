"""Tiny stdlib contracts; real lifecycle cases require an allocated Linux CPU job.

Run directly with base Python (no toolkit/numpy/pandas import):
python -m unittest discover -s tests -p test_label_error_bounded_process.py -v
Mac runs portable contracts and skips Linux process cases. All commands here
are generated correctness fixtures, with no models, real data or downloads.
"""
import importlib.util
import json
import os
from pathlib import Path
import platform
import signal
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch


HELPER = Path(__file__).resolve().parents[1] / 'src/tfm_toolkit/tools/evaluation/label_error_detection/_bounded_process.py'
spec = importlib.util.spec_from_file_location('bounded_stage_fixture_module', HELPER)
bounded = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bounded)


class PortableContracts(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def validate(self, **changes):
        args = dict(command=['/fake/generated-command'], cwd=self.root, env={},
                    log_path=self.root / 'stage.log', receipt_path=self.root / 'stage.json',
                    timeout_seconds=1., cpu_ids=[2], memory_mib=32, log_limit_bytes=100,
                    poll_seconds=.02, parent_affinity={2, 3})
        args.update(changes)
        return bounded._validate(**args)

    def test_input_and_affinity_guards(self):
        self.validate()
        for args in (dict(command='shell command'), dict(command=[]), dict(command=['a\0b']),
                     dict(env={'bad=key': 'value'}), dict(env={'k': 2}), dict(cpu_ids=[]),
                     dict(cpu_ids=[2, 2]), dict(cpu_ids=[True]), dict(cpu_ids=[4]),
                     dict(timeout_seconds=float('nan')), dict(timeout_seconds=0),
                     dict(poll_seconds=-1), dict(memory_mib=True), dict(memory_mib=0),
                     dict(log_limit_bytes=0), dict(cwd='relative')):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.validate(**args)

    def test_distinct_absolute_existing_parent_output_paths(self):
        for args in (dict(log_path='relative'), dict(log_path=self.root / 'absent' / 'log'),
                     dict(receipt_path=self.root / 'stage.log')):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.validate(**args)
        (self.root / 'stage.json').write_text('retained')
        with self.assertRaises(FileExistsError):
            self.validate()
        self.assertEqual((self.root / 'stage.json').read_text(), 'retained')
        self.assertFalse((self.root / 'stage.log').exists())

    def test_dangling_symlink_is_never_overwritten(self):
        (self.root / 'stage.log').symlink_to(self.root / 'absent-target')
        with self.assertRaises(FileExistsError):
            self.validate()
        self.assertTrue((self.root / 'stage.log').is_symlink())

    def test_stat_parsing_and_descendant_rss_fixture(self):
        fields = ['0'] * 22
        fields[0], fields[1], fields[2], fields[19], fields[21] = 'S', '10', '20', '123', '7'
        parsed = bounded._parse_stat('11 (name with ) parentheses) ' + ' '.join(fields), 4096)
        self.assertEqual(parsed['rss_bytes'], 7 * 4096)
        self.assertEqual(parsed['starttime'], 123)
        def process(ppid, pgrp, rss, start=1, state='S'):
            return dict(ppid=ppid, pgrp=pgrp, rss_bytes=rss, starttime=start, state=state)
        table = {10: process(1, 10, 10), 11: process(10, 11, 20),
                 12: process(11, 12, 30), 13: process(1, 13, 1000),
                 14: process(10, 10, 100, state='Z')}
        with patch.object(bounded, '_read_process_table', return_value=table):
            rss, known, living, _ = bounded._sample_tree(10, 10, {})
        self.assertEqual(rss, 60)
        self.assertEqual(living, {10, 11, 12})
        table.pop(10)
        table[11]['ppid'] = table[12]['ppid'] = 1
        table[11]['starttime'] = 2  # PID reused: do not charge/kill unrelated process.
        with patch.object(bounded, '_read_process_table', return_value=table):
            rss, _, living, _ = bounded._sample_tree(10, 10, known)
        self.assertEqual(rss, 30)
        self.assertEqual(living, {12})

    def test_non_linux_rejects_before_creating_paths(self):
        with patch.object(bounded.platform, 'system', return_value='Darwin'):
            with self.assertRaises(RuntimeError):
                bounded.run_bounded(['ignored'], cwd=self.root, env={}, log_path=self.root / 'a',
                                    receipt_path=self.root / 'b', timeout_seconds=1, cpu_ids=[0], memory_mib=32)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_reused_root_and_group_are_not_owned_or_signaled(self):
        table = {10: dict(ppid=1, pgrp=10, rss_bytes=1000, starttime=2, state='S'),
                 11: dict(ppid=10, pgrp=10, rss_bytes=1000, starttime=2, state='S')}
        with patch.object(bounded, '_read_process_table', return_value=table):
            rss, _, living, _ = bounded._sample_tree(10, 10, {10: 1})
            self.assertEqual((rss, living), (0, set()))
            with patch.object(bounded.os, 'killpg') as group_kill, patch.object(bounded.os, 'kill') as pid_kill:
                process = type('GeneratedProcess', (), {'pid': 10})()
                bounded._signal_owned(process, {10: 1}, signal.SIGTERM)
                group_kill.assert_not_called()
                pid_kill.assert_not_called()


@unittest.skipUnless(platform.system() == 'Linux' and hasattr(os, 'sched_getaffinity'),
                     'Real process tests require an allocated Linux CPU worker.')
class LinuxLifecycle(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.cpu = min(os.sched_getaffinity(0))

    def run_stage(self, code=None, **changes):
        args = dict(command=[sys.executable, '-c', code or 'pass'], cwd=self.root,
                    env=dict(os.environ, GENERATED_PRIVATE_ENV='never-copy-this-value'),
                    log_path=self.root / 'stage.log', receipt_path=self.root / 'stage.json',
                    timeout_seconds=2., cpu_ids=[self.cpu], memory_mib=256,
                    log_limit_bytes=4096, poll_seconds=.02)
        args.update(changes)
        result = bounded.run_bounded(**args)
        self.assertEqual(json.loads((self.root / 'stage.json').read_text()), result)
        self.assertNotIn('never-copy-this-value', json.dumps(result))
        self.assertTrue(result['cleanup_complete'])
        self.assertEqual(os.stat(self.root / 'stage.log').st_mode & 0o777, 0o600)
        self.assertEqual(os.stat(self.root / 'stage.json').st_mode & 0o777, 0o600)
        return result

    def assert_not_running(self, pid):
        path = Path(f'/proc/{pid}/stat')
        if path.exists():
            self.assertIn(bounded._parse_stat(path.read_text(), os.sysconf('SC_PAGE_SIZE'))['state'], ('Z', 'X'))

    def test_completed_affinity_and_retained_overwrite_guard(self):
        result = self.run_stage('import os,json; print(json.dumps(sorted(os.sched_getaffinity(0))))')
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(json.loads((self.root / 'stage.log').read_text()), [self.cpu])
        retained = (self.root / 'stage.json').read_bytes()
        with self.assertRaises(FileExistsError):
            self.run_stage()
        self.assertEqual((self.root / 'stage.json').read_bytes(), retained)

    def test_nonzero_exit(self):
        result = self.run_stage('import sys; print("fixture error"); sys.exit(7)')
        self.assertEqual((result['status'], result['exit_code']), ('nonzero_exit', 7))

    def test_real_command_exit_127_is_not_a_launch_failure(self):
        result = self.run_stage('import sys; sys.exit(127)')
        self.assertEqual((result['status'], result['exit_code']), ('nonzero_exit', 127))

    def test_launch_error_always_has_receipt(self):
        result = self.run_stage(command=[str(self.root / 'missing-executable')])
        self.assertEqual(result['status'], 'launch_error')
        self.assertIsNone(result['exit_code'])
        self.assertEqual(result['supervisor_child_exit_code'], 127)

    def test_log_cap_is_exact_and_terminates_writer(self):
        result = self.run_stage('import os,time; os.write(1,b"x"*100000); time.sleep(3)', log_limit_bytes=123)
        self.assertEqual(result['status'], 'log_limit')
        self.assertEqual((self.root / 'stage.log').stat().st_size, 123)
        self.assertTrue(result['log_truncated'])

    def test_timeout_kills_term_resistant_child_group(self):
        child = 'import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(10)'
        code = ('import os,signal,subprocess,sys,time; '
                'signal.signal(signal.SIGTERM,signal.SIG_IGN); '
                f'p=subprocess.Popen([sys.executable,"-c",{child!r}]); '
                'print(os.getpid(),p.pid,flush=True); time.sleep(10)')
        result = self.run_stage(code, timeout_seconds=.5)
        self.assertEqual(result['status'], 'timeout')
        for pid in map(int, (self.root / 'stage.log').read_text().split()):
            self.assert_not_running(pid)

    def test_timeout_allows_graceful_term_with_original_signal_mask(self):
        code = ('import signal,sys,time\n'
                'def term(sig,frame):\n'
                ' print("graceful-term",flush=True); sys.exit(0)\n'
                'signal.signal(signal.SIGTERM,term)\n'
                'print("ready",flush=True)\n'
                'time.sleep(10)\n')
        result = self.run_stage(code, timeout_seconds=1.)
        self.assertEqual(result['status'], 'timeout')
        self.assertEqual(result['exit_code'], 0)
        self.assertEqual((self.root / 'stage.log').read_text().splitlines(), ['ready', 'graceful-term'])

    def test_observed_rss_watchdog_with_proc_fixture_no_large_allocation(self):
        original = bounded._read_process_table
        def inflated():
            table = original()
            for stat in table.values():
                stat['rss_bytes'] = 64 * 1024**2
            return table
        with patch.object(bounded, '_read_process_table', side_effect=inflated):
            result = self.run_stage('import time; time.sleep(3)', memory_mib=32)
        self.assertEqual(result['status'], 'memory_watchdog')
        self.assertGreater(result['observed_peak_rss_bytes'], 32 * 1024**2)
        self.assertIn('not kernel-hard', result['memory_enforcement'])

    def test_interruption_cleans_up_and_restores_signal_handler(self):
        old_handler = signal.getsignal(signal.SIGTERM)
        result = self.run_stage('import os,signal,time; os.kill(os.getppid(),signal.SIGTERM); time.sleep(3)')
        self.assertEqual(result['status'], 'interrupted')
        self.assertEqual(signal.getsignal(signal.SIGTERM), old_handler)

    def test_completed_parent_background_child_is_cleaned(self):
        code = ('import subprocess,sys; '
                'p=subprocess.Popen([sys.executable,"-c","import time; time.sleep(10)"]); '
                'print(p.pid,flush=True)')
        result = self.run_stage(code)
        self.assertEqual(result['status'], 'completed')
        self.assert_not_running(int((self.root / 'stage.log').read_text().strip()))

    def test_thread_cancel_event_cleans_up_without_global_signal_changes(self):
        event = threading.Event()
        result, errors = [], []
        old_handler = signal.getsignal(signal.SIGTERM)
        def worker():
            try:
                result.append(self.run_stage('import os,time; print(os.getpid(),flush=True); time.sleep(10)',
                                             cancel_event=event))
            except BaseException as error:
                errors.append(error)
        thread = threading.Thread(target=worker)
        thread.start()
        # Bounded waiting only for the tiny fixture to print its PID.
        import time
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            path = self.root / 'stage.log'
            if path.exists() and path.stat().st_size:
                break
            time.sleep(.01)
        event.set()
        thread.join(timeout=4)
        self.assertFalse(thread.is_alive())
        if errors:
            raise errors[0]
        self.assertEqual(result[0]['status'], 'interrupted')
        self.assertEqual(signal.getsignal(signal.SIGTERM), old_handler)
        content = (self.root / 'stage.log').read_text().strip()
        if content:
            self.assert_not_running(int(content))


if __name__ == '__main__':
    unittest.main()
