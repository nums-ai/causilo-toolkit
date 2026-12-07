"""Tiny own-process memory telemetry contracts; models/data are never loaded."""

import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock, patch


SOURCE = Path(__file__).resolve().parents[1] / "src/tfm_toolkit/tools/evaluation/rolling_forecast_backtests/resource_monitor.py"
SPEC = importlib.util.spec_from_file_location("rolling_memory_monitor",SOURCE)
monitor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(monitor)
MIB = 1024*1024


class ResourceMonitorTests(unittest.TestCase):
    def linux(self,statuses):
        patches = [patch.object(monitor.platform,"system",return_value="Linux"),
            patch.object(monitor.platform,"release",return_value="6.8.0-test"),
            patch.object(monitor,"_proc_status",side_effect=statuses),
            patch.object(monitor,"_reset_hwm")]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

    def fallback(self,reader):
        patches = [patch.object(monitor.platform,"system",return_value="Darwin"),
            patch.object(monitor,"_psutil_reader",return_value=reader)]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

    def test_kernel_reset_removes_previous_highwater_without_sampling(self):
        self.linux([dict(rss=MIB,hwm=100*MIB),dict(rss=MIB,hwm=MIB),dict(rss=2*MIB,hwm=5*MIB)])
        with patch.object(monitor,"_psutil_reader",side_effect=AssertionError("No sampler expected")):
            with monitor.ScenarioMemoryMonitor() as memory:
                with self.assertRaises(RuntimeError):
                    _ = memory.result
        result = memory.result
        self.assertEqual(result["method"],"linux_proc_reset_vmhwm")
        self.assertEqual(result["peak_rss_bytes"],5*MIB)
        self.assertEqual((result["current_start_bytes"],result["current_end_bytes"]),(MIB,2*MIB))
        self.assertEqual(result["reset_status"],"succeeded_consistent")
        self.assertTrue(result["measurement_complete"])
        self.assertFalse(result["sampling_approximate"])
        self.assertIsNone(result["sample_interval_seconds"])
        self.assertEqual(result["samples"],0)
        self.assertTrue(any("not exact physical" in text for text in result["limitations"]))
        result["peak_rss_bytes"] = -1
        self.assertEqual(memory.result["peak_rss_bytes"],5*MIB)

    def test_unverified_reset_falls_back_to_approximate_endpoint_samples(self):
        self.linux([dict(rss=MIB,hwm=100*MIB),dict(rss=MIB,hwm=100*MIB)])
        with patch.object(monitor,"_psutil_reader",return_value=Mock(side_effect=[2*MIB,3*MIB])):
            with monitor.ScenarioMemoryMonitor(sample_interval=10.) as memory:
                pass
        result = memory.result
        self.assertEqual(result["method"],"psutil_rss_sampling")
        self.assertEqual(result["peak_rss_bytes"],3*MIB)
        self.assertEqual(result["reset_status"],"unavailable_or_unverified")
        self.assertIn("not consistent",result["reset_error"])
        self.assertTrue(result["sampling_approximate"])
        self.assertEqual(result["sample_interval_seconds"],10.)
        self.assertEqual(result["samples"],2)

    def test_sampler_includes_before_interior_and_end_values(self):
        reader = Mock(side_effect=[100,300,200])
        self.fallback(reader)
        interior = threading.Event()
        def sample_once(instance):
            instance._sample()
            interior.set()
        with patch.object(monitor.ScenarioMemoryMonitor,"_sampling_loop",sample_once):
            with monitor.ScenarioMemoryMonitor(.01) as memory:
                self.assertTrue(interior.wait(timeout=.2))
        result = memory.result
        self.assertEqual((result["current_start_bytes"],result["current_end_bytes"]),(100,200))
        self.assertEqual((result["peak_rss_bytes"],result["samples"]),(300,3))
        self.assertTrue(result["measurement_complete"])
        self.assertTrue(any("may miss" in text for text in result["limitations"]))

    def test_measurement_failure_does_not_mask_scenario_exception(self):
        self.linux([dict(rss=MIB,hwm=100*MIB),dict(rss=MIB,hwm=MIB),OSError("proc disappeared")])
        with self.assertRaisesRegex(RuntimeError,"model failed"):
            with monitor.ScenarioMemoryMonitor() as memory:
                raise RuntimeError("model failed")
        result = memory.result
        self.assertEqual(result["method"],"unavailable_kernel_end_read")
        self.assertFalse(result["measurement_complete"])
        self.assertIsNone(result["peak_rss_bytes"])
        self.assertEqual(result["scenario_exception"],"RuntimeError")
        self.assertIn("proc disappeared",result["errors"][0])

    def test_missing_psutil_is_reported_unavailable_not_a_previous_process_peak(self):
        self.fallback(None)
        with patch.object(monitor,"_psutil_reader",side_effect=ImportError("no psutil")):
            with monitor.ScenarioMemoryMonitor() as memory:
                pass
        self.assertEqual(memory.result["method"],"unavailable")
        self.assertIsNone(memory.result["peak_rss_bytes"])
        self.assertFalse(memory.result["measurement_complete"])

    def test_overlap_single_use_and_invalid_intervals_are_rejected(self):
        self.fallback(lambda:100)
        with monitor.ScenarioMemoryMonitor(10.) as memory:
            with self.assertRaisesRegex(RuntimeError,"cannot overlap"):
                with monitor.ScenarioMemoryMonitor():
                    pass
        with self.assertRaisesRegex(RuntimeError,"single-use"):
            with memory:
                pass
        for value in (True,None,0,-1,float("nan"),float("inf")):
            with self.subTest(interval=value),self.assertRaises(ValueError):
                monitor.ScenarioMemoryMonitor(value)

    def test_proc_helpers_touch_only_self_and_write_reset_value_five(self):
        fake = Mock()
        fake.read_text.return_value = "Name:\tfixture\nVmRSS:\t2 kB\nVmHWM:\t3 kB\n"
        fake.write_text.return_value = 2
        with patch.object(monitor,"Path",return_value=fake) as path:
            self.assertEqual(monitor._proc_status(),dict(rss=2048,hwm=3072))
            path.assert_called_once_with("/proc/self/status")
        with patch.object(monitor,"Path",return_value=fake) as path:
            monitor._reset_hwm()
            path.assert_called_once_with("/proc/self/clear_refs")
            fake.write_text.assert_called_once_with("5\n")
        fake.read_text.return_value = "VmRSS:\t2 MB\nVmHWM:\t3 kB\n"
        with patch.object(monitor,"Path",return_value=fake),self.assertRaises(ValueError):
            monitor._proc_status()

    def test_psutil_reader_is_bound_to_own_pid_without_process_scan(self):
        process = Mock(return_value=SimpleNamespace(memory_info=lambda:SimpleNamespace(rss=123)))
        scanning = Mock(side_effect=AssertionError("No process scans"))
        with patch.dict("sys.modules",psutil=SimpleNamespace(Process=process,process_iter=scanning)):
            read = monitor._psutil_reader(os.getpid())
            self.assertEqual(read(),123)
        process.assert_called_once_with(os.getpid())
        scanning.assert_not_called()

    @unittest.skipUnless(platform.system()=="Linux","Live kernel semantics are checked only on bounded Linux workers")
    def test_live_linux_two_scenarios_do_not_inherit_the_previous_highwater(self):
        script = '''
import gc,importlib.util,json,sys
s=importlib.util.spec_from_file_location("memory_fixture",sys.argv[1]);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
with m.ScenarioMemoryMonitor() as first:
    payload=bytearray(12*1024*1024)
    del payload
    gc.collect()
with m.ScenarioMemoryMonitor() as second:
    pass
print(json.dumps([first.result,second.result]))
'''
        run = subprocess.run([sys.executable,"-c",script,str(SOURCE)],capture_output=True,text=True,check=True,timeout=10)
        first,second = json.loads(run.stdout)
        if first["method"] != "linux_proc_reset_vmhwm" or second["method"] != "linux_proc_reset_vmhwm":
            self.skipTest("Kernel reset unavailable/unverified: "+str([first["reset_error"],second["reset_error"]]))
        self.assertTrue(first["measurement_complete"] and second["measurement_complete"])
        self.assertGreater(first["peak_rss_bytes"],second["peak_rss_bytes"]+4*MIB)


if __name__ == "__main__":
    unittest.main()
