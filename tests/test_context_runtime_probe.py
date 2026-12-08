import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class RuntimeProbeTests(unittest.TestCase):
    def test_isolated_launch_does_not_shadow_stdlib_selectors(self):
        source = Path(__file__).resolve().parents[1] / "src/tfm_toolkit/tools/context/per_query_context_selection/runtime_probe.py"
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, "-I", str(source)],
                env={**os.environ, "NUMS_RESULT_DIR": directory}, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIsInstance(json.loads((Path(directory) / "runtime-probe.json").read_text()), list)


if __name__ == "__main__":
    unittest.main()
