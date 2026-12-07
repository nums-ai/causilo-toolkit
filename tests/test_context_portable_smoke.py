import hashlib
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tfm_toolkit.tools.context.per_query_context_selection.portable_smoke import download


class PortableSmokeTests(unittest.TestCase):
    def test_runtime_wheel_must_match_pinned_hash_before_installation(self):
        payload = b"wheel-contract-fixture"
        with tempfile.TemporaryDirectory() as directory:
            with patch("urllib.request.urlopen", return_value=BytesIO(payload)):
                download("https://example.invalid/fixture", Path(directory) / "good.whl", hashlib.sha256(payload).hexdigest())
            with patch("urllib.request.urlopen", return_value=BytesIO(payload)):
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    download("https://example.invalid/fixture", Path(directory) / "bad.whl", "0" * 64)


if __name__ == "__main__":
    unittest.main()
