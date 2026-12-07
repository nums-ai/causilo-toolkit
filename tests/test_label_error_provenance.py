import subprocess
import unittest
from unittest.mock import patch

from tfm_toolkit.tools.evaluation.label_error_detection._provenance import source_commit


class ProvenanceContracts(unittest.TestCase):
    def test_committed_archive_requires_valid_plan_identity_and_rejects_checkout_conflict(self):
        sha = 'a' * 40
        with patch.dict('os.environ', {'TFM_SOURCE_COMMIT': sha}):
            with patch('subprocess.check_output', side_effect=subprocess.CalledProcessError(128, 'git')):
                self.assertEqual(source_commit(), sha)
            with patch('subprocess.check_output', return_value='b' * 40):
                with self.assertRaisesRegex(ValueError, 'differs'):
                    source_commit()
        with patch.dict('os.environ', {'TFM_SOURCE_COMMIT': 'branch-name'}):
            with self.assertRaises(ValueError):
                source_commit()


if __name__ == '__main__':
    unittest.main()
