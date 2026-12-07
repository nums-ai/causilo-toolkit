import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tfm_toolkit.tools.data.missing_value_imputation.numeric_comparators import NumericComparator


class NumericComparatorContracts(unittest.TestCase):
    def test_export_restoration_is_explicit_and_does_not_change_masked_predictions(self):
        model = types.SimpleNamespace(impute=lambda x: np.full(x.shape, 7, dtype=np.float32))
        comparator = NumericComparator.__new__(NumericComparator)
        comparator.model = model
        frame = pd.DataFrame([[1.1234567890123, np.nan], [2.1234567890123, 3.]])
        with patch.dict(sys.modules, {'torch': types.SimpleNamespace(manual_seed=lambda seed: None)}):
            result = comparator.fit_transform(frame)
        observed = frame.notna().to_numpy()
        np.testing.assert_array_equal(result.to_numpy()[observed], frame.to_numpy()[observed])
        self.assertEqual(result.iloc[0, 1], 7)
        self.assertFalse(comparator.raw_observed_preserved_)

    def test_source_revision_and_clean_state_are_required(self):
        with patch('subprocess.check_output', side_effect=['wrong\n', '']):
            with self.assertRaisesRegex(ValueError, 'clean, pinned'):
                NumericComparator('tabimpute', source='.', checkpoint='unused', device='cpu')

    def test_checkpoint_hash_mismatch_is_rejected(self):
        import tempfile
        from pathlib import Path
        comparator = NumericComparator.__new__(NumericComparator)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'wrong.ckpt'
            path.write_bytes(b'wrong')
            with self.assertRaisesRegex(ValueError, 'digest differs'):
                comparator._verified_file(path, 'tabimpute')

    def test_both_studio_backend_scripts_have_valid_shell_syntax(self):
        import contextlib
        import io
        from pathlib import Path
        import subprocess
        import tempfile
        from tfm_toolkit.tools.data.missing_value_imputation.studio_bundle import main
        for backend in ('causilo', 'kumo'):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as temp:
                output = Path(temp) / 'job.sh'
                with patch.object(sys, 'argv', ['studio_bundle', '--backend', backend, '--output', str(output)]), patch('subprocess.check_output', side_effect=['', 'a'*40]), contextlib.redirect_stdout(io.StringIO()):
                    main()
                checked = subprocess.run(['bash', '-n', str(output)], capture_output=True, text=True)
                self.assertEqual(checked.returncode, 0, checked.stderr)
