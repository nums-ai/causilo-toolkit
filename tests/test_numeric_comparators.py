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

    def test_partial_numeric_report_cannot_pass_even_with_favorable_deltas(self):
        from tfm_toolkit.tools.data.missing_value_imputation.numeric_report import compare
        def run(name, error, seconds, uuid='same'):
            row = dict(pair='EgyptianSkulls/MCAR', repeat=0, input_sha256={'missing.npy':'m','true.npy':'t'})
            return dict(run=dict(backend=name, repeats=0, pilot=True, manifest_sha256='manifest', hardware={'uuid':uuid}),
                        rows=[row], keys=[('EgyptianSkulls/MCAR',0)], good={('EgyptianSkulls/MCAR',0):row},
                        complete={'EgyptianSkulls/MCAR'}, scores={'EgyptianSkulls/MCAR':error}, warm_p95=seconds)
        candidate = run('causilo', .9, 1.)
        references = [run('tabimpute',1.,2.), run('matrixformer_plus',1.01,3.)]
        result = compare(candidate,references)
        self.assertAlmostEqual(result['diagnostic_relative_nrmse_change'],-.1)
        self.assertAlmostEqual(result['diagnostic_relative_warm_p95_change'],-.5)
        self.assertFalse(result['numeric_gate_passed'])
        references[0]['run']['hardware']['uuid']='other'
        self.assertFalse(compare(candidate,references)['same_physical_gpu'])
        references[0]['good']['EgyptianSkulls/MCAR',0]['input_sha256']['missing.npy']='different'
        with self.assertRaisesRegex(ValueError,'different input'):
            compare(candidate,references)

    def test_saved_numeric_recheck_rejects_changed_observed_predictions(self):
        import json
        import tempfile
        from pathlib import Path
        from tfm_toolkit.tools.data.missing_value_imputation import numeric_benchmark as benchmark
        from tfm_toolkit.tools.data.missing_value_imputation.evaluate_saved_numeric import evaluate
        from tfm_toolkit.tools.data.missing_value_imputation.metrics import columnwise_nrmse
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            data=root/'data'/'openml'/'EgyptianSkulls'/'MCAR_0.4'
            run=root/'run'
            predictions=run/'EgyptianSkulls'/'MCAR'
            data.mkdir(parents=True); predictions.mkdir(parents=True)
            truth=np.array([[1.,2.],[3.,4.],[6.,9.]])
            missing=truth.copy(); missing[[0,2],1]=np.nan
            for name,values in [('true.npy',truth),('missing.npy',missing)]:
                np.save(data/name,values)
            manifest=Path(benchmark.__file__).with_name('missbench_manifest.json')
            (run/'run.json').write_text(json.dumps(dict(manifest_sha256=benchmark.file_sha256(manifest),repeats=0,backend='demo',git_commit='fixture',job_id=None)))
            row=dict(pair='EgyptianSkulls/MCAR',repeat=0,status='ok',input_sha256={n:benchmark.file_sha256(data/n) for n in ['true.npy','missing.npy']},**columnwise_nrmse(truth,truth,np.isnan(missing)))
            (run/'records.jsonl').write_text(json.dumps(row)+'\n')
            np.save(predictions/'prediction-0.npy',truth)
            result=evaluate(root/'data',run,'EgyptianSkulls/MCAR')
            self.assertEqual(result['verified_prediction_batches'],1)
            bad=truth.copy(); bad[1,0]+=1
            np.save(predictions/'prediction-0.npy',bad)
            with self.assertRaisesRegex(ValueError,'observed preservation'):
                evaluate(root/'data',run,'EgyptianSkulls/MCAR')
