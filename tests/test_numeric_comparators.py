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
        for backend,track in [('causilo','smoke'),('kumo','smoke'),('causilo','mixed-data')]:
            with self.subTest(backend=backend,track=track), tempfile.TemporaryDirectory() as temp:
                output = Path(temp) / 'job.sh'
                with patch.object(sys, 'argv', ['studio_bundle', '--backend', backend, '--track', track, '--output', str(output)]), patch('subprocess.check_output', side_effect=['', 'a'*40]), contextlib.redirect_stdout(io.StringIO()):
                    main()
                checked = subprocess.run(['bash', '-n', str(output)], capture_output=True, text=True)
                self.assertEqual(checked.returncode, 0, checked.stderr)
                if track=='mixed-data':
                    script=output.read_text()
                    self.assertIn('#SBATCH --cpus-per-task=4',script)
                    self.assertNotIn('#SBATCH --gpus=',script)
                    self.assertNotIn('torch==',script)
                    self.assertIn('verify_mixed_inputs',script)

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
            # One masked value has zero truth variance and a nonzero error:
            # the pinned scorer skips it and returns its empty-mean zero.
            missing=truth.copy(); missing[0,1]=np.nan
            np.save(data/'missing.npy',missing)
            fallback=truth.copy(); fallback[0,1]+=1
            row.update(input_sha256={n:benchmark.file_sha256(data/n) for n in ['true.npy','missing.npy']},
                       **columnwise_nrmse(truth,fallback,np.isnan(missing)))
            self.assertFalse(row['scorable'])
            (run/'records.jsonl').write_text(json.dumps(row)+'\n')
            np.save(predictions/'prediction-0.npy',fallback)
            self.assertEqual(evaluate(root/'data',run,'EgyptianSkulls/MCAR')['verified_prediction_batches'],1)
            row['scorable']=True
            (run/'records.jsonl').write_text(json.dumps(row)+'\n')
            with self.assertRaisesRegex(ValueError,'does not reproduce'):
                evaluate(root/'data',run,'EgyptianSkulls/MCAR')

    def test_disjoint_shards_match_physical_devices_per_pair(self):
        import json
        from pathlib import Path
        import tempfile
        from tfm_toolkit.tools.data.missing_value_imputation.numeric_report import load_run,compare
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            methods=('causilo','tabimpute','matrixformer_plus')
            for method in methods:
                for rank,name in enumerate(('EgyptianSkulls','humans_numeric')):
                    folder=root/method/f'shard-{rank}';folder.mkdir(parents=True)
                    run=dict(backend=method,repeats=1,pilot=True,manifest_sha256='fixture',seed=0,
                             model_options={},git_commit='fixture',shard_count=2,shard_index=rank,
                             requested_pairs=1,hardware={'uuid':f'gpu-{rank}'})
                    rows=[dict(pair=name+'/MCAR',repeat=r,phase='warm' if r else 'cold_sweep',
                               status='ok',scorable=True,observed_preserved=True,all_supported_filled=True,
                               nrmse=1.,seconds=.1,input_sha256={'missing.npy':name,'true.npy':name}) for r in range(2)]
                    (folder/'run.json').write_text(json.dumps(run))
                    (folder/'records.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
                    (folder/'summary.json').write_text(json.dumps({'provenance_validation':{'status':'ok'}}))
            loaded=[load_run(root/method) for method in methods]
            report=compare(loaded[0],loaded[1:],resamples=10)
            self.assertTrue(report['same_physical_gpu'])
            self.assertTrue(report['same_matrix_sequence'])
            self.assertEqual(report['matched_pairs'],2)
            self.assertFalse(report['full_coverage'])
            self.assertEqual(loaded[0]['run']['requested_pairs'],2)
            loaded[1]['good']['humans_numeric/MCAR',1]['hardware_uuid']='wrong-device'
            self.assertFalse(compare(loaded[0],loaded[1:],resamples=10)['same_physical_gpu'])
            (root/'causilo'/'shard-1').rename(root/'causilo'/'missing-1')
            with self.assertRaisesRegex(ValueError,'missing or duplicated'):
                load_run(root/'causilo')

    def test_pool_worker_owns_one_device_and_keeps_methods_serial(self):
        from argparse import Namespace
        from pathlib import Path
        from tfm_toolkit.tools.data.missing_value_imputation.numeric_pool import worker_commands,METHODS
        args=Namespace(output=Path('/out'),data_root=Path('/data'),original_source=Path('/original'),
                       plus_source=Path('/plus'),checkpoint_root=Path('/causilo'),bundle=Path('/bundle'),
                       repeats=20,shards=8,pilot_pairs=None,cpu_core_sets=[list(range(i*4,i*4+4)) for i in range(8)])
        commands=worker_commands(args,3,'GPU-specific')
        self.assertEqual(tuple(m for m,c,e in commands),METHODS)
        for method,command,environment in commands:
            self.assertEqual(environment['CUDA_VISIBLE_DEVICES'],'GPU-specific')
            self.assertEqual(environment['OMP_NUM_THREADS'],'4')
            self.assertTrue(command[1].endswith('numeric_worker.py'))
            self.assertEqual(command[command.index('--cpu-cores')+1],'12,13,14,15')
            self.assertEqual(command[command.index('--shard-index')+1],'3')
            self.assertIn('/'+method+'/shard-3', ' '.join(command))
        self.assertTrue(commands[-1][2]['PYTHONPATH'].startswith('/plus/mcpfn/src:'))


    def test_conventional_sweep_requires_both_canonical_matrix_hashes(self):
        from copy import deepcopy
        from tfm_toolkit.tools.data.missing_value_imputation.hyperimpute_sweep import pairing_differences
        local={'pairs':[{'pair':'EgyptianSkulls/MCAR','input_sha256':{'missing.npy':'mask','true.npy':'truth'}}]}
        canonical=deepcopy(local)
        self.assertEqual(pairing_differences(local,canonical),[])
        canonical['pairs'][0]['input_sha256']['true.npy']='different normalization'
        self.assertEqual(pairing_differences(local,canonical),[{'pair':'EgyptianSkulls/MCAR','file':'true.npy'}])
        canonical['pairs'][0]['input_sha256']['missing.npy']='different mask'
        self.assertEqual(len(pairing_differences(local,canonical)),2)
        local['pairs'].append(local['pairs'][0])
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            pairing_differences(local,canonical)

    def test_pinned_empty_mean_zero_does_not_drop_completed_predictions(self):
        import json,tempfile
        from pathlib import Path
        from tfm_toolkit.tools.data.missing_value_imputation.numeric_report import load_run
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'run.json').write_text(json.dumps(dict(repeats=1,backend='demo')))
            rows=[dict(pair='EgyptianSkulls/MCAR',repeat=r,phase='warm' if r else 'cold_sweep',
                status='ok',scorable=False,nrmse=0.,seconds=1.,observed_preserved=True,all_supported_filled=True)
                for r in range(2)]
            (root/'records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            loaded=load_run(root)
            self.assertEqual(loaded['complete'],{'EgyptianSkulls/MCAR'})
            self.assertEqual(loaded['scores']['EgyptianSkulls/MCAR'],0.)
            self.assertEqual(loaded['warm_p95'],1.)
