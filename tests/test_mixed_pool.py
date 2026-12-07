import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import pandas as pd

from tfm_toolkit.tools.data.missing_value_imputation.mixed_benchmark import PATTERNS, run_pair
from tfm_toolkit.tools.data.missing_value_imputation.mixed_data import sha256
from tfm_toolkit.tools.data.missing_value_imputation.mixed_pool import METHODS, child_command, merge_backend


class MixedPoolContracts(unittest.TestCase):
    def fixture(self, root):
        source=Path(__file__).parents[1]/'src/tfm_toolkit/tools/data/missing_value_imputation/tabarena_manifest.json'
        tasks=[entry['task_id'] for entry in json.loads(source.read_text())['tasks'] if entry['eligible']]
        plan=dict(git_commit='fixture',source_manifest_sha256=sha256(source),preparation_sha256='inputs',repeats=20)
        run=dict(**plan,backend='kumo',device='cuda',categorical_vocabulary_policy='observed_masked_training_only',
            base_seed=42,operating_point={},expected_tasks=34,expected_masks=102,
            requested_patterns=list(PATTERNS),requested_methods=list(METHODS),versions={},
            requested_task_ids=[tasks[0]],pilot=True,hardware={'uuid':'gpu-fixture'})
        plan['runtime_templates']={'kumo':run}
        (root/'plan.json').write_text(json.dumps(plan))
        folder=root/'kumo'/'tasks'/str(tasks[0]);folder.mkdir(parents=True)
        (folder/'run.json').write_text(json.dumps(run))
        row=dict(task_id=tasks[0],pattern='mcar10',method='median_mode',backend='kumo',status='ok',
            reconstruction_status='ok',downstream_status='not_run',observed_preserved=True,all_supported_filled=True,
            mask_sha256='mask',train_split_sha256='train',test_split_sha256='test',
            reconstruction=dict(categorical_macro_f1=.5,numeric=None))
        (folder/'records.jsonl').write_text(json.dumps(row)+'\n')
        executions={('kumo',tasks[0]):dict(status='timed_out',returncode=-9)}
        return tasks,folder,run,row,executions

    def test_timeout_retains_completed_methods_and_the_full_universe(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            tasks,folder,run,row,executions=self.fixture(root)
            report=merge_backend(root,'kumo',executions,tasks)
            self.assertEqual(report['expected_masks'],102)
            self.assertEqual(report['methods']['median_mode']['completed_reconstruction_masks'],1)
            self.assertEqual(report['methods']['toolkit']['recorded_masks'],102)
            self.assertEqual(report['methods']['toolkit']['completed_reconstruction_masks'],0)
            self.assertFalse(report['provenance_validated'])
            self.assertFalse(report['mixed_gate_passed'])
            rows=[json.loads(line) for line in (root/'kumo'/'records.jsonl').read_text().splitlines()]
            saved=next(item for item in rows if item['status']=='ok')
            self.assertFalse(saved['source_provenance_validated'])
            self.assertEqual(saved['hardware_uuid'],'gpu-fixture')
            self.assertEqual(len(rows),102*len(METHODS))
            self.assertFalse(json.loads((root/'kumo'/'run.json').read_text())['pilot'])

    def test_changed_source_and_duplicate_method_records_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            tasks,folder,run,row,executions=self.fixture(root)
            run['git_commit']='different'
            (folder/'run.json').write_text(json.dumps(run))
            with self.assertRaisesRegex(ValueError,'submitted plan'):
                merge_backend(root,'kumo',executions,tasks)
            run['git_commit']='fixture'
            (folder/'run.json').write_text(json.dumps(run))
            (folder/'records.jsonl').write_text((json.dumps(row)+'\n')*2)
            with self.assertRaisesRegex(ValueError,'Duplicate'):
                merge_backend(root,'kumo',executions,tasks)

    def test_no_child_manifest_still_accounts_for_all_masks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            tasks,folder,run,row,executions=self.fixture(root)
            (folder/'run.json').unlink()
            report=merge_backend(root,'kumo',{},tasks)
            self.assertEqual(report['methods']['toolkit']['recorded_masks'],102)
            self.assertEqual(report['methods']['toolkit']['status_counts'],{'not_started':102})
            self.assertFalse(report['full_toolkit_reconstruction'])
            self.assertFalse(report['provenance_validated'])

    def test_worker_binding_and_provider_access_scope(self):
        args=SimpleNamespace(output=Path('/out'),data_root=Path('/data'),checkpoint_root=Path('/weights'),repeats=20)
        command,output=child_command(args,'causilo',363612,[4,5,6,7])
        self.assertEqual(command[command.index('--cpu-cores')+1],'4,5,6,7')
        self.assertEqual(command[command.index('--track')+1],'mixed')
        self.assertEqual(command[command.index('--repeats')+1],'20')
        self.assertNotIn('extensions',command)
        self.assertEqual(command[command.index('--checkpoint-root')+1],'/weights')
        self.assertEqual(output,Path('/out/causilo/tasks/363612'))

    def test_method_callback_precedes_later_work_and_survives_interruption(self):
        X=pd.DataFrame({'num':range(20),'cat':['a','b']*10})
        y=pd.Series(range(20))
        entry=dict(task_id=363612,dataset_id=46904,categorical_predictors=['cat'],problem_type='regression',official_metric='rmse')
        metadata=dict(train_split_sha256='train',test_split_sha256='test')
        saved=[]
        def retain_then_stop(record):
            saved.append(record)
            raise KeyboardInterrupt('simulated task preemption')
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(KeyboardInterrupt):
                run_pair(entry,metadata,X,X.copy(),y,y.copy(),pattern='mcar10',
                    methods=['hyperimpute','native'],backend='demo',device='cpu',repeats=1,
                    output=Path(temporary),record_callback=retain_then_stop)
        self.assertEqual(len(saved),1)
        self.assertEqual(saved[0]['method'],'hyperimpute')
        self.assertEqual(saved[0]['status'],'unsupported')
