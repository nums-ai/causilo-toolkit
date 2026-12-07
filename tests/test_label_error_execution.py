from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tfm_toolkit.tools.evaluation.label_error_detection._execution import worker_context


class WorkerContracts(unittest.TestCase):
    def test_nums_container_records_observed_nodes_and_declared_plan_without_spoofing_slurm(self):
        with tempfile.TemporaryDirectory() as temp, patch('platform.system', return_value='Linux'):
            env = {'NUMS_NODE_COUNT': '1', 'NUMS_NODE_RANK': '0', 'NUMS_GPUS_PER_NODE': '1',
                   'RESULT_DIR': temp, 'TFM_EXECUTION_REQUEST_ID': 'a' * 32,
                   'TFM_ALLOCATED_CPUS': '6', 'TFM_ALLOCATED_MEMORY_MIB': '131072'}
            with patch.dict('os.environ', env, clear=True):
                context = worker_context(6)
                self.assertEqual(context['scheduler_kind'], 'nums_project')
                self.assertIsNone(context['job_id'])
                self.assertEqual(context['request_id'], 'a' * 32)
                self.assertEqual(context['observed_gpus_per_node'], 1)
                with self.assertRaises(RuntimeError):
                    worker_context(10)

    def test_observed_managed_batch_without_slurmd_name_is_accepted(self):
        env = {'SLURM_JOB_ID': '4570', 'SLURM_JOB_NODELIST': 'studio-worker-03',
               'SLURM_CPUS_PER_TASK': '2', 'NUMS_RESULT_DIR': '/results/output',
               'TMPDIR': '/var/tmp/nums-studio/jobs/1003/' + 'a' * 32 + '/tmp'}
        with patch('platform.system', return_value='Linux'), patch.dict('os.environ', env, clear=True), \
             patch('os.getuid', return_value=1003), patch('os.sched_getaffinity', return_value={0, 1}, create=True), \
             patch.object(Path, 'is_file', return_value=True), patch.object(Path, 'is_dir', return_value=True), \
             patch.object(Path, 'read_text', return_value='0::/studiojobs.slice/slurmstepd.scope/opaque/step_batch/user/task_0'):
            context = worker_context(2)
            self.assertEqual(context['job_id'], '4570')
            self.assertIsNone(context['slurmd_node'])
            self.assertEqual(context['observed_cpu_affinity'], 2)

    def test_submission_allocation_without_worker_fields_stays_rejected(self):
        with patch('platform.system', return_value='Linux'), patch.dict('os.environ', {'SLURM_JOB_ID': '99', 'SLURM_CPUS_PER_TASK': '6'}, clear=True):
            with self.assertRaisesRegex(RuntimeError, 'worker context'):
                worker_context(6)


if __name__ == '__main__':
    unittest.main()
