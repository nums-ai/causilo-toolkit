import unittest

from tfm_toolkit.tools.decision.classification_probability_calibration.studio_smoke import job_identity
from tfm_toolkit.tools.decision.classification_probability_calibration.provenance import (
    runtime_provenance, stable_provenance,
)


class StudioIdentityTest(unittest.TestCase):
    def test_managed_container_without_slurm_environment(self):
        request = "a" * 32
        identity = job_identity(request, {})
        self.assertEqual(identity["request_id"], request)
        self.assertEqual(identity["job_id"], "request:" + request)
        self.assertEqual(identity["job_identity_source"], "Studio request ID")

    def test_scheduler_identity_and_request_are_both_preserved(self):
        request = "b" * 32
        identity = job_identity(request, {"SLURM_JOB_ID": "4587", "NUMS_REQUEST_ID": request})
        self.assertEqual(identity["job_id"], "4587")
        self.assertEqual(identity["scheduler_job_id"], "4587")
        self.assertEqual(identity["request_id"], request)

    def test_inherited_request_identity(self):
        self.assertEqual(job_identity(environ={"NUMS_REQUEST_ID": "c" * 32})["request_id"], "c" * 32)

    def test_missing_identity_fails_before_capture(self):
        with self.assertRaises(RuntimeError):
            job_identity(environ={})

    def test_mismatched_identity_is_rejected(self):
        with self.assertRaises(ValueError):
            job_identity("a" * 32, {"NUMS_REQUEST_ID": "b" * 32})

    def test_malformed_request_identity_is_rejected(self):
        for request in ("4587", "A" * 32, "a" * 31):
            with self.subTest(request=request), self.assertRaises(ValueError):
                job_identity(request, {})

    def test_new_request_does_not_change_frozen_model_configuration(self):
        old = {"model_version": "pinned", "checkpoint_sha256": "sha", "seed": 19,
               **job_identity("a" * 32, {})}
        new = {**old, **job_identity("b" * 32, {"SLURM_JOB_ID": "4599"})}
        self.assertEqual(stable_provenance(old), stable_provenance(new))
        self.assertNotEqual(stable_provenance(old), stable_provenance({**new, "seed": 20}))
        self.assertNotEqual(stable_provenance(old), stable_provenance({**new, "checkpoint_sha256": "other"}))

    def test_current_request_replaces_historical_environment_identity(self):
        original = {"model_version": "pinned", **job_identity("a" * 32, {})}
        current = runtime_provenance(original, {"NUMS_REQUEST_ID": "b" * 32})
        self.assertEqual(current["job_id"], "request:" + "b" * 32)
        self.assertEqual(current["request_id"], "b" * 32)
        self.assertIsNone(current["scheduler_job_id"])
        self.assertEqual(original["request_id"], "a" * 32)

    def test_explicit_identity_is_retained_when_managed_environment_is_empty(self):
        original = {"model_version": "pinned", **job_identity("c" * 32, {})}
        self.assertEqual(runtime_provenance(original, {}), original)


if __name__ == "__main__":
    unittest.main()
