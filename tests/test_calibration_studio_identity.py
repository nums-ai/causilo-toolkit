import unittest

from tfm_toolkit.tools.decision.classification_probability_calibration.studio_smoke import job_identity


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


if __name__ == "__main__":
    unittest.main()
