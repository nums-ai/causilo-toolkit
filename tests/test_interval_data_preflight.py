"""Source auditing cannot silently load pending cases or omit failed attempts."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tfm_toolkit.tools.decision.regression_prediction_intervals import data_preflight


class SourcePreflightTests(unittest.TestCase):
    def test_predeclares_and_preserves_source_failure_without_loading_pending_basis(self):
        def split(name,status="not_run"):
            return dict(dataset=name,split_id="r0f0",regime="iid",group_on="",time_on="",
                group_time_on="",status=status,reason="fewer than 50 rows" if status=="ineligible" else "fixture")
        inventory={"splits":[split("ready"),split("pending"),split("too_small","ineligible")]}
        digest=hashlib.sha256(json.dumps(inventory,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        decisions={"datasets":{name:{"status":status,"basis":"fixture grant","evidence_url":"https://example.invalid"}
            for name,status in [("ready","approved_basis"),("pending","pending_basis"),("too_small","approved_basis")]}}
        with TemporaryDirectory() as directory:
            root=Path(directory)
            def unavailable(data,name,policy):
                declared=json.loads((root/"out/ledger.json").read_text())
                self.assertEqual(len(declared["runs"]),3)
                self.assertEqual(name,"ready")
                raise OSError("fixture immutable member unavailable")
            with patch.object(data_preflight,"INVENTORY_SHA256",digest), \
                 patch.object(data_preflight,"load_published_source",side_effect=unavailable) as loader:
                result=data_preflight.preflight(inventory,decisions,root,root/"out",source_commit="fixture",request_id="fixture")
            loader.assert_called_once()
            self.assertEqual(result["status_counts"],{"source_rejected":1,"not_run_permission_basis":1,"ineligible":1})
            self.assertTrue(result["complete_source_audit"])
            self.assertFalse(result["full_success_criterion_met"])
            self.assertIn("immutable member unavailable",result["runs"][0]["reason"])


if __name__=="__main__":
    unittest.main()
