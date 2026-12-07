"""A new compute request can resume immutable scores without stale identity."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tfm_toolkit.tools.decision.classification_probability_calibration import core2k
from tfm_toolkit.tools.decision.classification_probability_calibration.capture import row_hash


class FixtureProbabilityModel:
    classes_ = [0, 1]

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        return np.tile([.5, .5], (len(X), 1))


class ResumeIdentityTest(unittest.TestCase):
    def test_new_request_continues_partial_capture_and_preserves_prior_record(self):
        frame, labels = pd.DataFrame({"x": range(40)}), pd.Series([0, 1] * 20)
        train, test = list(range(32)), list(range(32, 40))
        identities = [("fixture", f"fixture/r0f{i}") for i in range(2)]
        hashes = {key: (row_hash(train), row_hash(test)) for key in identities}
        metadata = {"fixture": {"task_type": "random", "group_on": "", "time_on": ""}}
        with tempfile.TemporaryDirectory() as directory, contextlib.ExitStack() as stack:
            root = Path(directory)
            options, provenance, output = root/"options.json", root/"provenance.json", root/"capture"
            options.write_text("{}")
            for name, value in (("read_official_manifest", identities),
                                ("read_official_partition_hashes", hashes),
                                ("load_metadata", metadata),
                                ("resolve_source_commit", "c" * 40),
                                ("load_published", (frame, labels,
                                  {(0, i): (train, test) for i in range(2)}, {"dataset": "fixture"}))):
                stack.enter_context(patch.object(core2k, name, return_value=value))
            arguments = ["core2k", "--asset-root", str(root), "--official-splits", "fixture.csv",
                "--metadata", "fixture.csv", "--metadata-sha256", "fixture", "--metadata-revision", "fixture",
                "--backend", "causilo", "--factory", __name__ + ":FixtureProbabilityModel",
                "--model-options", str(options), "--provenance", str(provenance), "--output", str(output)]
            for request, cap in (("a" * 32, ["--max-splits", "1"]), ("b" * 32, [])):
                provenance.write_text(json.dumps({"model_version": "fixture", "request_id": request,
                                                 "job_id": "request:" + request}))
                with patch.dict(os.environ, {"NUMS_REQUEST_ID": request}, clear=True), \
                        patch("sys.argv", arguments + cap), contextlib.redirect_stdout(io.StringIO()):
                    core2k.main()
            index = json.loads((output/"record-index.json").read_text())
            records = [json.loads((output/entry["path"]).read_text()) for entry in index["records"]]
            self.assertEqual([record["provenance"]["request_id"] for record in records], ["a" * 32, "b" * 32])
            self.assertNotIn("job_id", index["metadata"]["provenance"])
            self.assertEqual([record.get("status", "ok") for record in records], ["ok", "ok"])


if __name__ == "__main__":
    unittest.main()
