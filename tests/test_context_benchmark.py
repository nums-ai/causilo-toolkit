import argparse
from contextlib import redirect_stdout
from io import StringIO
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from tfm_toolkit.tools.context.per_query_context_selection.gpu_benchmark import run
from tfm_toolkit.tools.context.per_query_context_selection.rescore_pilot import rescore


class FrequencyFixture:
    def prepare_proba(self, X, y):
        counts = y.value_counts(normalize=True).sort_index()
        return lambda queries: pd.DataFrame(np.tile(counts.to_numpy(), (len(queries), 1)),
                                           index=queries.index, columns=counts.index)


@unittest.skipUnless(importlib.util.find_spec("sklearn"), "Optional benchmark scikit-learn dependency")
class BenchmarkTests(unittest.TestCase):
    def test_classification_requests_replay_to_official_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "binary-fixture"
            args = argparse.Namespace(smoke=True, bundle=None, backend="contract-fixture", device="cpu",
                task="binary", reuse_model=False, checkpoint=None, include_leaf=False, model_mode="light",
                seed=42, k=8, pool_rows=64, queries=32, target="target", output=str(output))
            with redirect_stdout(StringIO()):
                run(args, backend_override=FrequencyFixture())
            receipt = json.loads((output / "result.json").read_text())
            replay = rescore(output / "predictions.csv")
            self.assertEqual(receipt["scope"], "binary-pilot-not-Core2K-gate")
            for arm in ("global", "fixed", "numeric", "mixed", "matched_neighbor_knn"):
                self.assertAlmostEqual(receipt["results"][arm]["error"], replay["scores"][arm]["error"])
                self.assertEqual(replay["scores"][arm]["metric"], "1-auroc")
            self.assertTrue(receipt["retrieval_checks"]["mixed"]["peer_and_order_independent"])


if __name__ == "__main__":
    unittest.main()
