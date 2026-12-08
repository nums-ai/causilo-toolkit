"""Optional tiny reference contract; never downloads a dataset or weights."""

import importlib.util
import tempfile
import unittest

import numpy as np

from tfm_toolkit.tools.evaluation.rolling_forecast_backtests import (
    ArtifactCache, Forecast, ForecastSpec, backtest,
)
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.official import (
    official_metrics, predictions_from_rows, quantile_forecast, windows_from_test_data,
)


@unittest.skipUnless(importlib.util.find_spec("gluonts"), "optional gluonts==0.15.1 reference")
class OfficialReplayTests(unittest.TestCase):
    def test_windows_targets_quantiles_and_global_metric_population(self):
        import pandas as pd
        from gluonts.dataset.common import ListDataset
        from gluonts.dataset.split import split
        data = ListDataset([
            dict(item_id="mixed", start="2000-01-01", target=np.array([1.,2.,3.,4.,5.,6.,7.,8.,np.nan,10.])),
            dict(item_id="constant", start="2000-02-01", target=np.ones(12)),
            dict(item_id="missing", start="2000-03-01", target=np.array([1.,2.,3.,4.,5.,6.,np.nan,np.nan,np.nan,np.nan])),
        ], freq="D")
        _, template = split(data, offset=-4)
        test_data = template.generate_instances(prediction_length=2, windows=2, distance=2)
        windows = list(windows_from_test_data("fixture/D/short", test_data))
        self.assertEqual(len(windows), 6)
        # Independently compare every history, origin and target to upstream slices.
        for window, original, label in zip(windows, test_data.input, test_data.label):
            np.testing.assert_equal([o.value if o.value is not None else np.nan for o in window.inputs.history], original["target"])
            np.testing.assert_equal([v if v is not None else np.nan for v in window.targets], label["target"])
            self.assertEqual(window.inputs.timestamps[0], label["start"].ordinal)
            self.assertEqual(window.inputs.origin, (original["start"] + len(original["target"]) - 1).ordinal)
        frozen = {w.inputs.key: Forecast((2.,3.), tuple((i / 10, (i / 5, i / 4))
                                                       for i in range(1, 10))) for w in windows}
        reference = official_metrics(test_data, [quantile_forecast(w, frozen[w.inputs.key], frequency="D")
                                                for w in windows], frequency="D")
        with tempfile.TemporaryDirectory() as directory:
            replay = backtest(list(reversed(windows)), spec=ForecastSpec("fixture:saved", "1", "1"),
                forecast=lambda x: frozen[x.key], cache=ArtifactCache(directory))
            restored = predictions_from_rows(windows, replay.rows)
            candidate = official_metrics(test_data, [quantile_forecast(w, p, frequency="D")
                                                    for w, p in zip(windows, restored)], frequency="D")
        pd.testing.assert_frame_equal(reference, candidate, check_exact=True)
        self.assertEqual(restored, [frozen[w.inputs.key] for w in windows])
        # Exercise the streaming full-manifest runner without materializing a dataset.
        import sqlite3
        from types import SimpleNamespace
        from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.gift_replay import run_configuration
        spec = ForecastSpec("fixture:deterministic", "1", "1")
        with tempfile.TemporaryDirectory() as directory:
            from pathlib import Path
            for iteration in range(2):
                with sqlite3.connect(":memory:") as index:
                    index.execute("CREATE TABLE windows (configuration TEXT, key TEXT PRIMARY KEY, digest TEXT)")
                    report = run_configuration("fixture/D/short", SimpleNamespace(test_data=test_data, freq="D"),
                        spec=spec, reference=ArtifactCache(Path(directory) / "frozen"),
                        replay=ArtifactCache(Path(directory) / "replay"), index=index)
                self.assertEqual(report["windows"], 6)
                self.assertEqual(report["unavailable_inputs_exposed"], 0)
                self.assertEqual(report["fixture_generation_calls"], 6 if iteration == 0 else 0)
                self.assertEqual(report["replay_cache_hits"], 0 if iteration == 0 else 6)


if __name__ == "__main__":
    unittest.main()
