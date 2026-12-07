from importlib.util import find_spec
from pathlib import Path
import json
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from tfm_toolkit.tools.context.time_series_forecasting_context import ForecastContextBuilder
from tfm_toolkit.tools.context.time_series_forecasting_context.gift_eval import (
    _combine_shard_timing, _entry, _first_process_forecast, batches, dataset_path, score_saved,
)


class OfficialWindowTests(unittest.TestCase):
    def test_paths_and_fixed_rolling_batch(self):
        self.assertEqual(dataset_path("m4_monthly/M/short"), ("m4_monthly", "short"))
        self.assertEqual(dataset_path("sz_taxi/15T/long"), ("SZ_TAXI/15T", "long"))
        self.assertEqual(dataset_path("saugeen/D/short"), ("saugeenday/D", "short"))
        entries = [
            {"item_id": item, "start": pd.Period("2024-01-01", freq="D"), "target": np.arange(n)}
            for item in ("a", "b") for n in (4, 6)
        ]
        dataset = SimpleNamespace(windows=2, prediction_length=2, test_data=SimpleNamespace(input=entries))
        group, = list(batches(dataset, 2))
        for batch, expected in zip(group, (4, 6), strict=True):
            self.assertEqual([window.series_id for window in batch], ["a", "b"])
            self.assertEqual([len(window.history) for window in batch], [expected] * 2)

    def test_timestamps_match_official_periods_for_all_frequency_families(self):
        for frequency in ("Y", "Q", "M", "W-SUN", "D", "h", "15min", "10min", "5min", "10s"):
            with self.subTest(frequency=frequency):
                start = pd.Period("2024-11-19 03:44:17", freq=frequency)
                window = _entry({"start": start, "target": np.arange(20), "item_id": "a"}, 3)
                result = ForecastContextBuilder().build(
                    window.history, cutoff=window.history.index[-1],
                    freq=window.freq, horizon=window.horizon,
                )
                expected = pd.period_range(start + 20, periods=3).to_timestamp()
                self.assertEqual(result.query_keys.timestamp.tolist(), expected.tolist())

    def test_group_shards_restore_timing_order_and_reject_gaps(self):
        parts = [
            {"total_groups": 3, "group_indices": [0, 2], "first_batch_seconds": 1,
             "untimed_warmup_seconds": 3, "warm_blocks_seconds": [[1, 2], [3, 4], [9, 10], [11, 12]]},
            {"total_groups": 3, "group_indices": [1], "first_batch_seconds": 2,
             "untimed_warmup_seconds": 2, "warm_blocks_seconds": [[5, 6], [7, 8]]},
        ]
        timing = _combine_shard_timing(parts, repeats=2, windows=2, total_groups=3)
        self.assertEqual(timing["warm_blocks_seconds"], np.arange(1, 13).reshape(-1, 2).tolist())
        self.assertEqual(timing["samples"], 12)
        parts[1]["group_indices"] = [2]
        with self.assertRaisesRegex(ValueError, "official series groups"):
            _combine_shard_timing(parts, repeats=2, windows=2, total_groups=3)

    def test_single_run_checks_every_official_timing_sample(self):
        timing = {"first_batch_seconds": 4.0, "warm_blocks_seconds": [[1.0, 2.0], [1.5, 2.5]],
                  "samples": 10}
        expected = {"repeats": 2, "windows": 2, "total_groups": 1}
        complete = _combine_shard_timing([timing], **expected)
        self.assertEqual(complete["samples"], 4)
        self.assertEqual(complete["first_batch_seconds"], 4.0)
        with self.assertRaisesRegex(ValueError, "every repeat and origin"):
            _combine_shard_timing([{**timing, "warm_blocks_seconds": [[1.0, 2.0]]}], **expected)
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            _combine_shard_timing([{**timing, "warm_blocks_seconds": [[1.0, 0.0], [1.5, 2.5]]}], **expected)

    def test_first_process_forecast_uses_worker_order_and_skips_empty_groups(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            observed = {"z/D/short": None, "y/D/short": 2.0, "a/D/short": 0.5}
            coverage = {name: {"state": "predicted"} for name in observed}
            for name, elapsed in observed.items():
                path = root / name.replace("/", "__")
                path.mkdir()
                (path / "timing.json").write_text(json.dumps({"first_batch_seconds": elapsed}))
            self.assertEqual(_first_process_forecast(root, coverage), {
                "configuration": "y/D/short", "first_batch_seconds": 2.0,
            })
            coverage["z/D/short"] = {"state": "failed"}
            self.assertIsNone(_first_process_forecast(root, coverage))

    @unittest.skipUnless(find_spec("gluonts"), "optional official scoring dependency")
    def test_official_scorer_matches_keys_after_reordering(self):
        from gluonts.dataset.split import split

        targets = [
            {"item_id": item, "start": pd.Period("2024-01-01", freq="D"), "target": np.arange(10, dtype=float)}
            for item in ("a", "b")
        ]
        _, template = split(targets, offset=-4)
        test_data = template.generate_instances(prediction_length=2, windows=2, distance=2)
        dataset = SimpleNamespace(freq="D", prediction_length=2, test_data=test_data)
        records = []
        for observed, label in test_data:
            start = label["start"]
            records.append({
                "series_id": observed["item_id"],
                "origin": (start - 1).start_time.isoformat(),
                "timestamps": pd.period_range(start, periods=2).to_timestamp().map(lambda x: x.isoformat()).tolist(),
                "quantiles": [label["target"].tolist()] * 9,
            })
        with TemporaryDirectory() as directory:
            file = Path(directory) / "forecasts.jsonl"
            file.write_text("\n".join(json.dumps(record) for record in reversed(records)) + "\n")
            reference = score_saved(dataset, file, include_forecast_digest=True)
            self.assertEqual(reference["mase"], 0.0)
            self.assertEqual(reference["crps"], 0.0)
            other = Path(directory) / "other.jsonl"
            file.write_text("\n".join(json.dumps(record) for record in records[::2]) + "\n")
            other.write_text("\n".join(json.dumps(record) for record in records[1::2]) + "\n")
            self.assertEqual(score_saved(dataset, other, file, include_forecast_digest=True), reference)
            with self.assertRaisesRegex(ValueError, "Duplicate forecast key"):
                score_saved(dataset, file, file)
            with self.assertRaisesRegex(ValueError, "Missing official window forecast"):
                score_saved(dataset, file)
            records[0]["quantiles"][0][0] -= 1
            file.write_text("\n".join(json.dumps(record) for record in records) + "\n")
            self.assertNotEqual(
                score_saved(dataset, file, include_forecast_digest=True)["forecast_sha256"],
                reference["forecast_sha256"],
            )
            records[0]["timestamps"].reverse()
            file.write_text("\n".join(json.dumps(record) for record in records) + "\n")
            with self.assertRaisesRegex(ValueError, "timestamps differ"):
                score_saved(dataset, file)
