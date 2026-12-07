"""Tiny Arrow round trips, bounded parts, and commit-boundary failure checks."""

from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

try:
    import pyarrow.parquet as pq
except ImportError:
    pq = None

from tfm_toolkit.tools.evaluation.rolling_forecast_backtests import (
    ArtifactCache, Forecast, ForecastSpec, Observation, Window, backtest,
)
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests import streaming_sink as sink_module
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.model_workload import forecast_id


def window(origin=2, timestamps=(11, 12), targets=(4., None)):
    return Window.from_observations(configuration="fixture/D/short", series_id="series",
        target="target", origin=origin, timestamps=timestamps, targets=targets,
        observations=[Observation(i, float(i), i) for i in range(origin + 1)])


def prediction(value):
    inputs = getattr(value, "inputs", value)
    point = tuple(float(t) + .125 for t in inputs.timestamps)
    return Forecast(point, tuple((q / 10, tuple(v + q / 10 - .5 for v in point)) for q in range(1, 10)))


def metrics(value, predicted):
    return dict(absolute_error=sum(abs(a-b) for a,b in zip(value.targets, predicted.point) if a is not None),
                missing=sum(a is None for a in value.targets))


def row_key(row):
    return tuple(row[k] for k in ("forecast_id", "configuration", "series_id", "target", "origin", "timestamp")) + (
        -1 if row["quantile"] is None else row["quantile"],)


@unittest.skipIf(pq is None, "Optional reference environment pyarrow is required")
class StreamingSinkTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.spec = ForecastSpec("fixture:native", "1", "1")

    def write(self, path, values, *, batch_rows=3):
        with sink_module.StreamingOutputSink(path, batch_rows=batch_rows) as output:
            for value in values:
                output.append(value, self.spec, prediction(value), metrics(value, prediction(value)))
            return output.finish()

    def test_roundtrip_matches_backtest_rows_scores_and_per_window_payload_digests(self):
        value = window()
        expected = backtest([value], spec=self.spec, forecast=prediction,
            scorer=metrics, cache=ArtifactCache(self.root / "cache"))
        path = self.root / "output"
        manifest = self.write(path, [value])
        self.assertEqual(list(sink_module.iter_committed_rows(path)), expected.rows)
        self.assertEqual(list(sink_module.iter_committed_scores(path)), expected.scores)
        with sqlite3.connect(path / "index.sqlite") as index:
            actual = index.execute("SELECT rows_digest,scores_digest,tensors_digest FROM windows").fetchone()
        canonical = lambda value: sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        self.assertEqual(actual[0], canonical(expected.rows))
        self.assertEqual(actual[1], canonical(expected.scores[0]))
        self.assertEqual(actual[2], canonical(dict(forecast_id=forecast_id(self.spec), window_key=value.inputs.key,
            forecast=dict(point=expected.forecasts[0].point, quantiles=expected.forecasts[0].quantiles))))
        counts = manifest["counts"]
        self.assertEqual((counts["windows"],counts["rows"],counts["scores"]), (1,20,1))
        self.assertEqual((counts["actual_null"],counts["actual_valid"],counts["quantile_null"]), (10,10,2))
        self.assertEqual((counts["target_null"],counts["target_valid"]), (1,1))
        self.assertEqual(len(manifest["schemas"]["rows"]), 10)
        self.assertTrue(all(item["sha256"] and item["bytes"] > 0 for item in manifest["files"]))

    def test_append_order_independent_digests_and_numeric_origins_allow_overlapping_targets(self):
        values = [window(2), window(10)]
        first = self.write(self.root / "forward", values)
        second = self.write(self.root / "reverse", reversed(values))
        self.assertEqual(first["logical_digests"], second["logical_digests"])
        self.assertEqual(first["counts"], second["counts"])
        with sqlite3.connect(self.root / "reverse/index.sqlite") as index:
            self.assertEqual(index.execute("SELECT origin FROM windows ORDER BY forecast_id,configuration,series_id,target,origin").fetchall(), [(2,), (10,)])
            self.assertEqual(dict((r[1],r[2]) for r in index.execute("PRAGMA table_info(windows)"))["origin"], "INTEGER")
        forward = sorted(sink_module.iter_committed_rows(self.root / "forward"), key=row_key)
        reverse = sorted(sink_module.iter_committed_rows(self.root / "reverse"), key=row_key)
        self.assertEqual(forward, reverse)
        self.assertEqual(len(forward),40)

    def test_batch_and_footer_metadata_are_bounded_even_for_longer_single_horizon(self):
        value = window(timestamps=tuple(range(11,22)), targets=tuple(None if i % 2 else float(i) for i in range(11)))
        with patch.object(sink_module, "_PART_BATCHES", 2):
            manifest = self.write(self.root / "parts", [value], batch_rows=3)
        self.assertEqual(manifest["max_buffered_records"]["rows"], 3)
        self.assertLessEqual(manifest["max_buffered_records"]["scores"], 3)
        row_parts = [item for item in manifest["files"] if item["path"].startswith("rows/")]
        self.assertGreater(len(row_parts), 1)
        for item in row_parts:
            metadata = pq.ParquetFile(self.root / "parts" / item["path"]).metadata
            self.assertLessEqual(metadata.num_row_groups, 2)
            for i in range(metadata.num_row_groups):
                self.assertLessEqual(metadata.row_group(i).num_rows, 3)
                self.assertEqual(metadata.row_group(i).column(0).compression, "ZSTD")
                self.assertIn("RLE_DICTIONARY", metadata.row_group(i).column(0).encodings)
        self.assertEqual(manifest["counts"]["rows"], 110)

    def test_duplicate_forecast_window_aborts_but_distinct_specs_are_allowed(self):
        path = self.root / "duplicate"
        output = sink_module.StreamingOutputSink(path, batch_rows=2)
        value = window()
        output.append(value,self.spec,prediction(value),{})
        with self.assertRaisesRegex(ValueError,"Duplicate forecast window"):
            output.append(value,self.spec,prediction(value),{})
        self.assertFalse((path / sink_module.COMMIT_MARKER).exists())
        self.assertTrue(all(writer is None for writer in output._writers.values()))
        with self.assertRaisesRegex(RuntimeError,"aborted"):
            output.finish()
        with sink_module.StreamingOutputSink(self.root / "different-specs") as output:
            for spec in (self.spec, ForecastSpec("fixture:native","1","2")):
                output.append(value,spec,prediction(value),{})
            self.assertEqual(output.finish()["counts"]["windows"],2)

    def test_invalid_prediction_or_int64_overflow_cannot_commit(self):
        for name,value,forecast in (("invalid",window(),Forecast((1.,))),
                ("overflow",window(timestamps=(1 << 63, (1 << 63)+1)),prediction(window()))):
            path = self.root / name
            output = sink_module.StreamingOutputSink(path)
            with self.assertRaises(ValueError):
                output.append(value,self.spec,forecast,{})
            self.assertFalse((path / sink_module.COMMIT_MARKER).exists())
            with self.assertRaises(RuntimeError):
                output.finish()

    def test_exceptional_context_exit_leaves_no_marker_and_readers_refuse_it(self):
        path = self.root / "aborted"
        with self.assertRaisesRegex(RuntimeError,"preempted"):
            with sink_module.StreamingOutputSink(path,batch_rows=2) as output:
                value = window()
                output.append(value,self.spec,prediction(value),{})
                raise RuntimeError("preempted")
        self.assertFalse((path / sink_module.COMMIT_MARKER).exists())
        with self.assertRaisesRegex(ValueError,"COMMITTED"):
            list(sink_module.iter_committed_rows(path))

    def test_write_or_final_directory_fsync_failure_removes_marker_and_closes(self):
        path = self.root / "write-error"
        output = sink_module.StreamingOutputSink(path,batch_rows=1)
        with patch.object(output,"_flush",side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError,"disk full"):
                output.append(window(),self.spec,prediction(window()),{})
        self.assertFalse((path / sink_module.COMMIT_MARKER).exists())
        path = self.root / "fsync-error"
        output = sink_module.StreamingOutputSink(path)
        output.append(window(),self.spec,prediction(window()),{})
        original = sink_module._fsync
        root_syncs = []
        def fail_last(target, *, directory=False):
            if Path(target) == path.absolute() and directory:
                root_syncs.append(True)
                if len(root_syncs) == 2:
                    raise OSError("final fsync failed")
            return original(target,directory=directory)
        with patch.object(sink_module,"_fsync",side_effect=fail_last):
            with self.assertRaisesRegex(OSError,"final fsync failed"):
                output.finish()
        self.assertFalse((path / sink_module.COMMIT_MARKER).exists())

    def test_existing_destination_is_preserved_and_physical_tampering_is_detected(self):
        path = self.root / "existing"
        path.mkdir()
        (path / "precious").write_text("unchanged")
        with self.assertRaises(FileExistsError):
            sink_module.StreamingOutputSink(path)
        self.assertEqual((path / "precious").read_text(),"unchanged")
        manifest = self.write(self.root / "committed",[window()])
        first = next(item for item in manifest["files"] if item["path"].startswith("rows/"))
        (self.root / "committed" / first["path"]).write_bytes(b"corrupted")
        with self.assertRaisesRegex(ValueError,"checksum differs"):
            list(sink_module.iter_committed_rows(self.root / "committed"))

    def test_normal_context_commits_and_metrics_follow_workload_nonfinite_json_policy(self):
        path = self.root / "normal"
        with sink_module.StreamingOutputSink(path) as output:
            output.append(window(),self.spec,prediction(window()),dict(undefined=float("nan"),missing=None))
        self.assertTrue((path / sink_module.COMMIT_MARKER).exists())
        records = list(sink_module.iter_committed_scores(path))
        self.assertEqual(records[0]["metrics"],dict(undefined={"nonfinite_float":"nan"},missing=None))
        first = output.finish()
        first["counts"]["rows"] = -1
        self.assertEqual(output.finish()["counts"]["rows"],20)


if __name__ == "__main__":
    unittest.main()
