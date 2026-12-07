"""Pure tiny fixtures for the live request protocol, not real model evidence."""

import unittest

import numpy as np
import pandas as pd

from tfm_toolkit.tools.decision.regression_prediction_intervals.grid_capture import capture_grid


class CurvePrepared:
    def __init__(self, mode="coherent"):
        self.mode = mode
        self.calls = []

    def quantile_levels(self, rows, levels):
        if list(rows.columns) != ["x"]:
            raise AssertionError("Query labels or saved records leaked into model inputs.")
        self.calls.append((rows.copy(), list(levels)))
        values = rows.x.to_numpy()[:, None]+np.asarray(levels)[None, :]**2
        if self.mode == "list_length" and len(levels) != 999:
            values += .001
        elif self.mode == "batch" and len(rows) == 1:
            values += .001
        elif self.mode == "order" and len(rows) > 1 and rows.x.iloc[0] > rows.x.iloc[-1]:
            values += .001
        elif self.mode == "interior_cross":
            values[:, 100] = values[:, -1]+1
        elif self.mode == "nan":
            values[:, 100] = np.nan
        elif self.mode == "raises":
            raise RuntimeError("fixture SDK failure")
        result = pd.DataFrame(values, index=rows.index, columns=levels)
        if self.mode == "alignment":
            result = result.iloc[::-1]
        elif self.mode == "columns":
            result.columns = [str(p) for p in levels]
        elif self.mode == "nonnumeric":
            result = result.astype(str)
        return result


def fixtures(cal_rows=50):
    partitions = {}
    offset = 0
    for name, n in (("proper_train", 20), ("calibration", cal_rows), ("test", 5)):
        x = np.arange(offset, offset+n)/100
        X = pd.DataFrame({"x": x}, index=np.arange(n) % 3)
        record = pd.DataFrame({"lower": x+.05**2, "median": x+.5**2,
                               "upper": x+.95**2, "y": x+.5**2},
                              index=["saved-duplicate"]*n)
        if name == "calibration":
            record["y"] = x+(.5+np.arange(n)/1000)**2
        partitions[name] = X, record
        offset += n
    return partitions


class GridCaptureTests(unittest.TestCase):
    def assert_original_records(self, partitions, records):
        for name, (_, original) in partitions.items():
            self.assertIs(records[name], original)
            self.assertEqual(original.columns.tolist(), ["lower", "median", "upper", "y"])

    def test_curve_capture_selection_protocol_and_positional_duplicate_indices(self):
        partitions = fixtures()
        prepared = CurvePrepared()
        records, audit = capture_grid(prepared, partitions, scale=2.)
        self.assertEqual(audit["status"], "verified")
        self.assertEqual(audit["model_callback_calls"], 11)
        self.assertEqual(audit["cached_calibration_requests"], 6)
        self.assertEqual(len(prepared.calls), 11)
        self.assertEqual([s["selected_k"] for s in audit["selections"]], [40, 43, 44, 45, 47, 48])
        self.assertTrue(all(check["max_absolute_delta"] == 0 for check in audit["requests"]))
        self.assertEqual([c["name"] for c in audit["requests"]][-5:],
                         ["nominal90/test/full", "nominal90/test/prefix_1", "nominal90/test/prefix_32",
                          "nominal90/test/prefix_128", "nominal90/test/reversed_first_128"])
        self.assertEqual(audit["requests"][-1]["row_positions"], [4, 3, 2, 1, 0])
        for name, (X, original) in partitions.items():
            result = records[name]
            self.assertTrue(result.index.equals(original.index))
            pd.testing.assert_frame_equal(result[original.columns], original)
            np.testing.assert_array_equal(result.q123.to_numpy(), X.x.to_numpy()+.123**2)
            self.assertNotIn("q123", original)

    def test_full_grid_contract_failures_preserve_baselines(self):
        for mode in ("alignment", "columns", "interior_cross", "nan", "nonnumeric", "raises"):
            with self.subTest(mode=mode):
                partitions = fixtures()
                records, audit = capture_grid(CurvePrepared(mode), partitions, scale=2.)
                self.assertEqual(audit["status"], "rejected")
                self.assertEqual(audit["model_callback_calls"], 1)
                self.assertEqual(audit["requests"][-1]["status"], "rejected")
                self.assert_original_records(partitions, records)

    def test_native_agreement_uses_fixed_tolerance_without_adaptation(self):
        for column in ("lower", "median", "upper"):
            partitions = fixtures()
            partitions["proper_train"][1][column] += 4e-6
            records, audit = capture_grid(CurvePrepared(), partitions, scale=2.)
            self.assertEqual(audit["status"], "rejected")
            self.assertAlmostEqual(audit["requests"][0]["max_absolute_delta"], 4e-6)
            self.assertEqual(audit["absolute_tolerance"], 2e-6)
            self.assert_original_records(partitions, records)
        partitions = fixtures()
        partitions["proper_train"][1]["lower"] += 1e-6
        _, audit = capture_grid(CurvePrepared(), partitions, scale=2.)
        self.assertEqual(audit["status"], "verified")

    def test_list_length_batch_and_order_dependence_reject_grid_only(self):
        expected = {"list_length": "union_selected/proper_train", "batch": "nominal90/test/prefix_1",
                    "order": "nominal90/test/reversed_first_128"}
        for mode, failing_check in expected.items():
            with self.subTest(mode=mode):
                partitions = fixtures()
                records, audit = capture_grid(CurvePrepared(mode), partitions, scale=2.)
                self.assertEqual(audit["status"], "rejected")
                self.assertEqual(audit["requests"][-1]["name"], failing_check)
                self.assertAlmostEqual(audit["requests"][-1]["max_absolute_delta"], .001)
                self.assertEqual(len(audit["selections"]), 6)
                self.assert_original_records(partitions, records)

    def test_test_and_proper_train_labels_do_not_select_or_enter_queries(self):
        original = fixtures()
        changed = fixtures()
        for name in ("proper_train", "test"):
            changed[name][1]["y"] = 1e50
        prepared_a, prepared_b = CurvePrepared(), CurvePrepared()
        _, audit_a = capture_grid(prepared_a, original, scale=2.)
        _, audit_b = capture_grid(prepared_b, changed, scale=2.)
        self.assertEqual(audit_a, audit_b)
        for (rows_a, levels_a), (rows_b, levels_b) in zip(prepared_a.calls, prepared_b.calls):
            pd.testing.assert_frame_equal(rows_a, rows_b)
            self.assertEqual(levels_a, levels_b)

    def test_sentinel_and_insufficient_rank_are_selection_not_family_failures(self):
        partitions = fixtures()
        partitions["calibration"][1]["y"] = 100.
        records, audit = capture_grid(CurvePrepared(), partitions, scale=2.)
        self.assertEqual(audit["status"], "verified")
        self.assertEqual(audit["model_callback_calls"], 3)
        self.assertTrue(all(s["status"] == "rejected" and s["selected_k"] == 500 for s in audit["selections"]))
        self.assertIn("q999", records["test"])
        self.assertIn("no finite selection", audit["selected_level_coherence"])
        _, audit = capture_grid(CurvePrepared(), fixtures(cal_rows=9), scale=2.)
        self.assertEqual(audit["status"], "verified")
        self.assertEqual(len(audit["selections"]), 6)
        self.assertEqual(audit["selections"][-1]["status"], "rejected")
        self.assertIn("Insufficient", audit["selections"][-1]["reason"])

    def test_total_row_development_limit_rejects_without_model_calls(self):
        partitions = fixtures()
        prepared = CurvePrepared()
        records, audit = capture_grid(prepared, partitions, scale=2., max_rows=74)
        self.assertEqual(audit["status"], "rejected")
        self.assertIn("development", audit["reason"])
        self.assertEqual(audit["total_rows"], 75)
        self.assertEqual(prepared.calls, [])
        self.assert_original_records(partitions, records)


if __name__ == "__main__":
    unittest.main()
