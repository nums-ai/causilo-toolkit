"""Deterministic serving contracts without Torch, GPU inference or wall waits."""

from collections import Counter
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tfm_toolkit.tools.decision.regression_prediction_intervals import serving


class Clock:
    def __init__(self):
        self.now = 0
        self.sync_calls = 0

    def read(self):
        return self.now

    def synchronize(self):
        self.sync_calls += 1
        self.now += 1_000_000


class Prepared:
    def __init__(self, clock, *, narrow_single_query=False, reject_native_calibration=False):
        self.clock = clock
        self.calls = []
        self.narrow = narrow_single_query
        self.reject_native_calibration = reject_native_calibration

    def predict(self, rows):
        self.calls.append(("point", len(rows)))
        self.clock.now += 2_000_000
        return pd.Series(0., index=rows.index)

    def quantiles(self, rows):
        self.calls.append(("quantiles", len(rows)))
        self.clock.now += 4_000_000
        if self.reject_native_calibration and len(rows) == 100:
            raise ValueError("native calibration unavailable")
        width = 1. if self.narrow and len(rows) == 1 else 10.
        return pd.DataFrame({"lower": -width, "upper": width}, index=rows.index)


class ServingTests(unittest.TestCase):
    def setUp(self):
        self.cal = pd.DataFrame({"x": np.zeros(100)})
        self.labels = pd.Series(np.zeros(100), index=self.cal.index)
        self.query = pd.DataFrame({"x": [0.,0.]}, index=[7,7])

    def measure(self, *, batches=(1,), **prepared_options):
        clock = Clock()
        prepared = Prepared(clock, **prepared_options)
        with patch.object(serving, "perf_counter_ns", side_effect=clock.read), patch.object(serving, "time_ns", side_effect=clock.read):
            result = serving.serving_measurements(prepared, self.cal, self.labels, self.query,
                {"latency_batches": list(batches), "warmup": 3, "repeats": 30}, 1.,
                synchronize=clock.synchronize)
        return result, prepared, clock

    def test_request_scope_common_point_cost_and_no_extra_inference(self):
        result, prepared, clock = self.measure()
        protocol = result["protocol"]
        self.assertEqual((protocol["seed"],protocol["warmup_per_cell"],protocol["rounds"],protocol["pairs_per_round"]), (42,20,30,10))
        self.assertEqual(protocol["units"], "milliseconds")
        self.assertEqual(protocol["legacy_timing_keys_ignored"], {"warmup":3,"repeats":30})
        # 640 point requests in the point cell; 320 common point requests in
        # each native cell; one additional point call calibrates outside timing.
        self.assertEqual(Counter(kind for kind, _ in prepared.calls), {"point":1281,"quantiles":1282})
        self.assertEqual(Counter(n for _,n in prepared.calls)[100], 3)
        self.assertEqual(clock.sync_calls, 2*2560 + 2*3)
        for key, cell in result["cells"].items():
            self.assertEqual(len(cell["round_ids"]), 300)
            self.assertEqual(Counter(cell["round_ids"]), {r:10 for r in range(30)})
            for arm in cell["arms"]:
                self.assertEqual(cell["sample_counts"][arm], {"attempted":300,"successful":300,"failed":0,"warmup_failed":0})
            self.assertEqual(cell["p95_ms"]["point"], 3.)
            self.assertEqual(cell["incremental_native_overhead_fraction"], 0.)
            if cell["route"] == "point":
                self.assertEqual(len(cell["observations"]), 640)
                self.assertEqual(cell["p95_ms"]["interval"], 3.)
                self.assertEqual(cell["total_point_overhead_fraction"], 0.)
            else:
                self.assertEqual(len(cell["observations"]), 960)
                self.assertEqual(cell["p95_ms"]["base"], 5.)
                self.assertEqual(cell["p95_ms"]["interval"], 5.)
                self.assertAlmostEqual(cell["total_point_overhead_fraction"], 2/3)
        # The fake clock adds1ms per sync. These3/5ms latencies prove pre-sync
        # is outside and post-sync inside both timed request boundaries.

    def test_fixed_schedule_balances_orders_and_randomizes_cells(self):
        first = serving.measurement_schedule([1,32,128])
        self.assertEqual(first, serving.measurement_schedule([1,32,128]))
        self.assertGreater(len({tuple(row) for row in first["cell_order_by_round"]}), 1)
        for key, cell in first["cells"].items():
            counts = Counter(tuple(order) for block in cell["measurement_orders"] for order in block)
            if cell["route"] == "point":
                self.assertEqual(set(counts.values()), {150})
                for block in cell["measurement_orders"]:
                    self.assertEqual(set(Counter(tuple(order) for order in block).values()), {5})
            else:
                self.assertEqual(len(counts), 6)
                self.assertEqual(set(counts.values()), {50})
            for round_cells in first["cell_order_by_round"]:
                self.assertEqual(round_cells.count(key), 1)

    def test_failed_cqr_requests_are_retained_without_hiding_other_cells(self):
        result, _, _ = self.measure(batches=(1,2), narrow_single_query=True)
        failed = result["cells"]["cqr/batch1"]
        self.assertEqual(failed["status"], "partial_failure")
        self.assertEqual(failed["sample_counts"]["interval"]["failed"], 300)
        self.assertEqual(failed["sample_counts"]["interval"]["warmup_failed"], 20)
        self.assertEqual(failed["raw_ms"]["interval"], [None]*300)
        self.assertIsNone(failed["p95_ms"]["interval"])
        self.assertEqual(failed["p95_ms"]["point"], 3.)
        self.assertEqual(failed["p95_ms"]["base"], 5.)
        self.assertIsNone(failed["total_point_overhead_fraction"])
        self.assertEqual(sum("error" in r for r in failed["observations"]), 320)
        for key, cell in result["cells"].items():
            if key != "cqr/batch1":
                self.assertEqual(cell["status"], "complete")

    def test_native_calibration_rejection_does_not_stop_point_comparators(self):
        result, _, _ = self.measure(reject_native_calibration=True)
        self.assertEqual(result["cells"]["point/batch1"]["status"], "complete")
        for route in ("cqr","native_scaled_cqr"):
            cell = result["cells"][route+"/batch1"]
            self.assertIn("native calibration unavailable", cell["calibration"]["rejected"])
            self.assertEqual(cell["p95_ms"]["point"], 3.)
            self.assertEqual(cell["p95_ms"]["base"], 5.)
            self.assertIsNone(cell["p95_ms"]["interval"])
            self.assertEqual(cell["sample_counts"]["interval"]["failed"], 300)

    def test_frozen_configuration_and_actual_batch_identity(self):
        prepared = Prepared(Clock())
        for config in ({"latency_batches":[1],"serving_seed":43},
                       {"latency_batches":[1],"serving_rounds":1},
                       {"latency_batches":[1],"serving_warmup":3},
                       {"latency_batches":[1],"serving_pairs_per_round":2},
                       {"latency_batches":[2,128]}, {"latency_batches":[0]}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                serving.serving_measurements(prepared,self.cal,self.labels,self.query,config,1.,synchronize=lambda:None)
        self.assertEqual(prepared.calls, [])

    def test_block_bootstrap_is_paired_reproducible_and_never_passes_a_gate(self):
        result, _, _ = self.measure()
        first = serving.block_bootstrap(result, iterations=20)
        self.assertEqual(first, serving.block_bootstrap(result, iterations=20))
        self.assertEqual(first["family_size"], 9)
        self.assertIn("not assessed", first["gate_status"])
        cell = first["cells"]["native_scaled_cqr/batch1"]
        self.assertEqual(cell["incremental_native_overhead_fraction"]["pointwise_95_percent_interval"], [0.,0.])
        np.testing.assert_allclose(cell["total_point_overhead_fraction"]["pointwise_95_percent_interval"], [2/3,2/3])
        failed, _, _ = self.measure(narrow_single_query=True)
        uncertainty = serving.block_bootstrap(failed, iterations=20)
        self.assertIn("unavailable", uncertainty["cells"]["cqr/batch1"]["total_point_overhead_fraction"])
        self.assertIn("pointwise_95_percent_interval", uncertainty["cells"]["native_scaled_cqr/batch1"]["total_point_overhead_fraction"])


if __name__ == "__main__":
    unittest.main()
