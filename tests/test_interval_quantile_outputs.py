"""Offline output-adaptation contracts, not evidence of real SDK coherence."""

from contextlib import nullcontext
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from tfm_toolkit.tools.decision.regression_prediction_intervals.backends.causilo import CausiloCapture
from tfm_toolkit.tools.decision.regression_prediction_intervals.backends.kumo import KumoCapture
from tfm_toolkit.tools.decision.regression_prediction_intervals.backends.tabpfn import TabPFNCapture


class FakeTensor:
    def __init__(self, values):
        self.values = values

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class FakeModel:
    def __init__(self, backend):
        self.backend = backend
        self.calls = []
        self.mode = "valid"

    def predict(self, rows, **kwargs):
        self.calls.append((rows.copy(), kwargs))
        if self.backend == "kumo":
            levels = [i/1000 for i in range(1, 1000)]
        elif kwargs.get("output_type") == "quantiles":
            levels = kwargs["quantiles"]
        else:
            return rows.x.to_numpy()+.5
        values = rows.x.to_numpy()[:, None] + np.asarray(levels)[None, :]
        if self.mode == "nan":
            values[0, :] = np.nan
        elif self.mode == "cross":
            values = values[:, ::-1]
        elif self.mode == "shape":
            values = values[:-1]
        elif self.mode == "complex":
            values = values.astype(complex)+1j
        if self.backend == "causilo":
            return values
        if self.backend == "tabpfn":
            return [values[:, i] for i in range(len(levels))]
        result = {f"q{round(p*1000):03d}": SimpleNamespace(numerical=FakeTensor(values[:, i]))
                  for i, p in enumerate(levels)}
        if self.mode == "missing":
            del result["q050"]
        return result


def prepared(backend):
    # Bypass checkpoint loading/fitting: this file owns only output adapters.
    cls = {"causilo": CausiloCapture, "kumo": KumoCapture, "tabpfn": TabPFNCapture}[backend]
    adapter = cls.__new__(cls)
    adapter.model = FakeModel(backend)
    adapter._columns = ("x",)
    if backend == "kumo":
        adapter._stypes = {"x": "numerical"}
        adapter._torch = SimpleNamespace(inference_mode=nullcontext)
        adapter._table = lambda rows: rows
    return adapter


class QuantileOutputTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({"x": [8., 2., 8.]}, index=[8, 2, 8])

    def test_fake_full_grid_pair_and_median_preserve_rows_and_use_one_call_each(self):
        grid = [i/1000 for i in range(1, 1000)]
        for backend in ("causilo", "kumo", "tabpfn"):
            with self.subTest(backend=backend):
                adapter = prepared(backend)
                full = adapter.quantile_levels(self.X, grid)
                pair = adapter.quantile_levels(self.X, [.05, .95])
                median = adapter.quantile_levels(self.X, [.5])
                self.assertEqual(len(adapter.model.calls), 3)
                self.assertEqual(full.columns.tolist(), grid)
                self.assertEqual(pair.columns.tolist(), [.05, .95])
                self.assertEqual(pair.index.tolist(), [8, 2, 8])
                np.testing.assert_array_equal(pair.to_numpy(), full[[.05, .95]].to_numpy())
                np.testing.assert_array_equal(median.to_numpy(), full[[.5]].to_numpy())
                np.testing.assert_array_equal(pair.to_numpy(), [[8.05, 8.95], [2.05, 2.95], [8.05, 8.95]])
                if backend == "kumo":
                    self.assertTrue(all(not options for _, options in adapter.model.calls))
                else:
                    self.assertEqual(adapter.model.calls[1][1],
                                     {"output_type": "quantiles", "quantiles": [.05, .95]})

    def test_invalid_levels_reject_before_model_call(self):
        invalid = ([], [.95, .05], [.5, .5], [0], [1], [np.nan], [np.inf],
                   [True], [".5"], [.5+0j], None, .5)
        for backend in ("causilo", "kumo", "tabpfn"):
            adapter = prepared(backend)
            for levels in invalid:
                with self.subTest(backend=backend, levels=levels), self.assertRaises(ValueError):
                    adapter.quantile_levels(self.X, levels)
            self.assertEqual(len(adapter.model.calls), 0)

    def test_kumo_rejects_off_grid_without_rounding_other_backends_allow_it(self):
        adapter = prepared("kumo")
        for levels in ([.12345], [.5000000000000001]):
            with self.assertRaisesRegex(ValueError, "1/1000"):
                adapter.quantile_levels(self.X, levels)
        self.assertEqual(len(adapter.model.calls), 0)
        for backend in ("causilo", "tabpfn"):
            result = prepared(backend).quantile_levels(self.X, [.12345])
            self.assertEqual(result.columns.tolist(), [.12345])

    def test_bad_native_outputs_reject_after_one_call(self):
        for backend in ("causilo", "kumo", "tabpfn"):
            for mode in ("nan", "cross", "shape", "complex"):
                with self.subTest(backend=backend, mode=mode):
                    adapter = prepared(backend)
                    adapter.model.mode = mode
                    with self.assertRaisesRegex(ValueError, "invalid"):
                        adapter.quantile_levels(self.X, [.05, .95])
                    self.assertEqual(len(adapter.model.calls), 1)
        adapter = prepared("kumo")
        adapter.model.mode = "missing"
        with self.assertRaisesRegex(ValueError, "omitted"):
            adapter.quantile_levels(self.X, [.05, .95])

    def test_empty_queries_preserve_contract_without_native_call(self):
        for backend in ("causilo", "kumo", "tabpfn"):
            adapter = prepared(backend)
            result = adapter.quantile_levels(self.X.iloc[:0], [.001, .999])
            self.assertEqual(result.shape, (0, 2))
            self.assertEqual(result.columns.tolist(), [.001, .999])
            self.assertTrue(result.index.equals(self.X.iloc[:0].index))
            self.assertEqual(len(adapter.model.calls), 0)

    def test_existing_native_quantiles_and_points_keep_outputs(self):
        for backend in ("causilo", "kumo", "tabpfn"):
            with self.subTest(backend=backend):
                adapter = prepared(backend)
                native = adapter.native(self.X)
                self.assertEqual(native.columns.tolist(), ["lower", "median", "upper"])
                np.testing.assert_array_equal(native["median"], self.X.x+.5)
                pair = adapter.quantiles(self.X)
                self.assertEqual(pair.columns.tolist(), ["lower", "upper"])
                np.testing.assert_array_equal(pair, native[["lower", "upper"]])
                np.testing.assert_array_equal(adapter.predict(self.X), self.X.x+.5)
                self.assertEqual(len(adapter.model.calls), 3)


if __name__ == "__main__":
    unittest.main()
