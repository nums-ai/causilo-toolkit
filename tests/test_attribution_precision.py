"""Small CPU/stub contracts for diagnostic orchestration; no live models."""

import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tfm_toolkit.tools.interpretation.per_prediction_feature_attribution import precision_diagnostic as diagnostic
from tfm_toolkit.tools.interpretation.per_prediction_feature_attribution import validate_batch_game
from tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.model_smoke import fixtures


class Matmul:
    def __init__(self, tuple_supported):
        self.tuple_supported = tuple_supported
        self.fp32_precision = "tf32"
        self.allow_fp16_accumulation = True
        self._values = {"allow_fp16_reduced_precision_reduction": True,
                        "allow_bf16_reduced_precision_reduction": True}
        self._split = {name: True for name in self._values}

    def __getattr__(self, name):
        if name in self._values:
            return self._values[name]
        if name.endswith("_split_k") and name[:-8] in self._split:
            return self._split[name[:-8]]
        raise AttributeError(name)

    def __setattr__(self, name, value):
        values = self.__dict__.get("_values", {})
        if name in values:
            if isinstance(value, tuple):
                if not self.tuple_supported:
                    raise TypeError("Legacy boolean-only flag")
                values[name], self._split[name] = value
            else:
                values[name], self._split[name] = value, True
        else:
            object.__setattr__(self, name, value)


def fake_torch(tuple_supported=True):
    return SimpleNamespace(backends=SimpleNamespace(fp32_precision="tf32",
        cuda=SimpleNamespace(matmul=Matmul(tuple_supported), math_sdp_enabled=lambda: True),
        cudnn=SimpleNamespace(fp32_precision="tf32")))


class PrecisionDiagnosticTests(unittest.TestCase):
    def test_import_has_no_torch_requirement_and_masks_match_live_guard(self):
        with patch.dict(sys.modules, {"torch": None}):
            importlib.reload(diagnostic)
        for task, context, labels, query in fixtures():
            rows, identity = diagnostic.mixed_rows(context.iloc[:32], query)
            expected = validate_batch_game(lambda frame: pd.Series(0., index=frame.index),
                                           context.iloc[:32], query)
            self.assertEqual(identity["masks_hex"], expected["masks_hex"])
            self.assertEqual(identity["donor_positions"], expected["donor_positions"])
            self.assertEqual(rows.shape, (16, 3))
            self.assertTrue(rows.dtypes.equals(context.dtypes))

    def test_public_policy_records_tuple_or_boolean_reduction_controls(self):
        for supported in (True, False):
            torch = fake_torch(supported)
            before = diagnostic.precision_snapshot(torch)
            result = diagnostic.configure_precision(torch, "strict_gemm")
            self.assertEqual(result["before"], before)
            self.assertEqual(result["after"]["cuda_matmul_fp32_precision"], "ieee")
            self.assertFalse(result["after"]["allow_fp16_accumulation"])
            self.assertFalse(result["after"]["allow_fp16_reduced_precision_reduction"])
            self.assertEqual(result["after"]["allow_fp16_reduced_precision_reduction_split_k"], not supported)
            self.assertEqual(result["reduction_assignment_api"]["allow_fp16_reduced_precision_reduction"],
                             "tuple_no_reduction_no_split_k" if supported else "boolean_only_split_k_not_controlled")
            self.assertFalse(result["sdk_precision_override"])

    def test_native_policy_does_not_mutate_flags(self):
        torch = fake_torch()
        result = diagnostic.configure_precision(torch, "native")
        self.assertEqual(result["before"], result["after"])
        self.assertEqual(result["reduction_assignment_api"], {})

    def test_parity_records_negative_experiment_without_raising(self):
        rows = pd.DataFrame({"x": np.arange(16, dtype=float)})
        updates = []
        measured = diagnostic.parity_checks(lambda frame: frame.x + len(frame) * .001,
                                            rows, lambda result: updates.append(len(result["checks"])))
        self.assertFalse(measured["all_checks_within_tolerance"])
        self.assertTrue(measured["checks"]["repeat_four_singletons"]["passed"])
        self.assertFalse(measured["checks"]["partition_16"]["passed"])
        self.assertEqual(len(measured["checks"]["repeat_32"]["observed"]), 32)
        self.assertEqual(measured["checks"]["reverse_16_restored"]["reference"], measured["singleton_values"])
        self.assertEqual(updates[0], 0)
        self.assertEqual(updates[-1], 7)
        self.assertEqual(measured["checks"]["partition_2"]["rtol"], 1e-5)
        self.assertEqual(measured["checks"]["partition_2"]["atol"], 1e-6)

    def test_matrix_uses_12_sequential_subprocesses_and_negative_parity_is_not_failure(self):
        calls = []
        def run(command, timeout):
            self.assertEqual(command[2], diagnostic.MODULE)
            self.assertGreater(timeout, 0)
            self.assertLessEqual(timeout, 65)
            output = Path(command[command.index("--output") + 1])
            output.write_text(json.dumps({"status": "completed", "phase": "finished",
                                           "all_checks_within_tolerance": False}))
            calls.append(command)
            return SimpleNamespace(returncode=0)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "matrix.json"
            argv = ["diagnostic", "--output", str(output), "--commit", "a" * 40]
            with patch.object(sys, "argv", argv), \
                    patch.object(diagnostic, "verify_source", return_value={"commit": "a" * 40}), \
                    patch.object(diagnostic, "execution_identity", return_value={"request_id": "b" * 32}), \
                    patch.object(diagnostic.subprocess, "run", side_effect=run):
                diagnostic.main()
            payload = json.loads(output.read_text())
            self.assertEqual(len(calls), 12)
            self.assertEqual(payload["status"], "completed")
            self.assertEqual(payload["measured_configurations"], 12)
            self.assertTrue(all(not c["all_checks_within_tolerance"] for c in payload["configurations"]))
            self.assertEqual(payload["acceptance"], "not_assessed")

    def test_timeout_keeps_partial_inventory_and_is_not_a_parity_measurement(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "timeouts.json"
            argv = ["diagnostic", "--output", str(output), "--commit", "a" * 40]
            with patch.object(sys, "argv", argv), \
                    patch.object(diagnostic, "verify_source", return_value={"commit": "a" * 40}), \
                    patch.object(diagnostic, "execution_identity", return_value={"request_id": "b" * 32}), \
                    patch.object(diagnostic.subprocess, "run", side_effect=subprocess.TimeoutExpired("child", 65)):
                with self.assertRaises(SystemExit):
                    diagnostic.main()
            payload = json.loads(output.read_text())
            self.assertEqual(len(payload["configurations"]), 12)
            self.assertEqual(payload["measured_configurations"], 0)
            self.assertEqual(payload["status"], "incomplete_setup_or_time_budget")

    def test_fixed_shape_can_conform_to_its_own_game_without_matching_native_singletons(self):
        rows = pd.DataFrame({"x": np.arange(16, dtype=float)})
        predict = lambda frame: frame.x + len(frame) * .001
        native = rows.x.to_numpy() + .001
        updates = []
        result = diagnostic.padding_audit(predict, rows, native,
                                           lambda progress: updates.append(len(progress["shapes"][0]["canonical"])))
        self.assertTrue(result["distinct_from_original_singleton_dispatch"])
        self.assertFalse(result["compatibility_or_latency_claim"])
        for shape in result["shapes"]:
            self.assertTrue(shape["own_game_within_tolerance"])
            self.assertFalse(shape["delta_from_original_native_singleton"]["passed"])
            self.assertEqual(shape["native_cost_including_all_padding"]["requests"], 18)
            self.assertEqual(shape["native_cost_including_all_padding"]["scored_rows"], 18 * shape["native_batch_rows"])
            self.assertEqual(len(shape["canonical"]), 16)
            self.assertEqual(len(shape["canonical"][0]["all_native_values"]), shape["native_batch_rows"])
            self.assertEqual(shape["duplicate_position_max_absolute_error"], 0.)
        self.assertEqual(updates[0], 0)
        self.assertEqual(updates[-1], 16)

    def test_padding_audit_rejects_a_truly_query_coupled_function(self):
        rows = pd.DataFrame({"x": np.arange(16, dtype=float)})
        predict = lambda frame: frame.x + frame.x.mean()
        result = diagnostic.padding_audit(predict, rows, rows.x.to_numpy() * 2)
        for shape in result["shapes"]:
            self.assertTrue(shape["delta_from_original_native_singleton"]["passed"])
            self.assertFalse(shape["own_game_within_tolerance"])
            self.assertFalse(shape["mixed_padded"]["passed"])
            self.assertFalse(shape["reversed_padded_restored"]["passed"])


if __name__ == "__main__":
    unittest.main()
