"""Legacy independent key oracle, including future schema compatibility."""

from dataclasses import asdict, dataclass, fields, make_dataclass, replace
from hashlib import sha256
import json
import unittest
from unittest.mock import patch

from tfm_toolkit.tools.evaluation.rolling_forecast_backtests import (
    ForecastInput, ForecastSpec, Observation,
)
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests import identity


def legacy(inputs, spec):
    return sha256(json.dumps({"schema": 1, "inputs": asdict(inputs), "spec": asdict(spec)},
        sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def fixture():
    inputs = ForecastInput("資料/15T/short", "A\\\"\n😀", "target", 30, (45, 60),
        (Observation(0, None, 0), Observation(15, -0., 15), Observation(30, 1.25e-100, 30)),
        (Observation(45, 1.25e100, 20, "known:날씨"),))
    spec = ForecastSpec("fixture:模型", "weights-α", "revision-β",
        json.dumps({"seed": 0, "nested": {"list": [None, True, -0., "東京"], "settings": {"x": 1}}}))
    return inputs, spec


class IdentityTests(unittest.TestCase):
    def test_byte_compatible_atomic_values_unicode_and_nested_settings(self):
        inputs, spec = fixture()
        self.assertEqual(identity.forecast_identity(inputs, spec), legacy(inputs, spec))
        with patch.object(identity, "asdict", side_effect=AssertionError("no deep-copy on normal public types")):
            self.assertEqual(identity.forecast_identity(inputs, spec), legacy(inputs, spec))

    def test_every_forecast_dependency_changes_identity(self):
        inputs, spec = fixture()
        original = identity.forecast_identity(inputs, spec)
        variants = [replace(inputs, configuration="other"), replace(inputs, series_id="other"),
            replace(inputs, target="other"), replace(inputs, origin=29),
            replace(inputs, timestamps=(46, 60)), replace(inputs, history=inputs.history[:-1]),
            replace(inputs, known_future=()), replace(inputs, history=tuple(reversed(inputs.history))),
            replace(inputs, history=(replace(inputs.history[0], value=0.),) + inputs.history[1:]),
            replace(inputs, known_future=(replace(inputs.known_future[0], available_at=21),)),
            replace(inputs, known_future=(replace(inputs.known_future[0], feature="another"),))]
        for changed in variants:
            with self.subTest(inputs=changed):
                self.assertEqual(identity.forecast_identity(changed, spec), legacy(changed, spec))
                self.assertNotEqual(identity.forecast_identity(changed, spec), original)
        for name, value in (("backend", "fixture:other"), ("model_revision", "2"),
                            ("implementation_revision", "2"), ("settings_json", '{"seed":1}')):
            changed = replace(spec, **{name: value})
            self.assertEqual(identity.forecast_identity(inputs, changed), legacy(inputs, changed))
            self.assertNotEqual(identity.forecast_identity(inputs, changed), original)

    def test_negative_zero_is_not_collapsed(self):
        inputs, spec = fixture()
        positive = replace(inputs, history=(inputs.history[0], replace(inputs.history[1], value=0.), inputs.history[2]))
        self.assertNotEqual(identity.forecast_identity(inputs, spec), identity.forecast_identity(positive, spec))
        self.assertEqual(identity.forecast_identity(positive, spec), legacy(positive, spec))

    def test_subclasses_with_added_dependencies_take_legacy_path(self):
        @dataclass(frozen=True)
        class ExtendedInput(ForecastInput):
            source_revision: str = "dataset-2"
        @dataclass(frozen=True)
        class ExtendedSpec(ForecastSpec):
            sampling_version: str = "sampling-2"
        @dataclass(frozen=True)
        class ExtendedObservation(Observation):
            release_revision: str = "release-2"
        inputs, spec = fixture()
        input_subclass = ExtendedInput(**{f.name: getattr(inputs, f.name) for f in fields(ForecastInput)})
        spec_subclass = ExtendedSpec(**asdict(spec))
        observation = ExtendedObservation(0, None, 0)
        variants = [(input_subclass, spec), (inputs, spec_subclass),
                    (replace(inputs, history=(observation,) + inputs.history[1:]), spec)]
        for x, s in variants:
            with self.subTest(kind=(type(x), type(s))):
                with patch.object(identity, "asdict", wraps=asdict) as fallback:
                    self.assertEqual(identity.forecast_identity(x, s), legacy(x, s))
                    self.assertEqual(fallback.call_count, 2)
        self.assertNotEqual(identity.forecast_identity(input_subclass, spec), identity.forecast_identity(inputs, spec))

    def test_added_base_dataclass_field_is_not_silently_dropped(self):
        inputs, spec = fixture()
        extra = fields(make_dataclass("FutureSchema", [("dataset_epoch", int)]))[0]
        object.__setattr__(inputs, "dataset_epoch", 7)
        future_fields = {**ForecastInput.__dataclass_fields__, "dataset_epoch": extra}
        with patch.object(ForecastInput, "__dataclass_fields__", future_fields):
            with patch.object(identity, "asdict", wraps=asdict) as fallback:
                self.assertEqual(identity.forecast_identity(inputs, spec), legacy(inputs, spec))
                self.assertEqual(fallback.call_count, 2)

    def test_custom_atomic_subclass_keeps_legacy_deepcopy_semantics(self):
        class CustomFloat(float):
            def __deepcopy__(self, memo):
                return 2.5
        inputs, spec = fixture()
        custom = replace(inputs, history=(Observation(0, CustomFloat(1.), 0),) + inputs.history[1:])
        with patch.object(identity, "asdict", wraps=asdict) as fallback:
            self.assertEqual(identity.forecast_identity(custom, spec), legacy(custom, spec))
            self.assertEqual(fallback.call_count, 2)

    def test_nonfinite_values_keep_legacy_rejection(self):
        inputs, spec = fixture()
        # ForecastInput's positional timestamps are not semantically validated
        # by the identity layer. JSON must still reject the same nonfinite values.
        for number in (float("nan"), float("inf"), -float("inf")):
            malformed = replace(inputs, timestamps=(number,))
            with self.assertRaises(ValueError):
                legacy(malformed, spec)
            with self.assertRaises(ValueError):
                identity.forecast_identity(malformed, spec)


if __name__ == "__main__":
    unittest.main()
