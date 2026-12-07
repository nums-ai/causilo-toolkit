"""Canonical global spec/window selection, independent of execution sharding.

This metadata-only plan does not prove that observed windows match their counts.
Pair it with verified source manifests and the per-window SQLiteWindowManifest.
"""

from dataclasses import dataclass
from hashlib import sha256
import json
from collections.abc import Mapping

from .model_workload import forecast_id
from .replay import ForecastSpec


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class GlobalWorkloadPlan:
    configuration_counts: tuple[tuple[str, int], ...]
    forecast_ids: tuple[str, ...]
    required_configurations: tuple[str, ...]

    @classmethod
    def build(cls, configuration_windows, specifications, *, required_configurations=None):
        """Freeze verified counts and sorted spec IDs for one backend's workload.

        ``configuration_windows`` is a mapping or an iterable of (name,count).
        Pass the entire official manifest as required_configurations for a full
        sweep; omitting it explicitly creates a subset plan, never full coverage.
        """
        rows = list(configuration_windows.items() if isinstance(configuration_windows, Mapping)
                    else configuration_windows)
        counts = {}
        for name, count in rows:
            if not isinstance(name, str) or not name or name in counts:
                raise ValueError("Configuration names must be nonempty and unique.")
            if type(count) is not int or count <= 0:
                raise ValueError("Every configuration requires a positive plain integer window count.")
            counts[name] = count
        if not counts:
            raise ValueError("Supply nonempty verified window counts.")
        specs = tuple(specifications)
        if len(specs) != 3 or not all(isinstance(spec, ForecastSpec) for spec in specs):
            raise ValueError("Supply exactly three original ForecastSpec configurations.")
        ids = tuple(sorted(forecast_id(spec) for spec in specs))
        if len(set(ids)) != 3 or len({spec.backend for spec in specs}) != 1:
            raise ValueError("Three distinct specifications must use the same backend.")
        required = () if required_configurations is None else tuple(required_configurations)
        if required_configurations is not None:
            if (not required or any(not isinstance(name, str) or not name for name in required)
                    or len(set(required)) != len(required) or set(required) != set(counts)):
                raise ValueError("Window counts must cover the required manifest exactly once.")
        return cls(tuple(sorted(counts.items())), ids, tuple(sorted(required)))

    @property
    def windows(self):
        return sum(count for _, count in self.configuration_counts)

    @property
    def combinations(self):
        return self.windows * len(self.forecast_ids)

    @property
    def interruption_end(self):
        # Integer arithmetic preserves floor(40% * total), including large totals.
        return self.combinations * 2 // 5

    def _offset(self, configuration):
        offset = 0
        for name, count in self.configuration_counts:
            if name == configuration:
                return offset, count
            offset += count
        raise KeyError(configuration)

    def _end(self, end):
        end = self.interruption_end if end is None else end
        if type(end) is not int or not 0 <= end <= self.combinations:
            raise ValueError("Prefix end must lie within the global combinations.")
        return end

    def global_rank(self, configuration, specification_id, window_rank):
        offset, count = self._offset(configuration)
        if type(window_rank) is not int or not 0 <= window_rank < count:
            raise ValueError("Local window rank is outside its configuration.")
        try:
            spec_rank = self.forecast_ids.index(specification_id)
        except ValueError as error:
            raise KeyError(specification_id) from error
        return spec_rank * self.windows + offset + window_rank

    def local_selection_end(self, configuration, *, end=None):
        """Return run_stream_arm.selection_end for a configuration's manifest.

        The union of these local prefixes is exactly the single global prefix,
        even when configurations live on different workers or arrive out of order.
        Never round 40% separately for each configuration.
        """
        end = self._end(end)
        offset, count = self._offset(configuration)
        return sum(max(0, min(count, end - rank * self.windows - offset))
                   for rank in range(len(self.forecast_ids)))

    def to_dict(self):
        rows = []
        offset = 0
        for name, count in self.configuration_counts:
            rows.append(dict(configuration=name, windows=count, global_window_offset=offset,
                             global_window_stop=offset+count,
                             interruption_local_end=self.local_selection_end(name)))
            offset += count
        result = dict(schema=1, scope="global workload selection metadata; execution/parity unverified",
            required_manifest_supplied=bool(self.required_configurations),
            required_configurations=list(self.required_configurations), configurations=rows,
            forecast_ids=list(self.forecast_ids), windows=self.windows, combinations=self.combinations,
            interruption_end=self.interruption_end, rank_base=0,
            rank_rule="spec_rank * global_windows + configuration_offset + local_window_rank",
            ordering="forecast_id; configuration; per-configuration canonical WindowKey",
            selection_rule="global rank < floor(2 * total_combinations / 5)")
        result["sha256"] = sha256(_json(result).encode()).hexdigest()
        return result
