import json
import sys
from pathlib import Path

from causilo_toolkit.cli import main

_SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "sales.csv"


def test_forecast_json(monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        ["causilo-toolkit", "forecast", str(_SAMPLE), "--time-col", "date",
         "--value-col", "revenue", "--horizon", "2", "--json"],
    )

    assert main() == 0
    rows = json.loads(capsys.readouterr().out)
    assert [row["timestamp"][:10] for row in rows] == ["2026-11-16", "2026-11-17"]
    assert all(isinstance(row["prediction"], (int, float)) for row in rows)


def test_forecast_missing_column(monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        ["causilo-toolkit", "forecast", str(_SAMPLE), "--time-col", "date",
         "--value-col", "sales", "--horizon", "2", "--json"],
    )

    assert main() == 1
    output = capsys.readouterr()
    assert not output.out
    assert "Available columns: ['date', 'revenue']" in json.loads(output.err)["error"]
