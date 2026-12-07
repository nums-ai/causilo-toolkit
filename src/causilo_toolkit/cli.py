"""Command-line entry point for the toolkit."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .forecasting import forecast


def main() -> int:
    parser = argparse.ArgumentParser(prog="causilo-toolkit", description="Run Causilo from the terminal.")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("forecast", help="Forecast the next steps of a regularly spaced series.")
    command.add_argument("csv", type=Path, help="CSV containing historical observations")
    command.add_argument("--time-col", required=True, help="Column with ISO dates or timestamps")
    command.add_argument("--value-col", required=True, help="Column with numeric observations")
    command.add_argument("--horizon", required=True, type=int, help="Number of future steps")
    command.add_argument("--json", action="store_true", help="Emit JSON instead of CSV")
    args = parser.parse_args()
    try:
        result = forecast(
            pd.read_csv(args.csv), time_col=args.time_col, value_col=args.value_col, horizon=args.horizon
        )
    except (OSError, ValueError, OverflowError, RuntimeError) as exc:
        message = str(exc)
        if args.json:
            print(json.dumps({"error": message}), file=sys.stderr)
        else:
            print(f"Error: {message}", file=sys.stderr)
        return 1

    if args.json:
        print(result.to_json(orient="records", date_format="iso", date_unit="ns"))
    else:
        print(result.to_csv(index=False), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
