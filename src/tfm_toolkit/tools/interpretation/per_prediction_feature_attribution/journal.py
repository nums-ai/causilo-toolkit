"""Append-only benchmark events and conservative recovery of interrupted runs.

Recover with ``python -m tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.journal
--journal run.json.journal.jsonl --output recovered.json``. Recovery never resumes
inference or supplies missing results. Journal records are fsynced after each event.
"""

import argparse
from copy import deepcopy
import json
import math
import os
import re
from pathlib import Path


VERSION = 1
ARRAYS = ("queries", "records", "warmups", "method_failures")


def _encoded(value):
    return json.dumps(value, allow_nan=False, default=str, separators=(",", ":")) + "\n"


class EventJournal:
    def __init__(self, path):
        self.path = Path(path)

    @classmethod
    def create(cls, path, header):
        encoded = _encoded({"kind": "header", "version": VERSION, "data": header})
        with Path(path).open("x", encoding="utf-8") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        return cls(path)

    def append(self, kind, data):
        encoded = _encoded({"kind": kind, "data": data})
        # O_APPEND enforces append-only writes; omit O_CREAT to reject deletion.
        descriptor = os.open(self.path, os.O_WRONLY | os.O_APPEND)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON object key in journal.")
        result[key] = value
    return result


def _truncated(error, text):
    return (error.msg.startswith("Unterminated string")
            or error.pos >= len(text.rstrip())
            or (error.msg == "Expecting value" and text[error.pos:].strip() in ("t", "tr", "tru", "f", "fa", "fal", "fals", "n", "nu", "nul"))
            or (error.msg.startswith("Invalid ") and re.search(r"\\u[0-9a-fA-F]{0,3}$", text))
            or (error.msg == "Expecting ',' delimiter" and re.search(r"(?:[:\[,])\s*-?(?:[0-9]+\.[0-9]*|[0-9]+[eE][+-]?[0-9]*)$", text)))


def _reject_constant(value):
    raise ValueError(f"Nonfinite JSON constant in journal: {value}.")


def _events(path):
    with Path(path).open("rb") as stream:
        for number, raw in enumerate(stream, 1):
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError as error:
                raise ValueError(f"Invalid UTF-8 in journal line {number}.") from error
            try:
                event = json.loads(text, object_pairs_hook=_unique_object,
                                   parse_constant=_reject_constant)
            except json.JSONDecodeError as error:
                if not raw.endswith(b"\n") and _truncated(error, text):
                    yield number, None
                    return
                raise ValueError(f"Malformed journal line {number}.") from error
            if not isinstance(event, dict):
                raise ValueError(f"Journal line {number} must contain an event object.")
            yield number, event


def recover(path):
    """Replay saved evidence only; reject duplicates and invalid state transitions."""
    result, coverage = None, {}
    active, fitted, closed = set(), set(), set()
    queries, completed, warmups, records, failures = {}, set(), {}, set(), set()
    count, ignored_tail, run_closed = 0, False, False
    for number, event in _events(path):
        if event is None:
            if result is None or run_closed:
                raise ValueError("Truncated data has no active journal run.")
            ignored_tail = True
            break
        kind, data = event.get("kind"), event.get("data")
        if result is None:
            if (kind != "header" or event.get("version") != VERSION
                    or set(event) != {"kind", "version", "data"} or not isinstance(data, dict)):
                raise ValueError("Journal must start with its versioned immutable header.")
            result = deepcopy(data)
            config = result.get("config")
            if (not isinstance(config, dict) or not isinstance(config.get("backend"), str)
                    or any(isinstance(config.get(key), bool) or not isinstance(config.get(key), int)
                           or config[key] < 1 for key in ("queries", "repeats"))):
                raise ValueError("Header requires backend and positive query/repeat counts.")
            for field in ARRAYS:
                if result.get(field, []) != []:
                    raise ValueError("Fresh journal header cannot contain accumulated result arrays.")
                result[field] = []
            for cell in result.get("coverage", []):
                name = cell["dataset"]
                if name in coverage or cell.get("status") not in ("not_run", "not_selected"):
                    raise ValueError("Header coverage must have unique, unstarted datasets.")
                coverage[name] = cell
            if not coverage:
                raise ValueError("Journal header requires dataset coverage.")
            count += 1
            continue
        if set(event) != {"kind", "data"} or not isinstance(data, dict) or kind == "header" or run_closed:
            raise ValueError(f"Invalid journal event at line {number}.")
        if kind == "run_complete":
            if data or active or any(c["status"] == "not_run" for c in coverage.values()):
                raise ValueError("Run close requires every selected dataset to have a saved terminal status.")
            run_closed = True
            count += 1
            continue
        name = data.get("dataset")
        if name not in coverage or coverage[name]["status"] == "not_selected":
            raise ValueError("Event dataset is outside the selected header coverage.")
        if data.get("backend", result["config"]["backend"]) != result["config"]["backend"]:
            raise ValueError("Event backend conflicts with immutable header.")
        cell = coverage[name]
        if any(key in data and data[key] != cell.get(key) for key in ("task_id", "exact_audit", "backend")):
            raise ValueError("Dataset event conflicts with immutable header identity.")
        if kind == "dataset_start":
            if name in active or name in closed or data.get("status") != "started" or data.get("queries_completed") != 0:
                raise ValueError("Duplicate or conflicting dataset start.")
            active.add(name)
            cell.update(data)
        elif kind in ("dataset_fit", "dataset_close"):
            if name not in active:
                raise ValueError("Dataset fit/close requires an active dataset.")
            if kind == "dataset_fit":
                if name in fitted or data.get("status") != "started" or data.get("queries_completed") != 0:
                    raise ValueError("Duplicate or conflicting dataset fit.")
                fitted.add(name)
            else:
                if data.get("status") not in ("completed", "completed_with_method_failures", "failed"):
                    raise ValueError("Dataset close requires a saved terminal status.")
                actual = sum(dataset == name for dataset, _ in completed)
                if data.get("queries_completed") != actual:
                    raise ValueError("Dataset close conflicts with saved query completions.")
                if data["status"].startswith("completed") and actual != result["config"]["queries"]:
                    raise ValueError("Completed dataset lacks all requested query completions.")
                active.remove(name)
                closed.add(name)
            cell.update(data)
        else:
            if name not in active or name not in fitted:
                raise ValueError("Query evidence requires an active fitted dataset.")
            position = data.get("query")
            if isinstance(position, bool) or not isinstance(position, int) or not 0 <= position < result["config"]["queries"]:
                raise ValueError("Invalid journal query position.")
            query_key = name, position
            if kind == "query":
                if query_key in queries:
                    raise ValueError("Duplicate or conflicting query oracle event.")
                prediction = data.get("prediction")
                if (isinstance(prediction, bool) or not isinstance(prediction, (int, float))
                        or not math.isfinite(prediction) or "oracle_values" not in data
                        or "coalition_values" not in data or not isinstance(data.get("reference_converged"), bool)):
                    raise ValueError("Malformed query oracle event.")
                queries[query_key] = prediction
                result["queries"].append(data)
                if "game_parity" in data:
                    cell.setdefault("game_parity", []).append({"query": position, **data["game_parity"]})
            elif kind == "query_complete":
                if query_key not in queries or query_key in completed:
                    raise ValueError("Duplicate or missing query completion evidence.")
                completed.add(query_key)
                actual = sum(dataset == name for dataset, _ in completed)
                if data.get("queries_completed") != actual:
                    raise ValueError("Conflicting query completion count.")
                cell["queries_completed"] = actual
            elif kind in ("warmup", "record", "failure"):
                if query_key not in queries or query_key in completed:
                    raise ValueError("Request event has no active saved query oracle.")
                if (not isinstance(data.get("method"), str) or not data["method"]
                        or isinstance(data.get("budget"), bool) or not isinstance(data.get("budget"), int)
                        or data["budget"] < 1):
                    raise ValueError("Request identity requires method and positive integer budget.")
                key = name, position, data["method"], data["budget"]
                if kind in ("warmup", "record"):
                    if any(isinstance(data.get(field), bool) or not isinstance(data.get(field), int)
                           or data[field] < 0 for field in ("requests", "scored_rows")):
                        raise ValueError("Request event has invalid saved native costs.")
                    elapsed = data.get("elapsed_ms")
                    if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed) or elapsed < 0:
                        raise ValueError("Request event has invalid elapsed time.")
                if kind == "warmup":
                    if key in warmups or data.get("status") not in ("completed", "failed"):
                        raise ValueError("Duplicate or conflicting warmup event.")
                    warmups[key] = data["status"]
                    result["warmups"].append(data)
                elif kind == "record":
                    repeat = data.get("repeat")
                    if isinstance(repeat, bool) or not isinstance(repeat, int) or not 0 <= repeat < result["config"]["repeats"]:
                        raise ValueError("Invalid timed repeat position.")
                    key = (*key, repeat)
                    if key in records or warmups.get(key[:-1]) != "completed":
                        raise ValueError("Duplicate timed record or missing completed warmup.")
                    if (not isinstance(data.get("values"), list) or "baseline" not in data
                            or data.get("prediction") != queries[query_key]):
                        raise ValueError("Timed record is malformed or conflicts with its original prediction.")
                    records.add(key)
                    result["records"].append(data)
                else:
                    if key in failures or not isinstance(data.get("reason"), str) or not data["reason"]:
                        raise ValueError("Duplicate or malformed method failure event.")
                    failures.add(key)
                    result["method_failures"].append(data)
            else:
                raise ValueError(f"Unknown journal event kind: {kind}.")
        count += 1
    if result is None:
        raise ValueError("Empty journal has no immutable header.")
    for name in active:
        coverage[name].update(status="interrupted", reason="Journal ended without a saved dataset terminal status.")
    result["journal_recovery"] = {"journal": str(Path(path).resolve()), "replayed_events": count,
                                  "truncated_tail_ignored": ignored_tail, "run_closed": run_closed,
                                  "inference_resumed": False}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journal", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        parser.error("Recovery output exists; choose a new file.")
    payload = recover(args.journal)
    encoded = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    with output.open("x", encoding="utf-8") as stream:
        stream.write(encoded)
    print(f"Recovered {len(payload['records'])} saved timed records; no inference resumed.")


if __name__ == "__main__":
    main()
