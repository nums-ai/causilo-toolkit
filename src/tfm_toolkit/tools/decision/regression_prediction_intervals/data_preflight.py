"""Audit source and calibration eligibility remotely, without fitting models."""
import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path

import numpy as np

from .capture import source_policy, write_json
from .manifest import INVENTORY_SHA256
from .protocol import calibration_partition
from .source_data import load_published_source


def validate_decisions(inventory, decisions):
    """Validate the entire permission ledger before scheduling source work."""
    names={r["dataset"] for r in inventory["splits"]}
    if set(decisions["datasets"])!=names:
        raise ValueError("Permission decisions must cover exactly all pinned datasets.")
    for name,decision in decisions["datasets"].items():
        if decision["status"] not in {"approved_basis","pending_basis"}:
            raise ValueError(f"Unknown permission-basis status: {name}.")
        if decision["status"]=="approved_basis" and not (decision.get("basis") and decision.get("evidence_url")):
            raise ValueError(f"Approved research basis requires evidence and a recorded basis: {name}.")
    return names


def preflight(inventory, decisions, data, output, *, source_commit, request_id):
    canonical=json.dumps(inventory,sort_keys=True,separators=(',',':')).encode()
    if hashlib.sha256(canonical).hexdigest()!=INVENTORY_SHA256:
        raise ValueError("Require the unchanged pinned inventory.")
    names=validate_decisions(inventory,decisions)
    output.mkdir(parents=True,exist_ok=True)
    ledger={"scope":"source/calibration preflight only; no model or quality result",
        "git_commit":source_commit,"request_id":request_id,"seed":42,
        "permission_decisions_sha256":hashlib.sha256(json.dumps(decisions,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
        "datasets":{},"runs":[]}
    for expected in inventory["splits"]:
        decision=decisions["datasets"][expected["dataset"]]
        status=expected["status"] if expected["status"]=="ineligible" else (
            "planned" if decision["status"]=="approved_basis" else "not_run_permission_basis")
        ledger["runs"].append(dict(dataset=expected["dataset"],split_id=expected["split_id"],
            regime=expected["regime"],status=status,reason=expected["reason"] if status=="ineligible" else
            ("predeclared before source loading" if status=="planned" else "existing source-specific research/access basis needs evidence")))
    path=output/"ledger.json"
    write_json(path,ledger)  # Declare every attempt before any source outcomes.
    expected_by_id={(r["dataset"],r["split_id"]):r for r in inventory["splits"]}
    digest=lambda rows:hashlib.sha256(np.asarray(rows,dtype='<i8').tobytes()).hexdigest()
    for name in sorted(names):
        entries=[r for r in ledger["runs"] if r["dataset"]==name and r["status"]=="planned"]
        if not entries:
            continue
        source=None
        try:
            policy=source_policy(expected_by_id[(name,entries[0]["split_id"])])
            source=load_published_source(data,name,policy)
            ledger["datasets"][name]={"receipt_sha256":source.receipt_sha256,"receipt":source.receipt,
                "rows":len(source.X),"features":source.X.shape[1],
                "schema":{str(c):str(t) for c,t in source.X.dtypes.items()},"separation_policy":policy}
        except Exception as error:
            for entry in entries:
                entry.update(status="source_rejected",reason=f"{type(error).__name__}: {error}")
            write_json(path,ledger)
            continue
        for entry in entries:
            try:
                expected=expected_by_id[(name,entry["split_id"])]
                if source_policy(expected)!=policy:
                    raise ValueError("Inconsistent pinned policy within dataset.")
                split=source.splits[entry["split_id"]]
                train,test=(np.asarray(split[k],dtype=np.int64) for k in ("train","test"))
                if (len(train)!=expected["train_rows"] or len(test)!=expected["test_rows"]
                        or digest(train)!=expected["official_train_sha256"]
                        or digest(test)!=expected["official_test_sha256"]):
                    raise ValueError("Published official rows differ from pinned inventory.")
                groups,timestamps=source.validate_train_policy(train)
                proper,cal=calibration_partition(len(train),regime=expected["regime"],seed=42,
                    groups=groups,timestamps=timestamps)
                entry.update(status="eligible",reason="receipt, official rows and fixed calibration policy verified",
                    rows={"proper_train":len(proper),"calibration":len(cal),"test":len(test)},
                    row_hashes={"proper_train":digest(train[proper]),"calibration":digest(train[cal]),"test":digest(test)})
                if groups is not None:
                    entry["groups"]={"proper_train":int(groups.iloc[proper].nunique()),"calibration":int(groups.iloc[cal].nunique())}
                if timestamps is not None:
                    entry["time_boundary"]={"proper_max":str(timestamps.iloc[proper].max()),
                        "calibration_min":str(timestamps.iloc[cal].min())}
            except Exception as error:
                entry.update(status="partition_rejected",reason=f"{type(error).__name__}: {error}")
            write_json(path,ledger)
        del source
        gc.collect()
        print(json.dumps({"dataset":name,"statuses":dict(Counter(e["status"] for e in entries))}),flush=True)
    ledger["status_counts"]=dict(Counter(e["status"] for e in ledger["runs"]))
    ledger["complete_source_audit"]=not any(e["status"]=="planned" for e in ledger["runs"])
    ledger["full_success_criterion_met"]=False
    write_json(path,ledger)
    return ledger


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("inventory","decisions","data","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--source-commit",required=True)
    parser.add_argument("--request-id",required=True)
    args=parser.parse_args()
    result=preflight(json.loads(args.inventory.read_text()),json.loads(args.decisions.read_text()),
        args.data,args.output,source_commit=args.source_commit,request_id=args.request_id)
    print(json.dumps(result["status_counts"]),flush=True)


if __name__=="__main__":
    main()
