"""Versioned isolated-worker research capture with explicit dataset policies.

Provider calls live in this tool's backends package. Raw data/predictions stay
in private result storage; only aggregate evidence should be published.
"""

import argparse
import gc
import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from . import RegressionIntervals
from .backends.causilo import CausiloCapture
from .cohort import evaluate_cohort
from .manifest import INVENTORY_SHA256
from .protocol import calibration_partition, verify_partition_provenance
from .source_data import load_published_source
from .context import CONTEXT_LIMIT, select_model_context
from .features import CommonFeaturePreparation

CHECKPOINT_SHA256 = "0f4e40f1ca671dd5d85cbb159e7e638606274f02bc73cdf861265a10fedbf3be"


def file_hash(path):
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path,value):
    temporary=path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    temporary.replace(path)


def source_policy(expected):
    """Derive policy only from the checksum-pinned official inventory."""
    policy={"regime":expected["regime"]}
    if expected["group_on"]:
        policy["group_key"]=expected["group_on"]
    if expected["group_time_on"] or expected["time_on"]:
        policy["time_key"]=expected["group_time_on"] or expected["time_on"]
    return policy


def serving_measurements(prepared,X_cal,y_cal,X_test,config,scale):
    import torch
    results={}
    for route in ("point","cqr","native_scaled_cqr"):
        try:
            start=perf_counter()
            tool=RegressionIntervals(prepared,quantiles=prepared.quantiles if route!="point" else None,
                scale="native_width" if route=="native_scaled_cqr" else None,scale_floor=scale*1e-6).calibrate(X_cal,y_cal)
            calibration_seconds=perf_counter()-start
        except Exception as error:
            for size in config["latency_batches"]:
                results[f"{route}/batch{min(size,len(X_test))}"]={"phase":"calibration","rejected":f"{type(error).__name__}: {error}"}
            continue
        base=prepared.predict if route=="point" else prepared.quantiles
        for size in config["latency_batches"]:
            query=X_test.iloc[:size]
            try:
                for _ in range(config["warmup"]):
                    base(query);tool.predict(query)
                timings={"base":[],"interval":[]}
                for repeat in range(config["repeats"]):
                    calls=[("base",base),("interval",tool.predict)]
                    if repeat%2:
                        calls.reverse()
                    for name,call in calls:
                        torch.cuda.synchronize();start=perf_counter();call(query);torch.cuda.synchronize()
                        timings[name].append((perf_counter()-start)*1000)
                p95={k:float(np.percentile(v,95)) for k,v in timings.items()}
                results[f"{route}/batch{len(query)}"]={"batch_rows":len(query),"repeats":config["repeats"],
                    "warmup":config["warmup"],"calibration_seconds":calibration_seconds,"p95_ms":p95,
                    "overhead_fraction":p95["interval"]/p95["base"]-1,"raw_ms":timings}
            except Exception as error:
                results[f"{route}/batch{len(query)}"]={"phase":"serving","rejected":f"{type(error).__name__}: {error}"}
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--inventory",type=Path,required=True)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--weights",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--source-commit",required=True)
    parser.add_argument("--request-id",required=True)
    args=parser.parse_args()
    if hasattr(os,"sched_getaffinity"):
        os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
    config=json.loads(args.config.read_text())
    backend=config["backend"]
    if backend not in ("causilo","kumo","tabpfn"):
        raise ValueError("Unsupported backend capture route.")
    if config["dataset"]!="concrete_compressive_strength" and not config.get("permission_basis"):
        raise ValueError("Expanded captures must record the approved internal-research permission basis.")
    inventory=json.loads(args.inventory.read_text())
    if hashlib.sha256(json.dumps(inventory,sort_keys=True,separators=(',',':')).encode()).hexdigest()!=INVENTORY_SHA256:
        raise ValueError("Inventory differs from the pinned protocol.")
    if config["seed"]!=inventory["seed"]:
        raise ValueError("Capture seed must match the prespecified inventory seed.")
    args.output.mkdir(parents=True,exist_ok=True)
    write_json(args.output/"inventory.json",inventory)
    ledger={"scope":config["scope"],"provenance_policy":"strict","inventory":"inventory.json",
            "backends":[backend],"source_commit":args.source_commit,"request_id":args.request_id,"runs":[]}
    selected=set(config["split_ids"])
    valid={r["split_id"] for r in inventory["splits"] if r["dataset"]==config["dataset"]}
    if not selected or not selected <= valid:
        raise ValueError("Development split selection must be nonempty and within the pinned inventory.")
    for expected in inventory["splits"]:
        chosen=expected["dataset"]==config["dataset"] and expected["split_id"] in selected
        ledger["runs"].append({"backend":backend,"dataset":expected["dataset"],"split_id":expected["split_id"],
            "regime":expected["regime"],"status":"planned" if chosen else expected["status"],
            "reason":"prespecified development cohort" if chosen else expected["reason"]})
    ledger_path=args.output/"ledger.json"
    write_json(ledger_path,ledger)  # Predeclare before loading source outcomes.
    def record_setup_failure(phase,error):
        for entry in ledger["runs"]:
            if entry["status"]=="planned":
                entry.update(status="rejected",reason=f"{phase} {type(error).__name__}: {error}")
        write_json(ledger_path,ledger)
        write_json(args.output/"evaluation.json",evaluate_cohort(ledger,args.output))
    expected_dataset=[r for r in inventory["splits"] if r["dataset"]==config["dataset"]]
    policy=source_policy(expected_dataset[0])
    if any(source_policy(r)!=policy for r in expected_dataset):
        raise ValueError("Dataset has inconsistent pinned separation policies.")
    try:
        source=load_published_source(args.data,config["dataset"],policy)
    except Exception as error:
        record_setup_failure("source",error)
        raise
    X,y,splits,receipt_hash,receipt=source.X,source.y,source.splits,source.receipt_sha256,source.receipt
    try:
        checkpoint=(args.weights/"hub/models--nums-ai--causilo-1.5/snapshots"/config["checkpoint_revision"]/"regressor/model.safetensors"
                    if backend=="causilo" else args.weights/config["checkpoint_file"])
        checkpoint_sha=config.get("checkpoint_sha256",CHECKPOINT_SHA256)
        if file_hash(checkpoint)!=checkpoint_sha:
            raise ValueError("Checkpoint checksum differs from the pinned configuration.")
        import torch
        if not torch.cuda.is_available():
            raise ValueError("A real allocated CUDA device is required for this capture.")
    except Exception as error:
        record_setup_failure("backend setup",error)
        raise
    failures=0
    expected_lookup={(r["dataset"],r["split_id"]):r for r in inventory["splits"]}
    for entry in ledger["runs"]:
        if entry["status"]!="planned":
            continue
        split_id=entry["split_id"]
        try:
            expected=expected_lookup[(entry["dataset"],split_id)]
            split=splits[split_id]
            train,test=(np.asarray(split[k],dtype=np.int64) for k in ("train","test"))
            digest=lambda rows:hashlib.sha256(np.asarray(rows,dtype='<i8').tobytes()).hexdigest()
            if digest(train)!=expected["official_train_sha256"] or digest(test)!=expected["official_test_sha256"]:
                raise ValueError("Published official split differs from pinned train/test hashes.")
            groups,timestamps=source.validate_train_policy(train)
            proper_local,cal_local=calibration_partition(len(train),seed=config["seed"],regime=expected["regime"],
                groups=groups,timestamps=timestamps)
            proper,cal=train[proper_local],train[cal_local]
            context=select_model_context(proper,seed=config["seed"])
            start=perf_counter()
            feature_preparation=CommonFeaturePreparation().fit(X.iloc[proper])
            features=feature_preparation.transform(X)
            feature_preparation_seconds=perf_counter()-start
            scale=float(np.subtract(*np.percentile(y.iloc[proper],[75,25])))
            if scale<1e-12:scale=float(np.std(y.iloc[proper]))
            if scale<1e-12:scale=1.
            torch.cuda.reset_peak_memory_stats()
            start=perf_counter()
            if backend=="causilo":
                prepared=CausiloCapture(features.iloc[context],y.iloc[context],checkpoint=checkpoint,seed=config["seed"],max_context=CONTEXT_LIMIT)
                sdk="causilo"
            elif backend=="kumo":
                from .backends.kumo import KumoCapture
                prepared=KumoCapture(features.iloc[context],y.iloc[context],seed=config["seed"],n_estimators=config["n_estimators"],
                    stypes=feature_preparation.kumo_stypes,allow_feature_subsampling=config.get("kumo_native_feature_selection",False))
                sdk="structured-data-models"
            else:
                from .backends.tabpfn import TabPFNCapture
                prepared=TabPFNCapture(features.iloc[context],y.iloc[context],checkpoint=checkpoint,seed=config["seed"],n_estimators=config["n_estimators"])
                sdk="tabpfn"
            model_fit_seconds=perf_counter()-start
            records=[]
            ordinal={int(row):i for i,row in enumerate(train)}
            for partition,rows in (("proper_train",proper),("calibration",cal),("test",test)):
                native=prepared.native(features.iloc[rows])
                record=pd.DataFrame({"partition":partition,"row_position":rows,
                    "train_ordinal":[ordinal.get(int(row),-1) for row in rows],"y":y.iloc[rows].to_numpy(),
                    "prediction":prepared.predict(features.iloc[rows]).to_numpy(),
                    **{c:native[c].to_numpy() for c in ("lower","median","upper")}})
                if groups is not None:
                    record["calibration_group"]=source.groups.iloc[rows].to_numpy()
                if timestamps is not None:
                    normalized=dict(zip(train,timestamps.tolist()))
                    record["calibration_time"]=[normalized[int(row)] if int(row) in normalized
                        else source.timestamps.iloc[int(row)] for row in rows]
                records.append(record)
            predictions=pd.concat(records,ignore_index=True)
            metadata={"dataset":entry["dataset"],"official_split":split_id,"seed":config["seed"],
                "git_commit":args.source_commit,"request_id":args.request_id,
                "job_id":os.environ.get("SLURM_JOB_ID",args.request_id),"job_id_type":"Slurm" if os.environ.get("SLURM_JOB_ID") else "NUMS request",
                "capture_sha256":file_hash(Path(__file__)),"config":prepared.config,
                "capture_config":config,"capture_config_sha256":file_hash(args.config),
                "versions":{p:version(p) for p in (sdk,"torch","numpy","pandas","scikit-learn","MAPIE")},
                "device":torch.cuda.get_device_name(),"allocated_cpus":os.environ.get("SLURM_CPUS_PER_TASK"),
                "cpu_affinity":sorted(os.sched_getaffinity(0)),"checkpoint_revision":config["checkpoint_revision"],
                "checkpoint_sha256":checkpoint_sha,"dataset_receipt_sha256":receipt_hash,"dataset_receipt":receipt,
                "asset_ref":config["asset_ref"],"submission_asset_manifest_sha256":config["asset_manifest_sha256"],
                "model_fit_seconds":model_fit_seconds,"row_hashes":{k:digest(v) for k,v in (("proper_train",proper),("calibration",cal),("test",test))},
                "rows":{"proper_train":len(proper),"calibration":len(cal),"test":len(test)},
                "license":config.get("license","UCI Concrete CC BY4.0; Yeh1998 DOI10.24432/C5PK67; noncommercial Causilo research"),
                "external_reference":backend=="tabpfn"}
            metadata["feature_preparation"]=feature_preparation.metadata
            metadata["feature_preparation_seconds"]=feature_preparation_seconds
            metadata["model_context"]={"protocol":"common-caller-context200k-v1","limit":CONTEXT_LIMIT,"seed":config["seed"],
                "policy":"caller uniform no-replacement local positions; retain proper-pool order",
                "algorithm":"numpy.default_rng(seed).choice; sorted local positions; all rows unchanged below cap",
                "pool_rows":len(proper),"fit_rows":len(context),"pool_sha256":digest(proper),"fit_sha256":digest(context),
                "scope":"identical supplied contexts; provider-internal preprocessing/selection is separate"}
            metadata["separation_policy"]=policy
            metadata["permission_basis"]=config.get("permission_basis",metadata["license"])
            metadata["target_scale"]={"value":scale,"policy":"full proper-train IQR; if <1e-12 std; if <1e-12 one"}
            if config.get("native_grid"):
                metadata["quantile_grid_audit"]={"status":"pending","reason":"capture not yet completed"}
            verify_partition_provenance(predictions,metadata,expected,seed=config["seed"])
            metadata["peak_gpu_allocated_bytes"]=torch.cuda.max_memory_allocated()
            metadata["serving_status"]="pending" if split_id==config["latency_split"] else "not_requested"
            folder=args.output/split_id;folder.mkdir(exist_ok=True)
            predictions.to_csv(folder/"predictions.csv",index=False)
            write_json(folder/"metadata.json",metadata)
            entry.update(status="ready",reason="source receipt and strict partition provenance verified",
                predictions=f"{split_id}/predictions.csv",metadata=f"{split_id}/metadata.json")
            write_json(ledger_path,ledger)  # Preserve capture before expensive timing.
            if config.get("native_grid"):
                from .grid_capture import capture_grid
                partitions={name:(features.iloc[rows],records[i]) for i,(name,rows) in enumerate(
                    (("proper_train",proper),("calibration",cal),("test",test)))}
                grid_records,audit=capture_grid(prepared,partitions,scale,max_rows=config.get("grid_max_rows",2000))
                metadata["quantile_grid_audit"]=audit
                if audit["status"]=="verified":
                    predictions=pd.concat([grid_records[name] for name in ("proper_train","calibration","test")],ignore_index=True)
                    verify_partition_provenance(predictions,metadata,expected,seed=config["seed"])
                    temporary=folder/"predictions.csv.tmp"
                    predictions.to_csv(temporary,index=False)
                    temporary.replace(folder/"predictions.csv")
                write_json(folder/"metadata.json",metadata)
            if split_id==config["latency_split"]:
                metadata["serving_status"]="running"
                write_json(folder/"metadata.json",metadata)
                try:
                    protocol=config.get("serving_protocol","alternating-v1")
                    if protocol=="balanced-warm-serving-v2":
                        from .serving import serving_measurements as measure
                    elif protocol=="alternating-v1":
                        measure=serving_measurements
                    else:
                        raise ValueError("Unknown serving measurement protocol.")
                    metadata["serving_protocol"]=protocol
                    metadata["serving"]=measure(prepared,features.iloc[cal],y.iloc[cal],features.iloc[test],config,scale)
                    metadata["serving_status"]="complete"
                except Exception as error:
                    metadata["serving_status"]="failed"
                    metadata["serving_error"]=f"{type(error).__name__}: {error}"
            metadata["peak_gpu_allocated_bytes"]=torch.cuda.max_memory_allocated()
            write_json(folder/"metadata.json",metadata)
            del prepared
            gc.collect();torch.cuda.empty_cache()
        except Exception as error:
            failures+=1
            if entry["status"]=="ready":
                entry["post_capture_error"]=f"{type(error).__name__}: {error}"
            else:
                entry.update(status="rejected",reason=f"{type(error).__name__}: {error}")
        write_json(ledger_path,ledger)
        print(json.dumps({k:entry[k] for k in ("dataset","split_id","status","reason")}),flush=True)
    write_json(args.output/"evaluation.json",evaluate_cohort(ledger,args.output))
    raise SystemExit(1 if failures else 0)


if __name__=="__main__":
    main()
