"""Reproducible held-out evaluation. Run large workloads in bounded remote jobs."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import resource
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd

from . import ResidualOutlierDetector

MANIFEST = Path(__file__).with_name("adbench-manifest.json")
TABPFN_35_SHA256 = "ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3"


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    if "torch" in sys.modules:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def synchronize():
    if "torch" in sys.modules:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()


def split_adbench(X, y, seed, train_cap=None):
    """Independent reproduction of pinned upstream sampling/split/scaler order.

    Use a private RandomState to preserve upstream RNG state after sampling.
    Source IDs expose the upstream duplicate-before-split overlap explicitly.
    Labels remain evaluator-only and are never returned for training.
    """
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import MinMaxScaler
    rng = np.random.RandomState(seed)
    ids = np.arange(len(y))
    if len(y) < 1000:
        ids = rng.choice(ids, 1000, replace=True)
    elif len(y) > 10000:
        ids = rng.choice(ids, 10000, replace=False)
    positions = np.arange(len(ids))
    tr, te = train_test_split(positions, test_size=.3, shuffle=True,
                             stratify=np.asarray(y)[ids], random_state=rng)
    scaler = MinMaxScaler().fit(np.asarray(X)[ids[tr]])
    train = scaler.transform(np.asarray(X)[ids[tr]])
    query = np.asarray(X)[ids[te]]
    if train_cap is not None and len(tr) > train_cap:
        keep = np.sort(np.random.default_rng(seed).choice(len(tr), train_cap, replace=False))
        tr, train = tr[keep], train[keep]
    meta = dict(train_ids=ids[tr].tolist(), test_ids=ids[te].tolist(),
                duplicate_source_overlap=int(len(np.intersect1d(ids[tr], ids[te]))),
                original_rows=len(y), sampled_rows=len(ids), train_cap=train_cap,
                query_scale=scaler.scale_.tolist(), query_offset=scaler.min_.tolist())
    split_hash = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    meta["split_sha256"] = split_hash
    return pd.DataFrame(train), pd.DataFrame(query), np.asarray(y)[ids[te]], meta


def metrics(y, scores):
    from sklearn.metrics import average_precision_score, roc_auc_score
    if len(scores) != len(y) or not np.isfinite(scores).all():
        raise ValueError("Every held-out row must have a finite score.")
    k = math.ceil(.01 * len(y))
    # Stable input-order tie break is part of the frozen review-budget protocol.
    top = np.argsort(-np.asarray(scores), kind="stable")[:k]
    return dict(ap=float(average_precision_score(y, scores, pos_label=1)),
                auroc=float(roc_auc_score(y, scores)),
                precision_at_1pct=float(np.asarray(y)[top].mean()), review_rows=k)


class QueryTransform:
    """Include train-fitted MinMax query transforms in end-to-end batch timing."""
    def __init__(self, scorer, split):
        self.scorer = scorer
        self.scale = np.asarray(split["query_scale"])
        self.offset = np.asarray(split["query_offset"])

    def fit(self, train):
        self.scorer.fit(train)
        return self

    def score_samples(self, query):
        transformed = pd.DataFrame(query.to_numpy() * self.scale + self.offset,
                                   index=query.index, columns=query.columns)
        return self.scorer.score_samples(transformed)


class PyODScorer:
    def __init__(self, route, seed):
        if importlib.metadata.version("pyod") != "3.6.9":
            raise RuntimeError("Benchmark requires PyOD==3.6.9.")
        if route == "pyod-knn":
            from pyod.models.knn import KNN
            self.model = KNN()  # published defaults, including n_jobs=1
        else:
            from pyod.models.iforest import IForest
            self.model = IForest(random_state=seed)

    def fit(self, X):
        self.model.fit(X.to_numpy())
        return self

    def score_samples(self, X):
        return self.model.decision_function(X.to_numpy())


class OfficialDensity:
    """Unpatched external specialist. Its scoring-time refits are timed."""
    def __init__(self, args):
        from tabpfn import TabPFNClassifier, TabPFNRegressor
        from tabpfn_extensions.unsupervised import TabPFNUnsupervisedModel
        for package, expected in [("tabpfn", "10.3.0"), ("tabpfn-extensions", "0.6.3")]:
            if importlib.metadata.version(package) != expected:
                raise RuntimeError(f"Require {package}=={expected}")
        if not args.checkpoint:
            raise ValueError("Explicit licensed TabPFN 3.5 checkpoint path required.")
        options = dict(model_path=args.checkpoint, device=args.device,
                       n_estimators=3, random_state=args.seed)
        self.model = TabPFNUnsupervisedModel(tabpfn_clf=TabPFNClassifier(**options),
                                           tabpfn_reg=TabPFNRegressor(**options))
        self.permutations = args.permutations

    def fit(self, X):
        self.model.fit(X.to_numpy())
        return self

    def score_samples(self, X):
        return -np.asarray(self.model.outliers(X.to_numpy(), n_permutations=self.permutations))


def make_scorer(args):
    if args.route.startswith("pyod-"):
        return PyODScorer(args.route, args.seed)
    if args.route == "tabpfn-density":
        return OfficialDensity(args)
    package, version = {"causilo-residual":("causilo","1.5.1"),
                        "kumo-residual":("structured-data-models","0.3.0"),
                        "tabpfn-residual":("tabpfn","10.3.0")}[args.route]
    if importlib.metadata.version(package) != version:
        raise RuntimeError(f"Require {package}=={version}")
    # Import the framework before evaluate() seeds the first preparation.
    # Optional model imports otherwise occur lazily inside backend.prepare().
    import torch
    from tfm_toolkit.backends import Causilo, KumoTabular, TabPFN
    if args.route == "causilo-residual":
        factory = lambda: Causilo("regression", device=args.device, random_state=args.seed)
    elif args.route == "kumo-residual":
        factory = lambda: KumoTabular(device=args.device, size=args.kumo_size, seed=args.seed)
    else:
        if not args.checkpoint:
            raise ValueError("Explicit licensed TabPFN checkpoint path required.")
        factory = lambda: TabPFN(model_path=args.checkpoint, device=args.device, seed=args.seed)
    return ResidualOutlierDetector(factory, reuse=not args.disable_reuse,
                                   max_targets=args.max_targets, seed=args.seed)


def evaluate(scorer, train, query, y, *, seed, repeats=3, batch_size=256):
    """Warm, then retain each partial batch. Synchronize GPU before/after timing."""
    seed_all(seed)
    synchronize()
    start = time.perf_counter()
    scorer.fit(train)
    synchronize()
    fit_seconds = time.perf_counter() - start
    scorer.score_samples(query.iloc[:min(batch_size, len(query))])
    synchronize()
    all_scores, latencies, totals = [], [], []
    for repeat in range(repeats):
        seed_all(seed)
        scores, elapsed = [], []
        for start in range(0, len(query), batch_size):
            synchronize()
            before = time.perf_counter()
            result = scorer.score_samples(query.iloc[start:start+batch_size])
            synchronize()
            elapsed.append(time.perf_counter() - before)
            scores.extend(np.asarray(result, dtype=float).reshape(-1))
        all_scores.append(np.asarray(scores))
        latencies.extend(elapsed)
        totals.append(sum(elapsed))
    result = metrics(y, all_scores[0])
    result.update(fit_seconds=fit_seconds, warm_p95_seconds=float(np.percentile(latencies, 95)),
                  batch_seconds=latencies, total_batch_seconds=totals, repeats=repeats,
                  batch_size=batch_size, scored_rows=len(query), train_rows=len(train),
                  feature_columns=train.shape[1],
                  repeat_max_score_delta=max(float(np.max(np.abs(s-all_scores[0]))) for s in all_scores),
                  peak_rss_platform_units=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if "torch" in sys.modules:
        import torch
        if torch.cuda.is_available():
            result["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
            result["accelerator"] = torch.cuda.get_device_name()
    return result, all_scores[0]



def model_assets(args):
    """Hash existing local checkpoint bytes; never download during reporting."""
    if args.route.startswith("pyod"):
        return []
    if args.route.startswith("tabpfn"):
        return [dict(path=args.checkpoint, sha256=digest(args.checkpoint),
                     model="TabPFN-3.5", repository="Prior-Labs/tabpfn_3_5")]
    from huggingface_hub import try_to_load_from_cache
    if args.route.startswith("causilo"):
        repo, revision = "nums-ai/causilo-1.5", "4ca2275bae85014a19422e8c18fcf8f24c5c14e1"
        filenames = ["regressor/config.json", "regressor/model.safetensors"]
    else:
        repo, revision = "nvidia/Kumo-Tabular", "v1.0.1"
        filenames = [f"{args.kumo_size}/regressor.pt"]
    assets = []
    for filename in filenames:
        path = try_to_load_from_cache(repo, filename, revision=revision)
        if not isinstance(path, str):
            raise ValueError(f"Cannot locate actual cached checkpoint {repo} {revision} {filename}")
        assets.append(dict(repository=repo, revision=revision, filename=filename,
                           path=path, sha256=digest(path)))
    return assets


def provenance(args):
    packages = {}
    for p in ["numpy", "pandas", "scipy", "scikit-learn", "torch", "safetensors", "huggingface-hub", "pyod", "causilo", "structured-data-models",
              "tabpfn", "tabpfn-extensions"]:
        try:
            packages[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            pass
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True))
    except subprocess.CalledProcessError:
        commit, dirty = "unknown", True
    return dict(config=vars(args), packages=packages, git_commit=commit, git_dirty=dirty,
                python=sys.version, platform=platform.platform(), hostname=platform.node(),
                job_id=os.environ.get("SLURM_JOB_ID"), manifest_sha256=digest(MANIFEST),
                checkpoint_sha256=digest(args.checkpoint) if args.checkpoint else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", choices=["pyod-knn", "pyod-iforest", "causilo-residual",
                        "kumo-residual", "tabpfn-residual", "tabpfn-density"], required=True)
    parser.add_argument("--data", help="Local approved ADBench npz, never downloaded automatically")
    parser.add_argument("--manifest-path", help="Exact relative dataset path from frozen manifest")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--train-cap", type=int)
    parser.add_argument("--max-targets", type=int)
    parser.add_argument("--disable-reuse", action="store_true")
    parser.add_argument("--checkpoint")
    parser.add_argument("--kumo-size", choices=["small", "medium", "large"], default="large")
    parser.add_argument("--permutations", type=int, choices=[1, 3, 10], default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--preflight", action="store_true", help="Compare scores with unrelated query rows")
    args = parser.parse_args()
    if args.repeats < 1 or (args.train_cap is not None and args.train_cap < 2):
        parser.error("repeats >=1 and train-cap >=2 required")
    if args.synthetic == bool(args.data):
        parser.error("Choose exactly one of --synthetic or --data")
    if args.route.startswith("tabpfn") and os.environ.get("FAST_TEST_MODE"):
        parser.error("Unset FAST_TEST_MODE for the official specialist")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    record = dict(status="failed", provenance=dict(config=vars(args), manifest_sha256=digest(MANIFEST)))
    if args.synthetic:
        record.update(source="synthetic", suite="synthetic", seed=args.seed)
    else:
        for entry in json.loads(MANIFEST.read_text())["files"]:
            if entry["path"] == args.manifest_path:
                record.update(source=entry["source"], suite=entry["suite"], seed=args.seed,
                              dataset_path=entry["path"])
    try:
        record["provenance"] = provenance(args)
        if args.route.startswith("tabpfn") and record["provenance"]["checkpoint_sha256"] != TABPFN_35_SHA256:
            raise ValueError("Require the pinned standard TabPFN 3.5 checkpoint SHA256")
        if args.synthetic:
            rng = np.random.default_rng(args.seed)
            base = rng.normal(size=384)
            X = np.c_[base, base * 2 + rng.normal(0, .05, len(base))]
            train, query = pd.DataFrame(X[:128]), pd.DataFrame(X[128:])
            y = np.zeros(len(query), dtype=int)
            y[-16:] = 1
            query.iloc[-16:, 1] += 8
            record.update(source="synthetic", suite="synthetic", seed=args.seed,
                          split_sha256=hashlib.sha256(X.tobytes()).hexdigest())
        else:
            manifest = json.loads(MANIFEST.read_text())
            entry = next(e for e in manifest["files"] if e["path"] == args.manifest_path)
            record.update(source=entry["source"], suite=entry["suite"], seed=args.seed,
                          dataset_path=entry["path"])
            if args.seed not in entry["seeds"]:
                raise ValueError("Seed is outside frozen upstream schedule")
            with open(args.data, "rb") as stream:
                data_bytes = stream.read()
            blob = hashlib.sha1(b"blob " + str(len(data_bytes)).encode() + b"\0" + data_bytes).hexdigest()
            if blob != entry["git_blob_sha1"]:
                raise ValueError("Dataset bytes do not match pinned Git blob")
            data = np.load(args.data, allow_pickle=False)
            prep_start = time.perf_counter()
            train, query, y, split = split_adbench(data["X"], data["y"], args.seed, args.train_cap)
            record.update(source=entry["source"], suite=entry["suite"], seed=args.seed,
                          dataset_path=entry["path"], dataset_sha256=digest(args.data), split=split,
                          preprocessing_seconds=time.perf_counter()-prep_start)
        construction_start = time.perf_counter()
        scorer = make_scorer(args)
        record["scorer_construction_seconds"] = time.perf_counter()-construction_start
        if not args.synthetic:
            scorer = QueryTransform(scorer, split)
        result, scores = evaluate(scorer, train, query, y, seed=args.seed, repeats=args.repeats)
        if args.preflight:
            try:
                count = min(16, len(query))
                seed_all(args.seed)
                alone = np.asarray(scorer.score_samples(query.iloc[:count]), dtype=float)
                seed_all(args.seed)
                combined = np.asarray(scorer.score_samples(query.iloc[:min(128,len(query))]), dtype=float)[:count]
                record["query_sensitivity"] = dict(probe_rows=count,
                    combined_rows=min(128,len(query)), max_abs_delta=float(np.max(np.abs(alone-combined))),
                    allclose_rtol_1e5_atol_1e6=bool(np.allclose(alone,combined,rtol=1e-5,atol=1e-6)))
            except Exception as error:
                record["preflight_error"] = repr(error)
        fitted = scorer.scorer if isinstance(scorer,QueryTransform) else scorer
        if isinstance(fitted,ResidualOutlierDetector):
            record["selected_targets"] = [v.item() if isinstance(v,np.generic) else v for v in fitted.targets_]
        predictions = output.with_suffix(".npz")
        np.savez(predictions, y=y, scores=scores)
        try:
            record["model_assets"] = model_assets(args)
        except Exception as error:
            record["model_assets_error"] = repr(error)
        record.update(status="ok", metrics=result, predictions=str(predictions),
                      predictions_sha256=digest(predictions))
    except Exception as error:
        record.update(error=repr(error), traceback=traceback.format_exc())
    output.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(json.dumps(record, indent=2, sort_keys=True))
    if record["status"] != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
