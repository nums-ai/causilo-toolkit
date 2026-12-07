# Label Error Detection

Status: Implemented probability contract and planted fixtures. Full adoption
benchmark and independent real-error audit pending. No improvement claim.

## User workflow

- **When to use** — You have a single-label classification table, stable source
  row IDs, and a classifier returning all class probabilities. Prepare OOF
  folds that keep identical feature rows together. Use the ranked queue to
  decide which labels deserve human review.
- **Why use it** — Class-calibrated alternative-label evidence may prioritize
  more incorrect labels than raw self-confidence at the same review budget.
  This is a proposed benefit requiring the full evaluation below.
- **What to expect** — One row per input row, sorted by review priority, with
  source ID, input position, observed label, alternative label, score, and
  observed-label probability. Difficult correct rows may rank highly. Suggested
  labels are unverified; do not automatically overwrite them.

Run the [example](example.py) after `python -m pip install -e .`:

```sh
python -m tfm_toolkit.tools.evaluation.label_error_detection.example
```

The fixture ranks planted row `r2` first. It illustrates the API, not model quality.

### Public Python API

```python
from tfm_toolkit.tools.evaluation.label_error_detection import (
    collect_oof, rank_label_errors, review_budget,
)

# X: nonempty DataFrame, y: Series with exactly the same index/order.
# source_ids: unique nonmissing original IDs, independent of pandas index.
# fold_ids: one fold per row, with exact duplicate features in one fold.
# factory: a callable returning a fresh probability classifier each time.
oof = collect_oof(X, y, row_ids=source_ids, fold_ids=fold_ids,
                  estimator_factory=factory, classes=class_labels)
queue = rank_label_errors(y, oof, row_ids=source_ids)
review = queue.head(review_budget(len(X)))
```

The classifier contract is `fit(X, y)`, `classes_`, `predict_proba(X)`.
An ndarray output must preserve query order and have columns in `classes_`
order. A DataFrame must additionally preserve query index and class columns.
The collector checks dimensions, finite normalized probabilities, class sets,
fold coverage, label/index alignment, fresh estimators, and duplicate leakage.
It scatters results by integer input position, including duplicate pandas indices.
Each training fold must contain every class; unsupported folds fail explicitly.

Preprocessing must be fitted inside each estimator's fold, never on all labels.
The factory owns model preparation and execution. The starting shared Predictor
returns labels only; this tool introduces no breaking Predictor or adapter change.
The optional [pinned probability estimators](BACKENDS.md) provide Causilo, Kumo
Tabular and TabPFN factories without changing the shared Predictor. They have
mocked contracts; actual pinned backend execution remains unverified until
measured. Causilo local classification has a queued GPU smoke recipe.
Probability compatibility alone is not evidence of model integration.

## TFM mechanism

A fresh TFM conditions on every fold's training context and scores only its
held-out rows. The detector never sees original labels, planted indices, test
labels or features. For class k it estimates mean OOF probability on rows
observed as k. It divides each class probability by that threshold and ranks
maximum alternative evidence minus observed-label evidence. Stable input order
breaks ties. This independently implemented candidate is frozen before quality
measurements; it may fail the target.

`OOFProbabilities` caches source IDs, class order, probabilities and held-out
fold IDs. Preserve observed labels, model version, options, exact data and split
hashes and timing alongside it. Cached data from external callers are a trust
boundary: shape validation cannot establish that an alleged OOF cache was
actually produced without leakage. Prefer `collect_oof` and retain provenance.

## Evaluation

Source of truth: [Notion #6](https://app.notion.com/p/42f90e8b99738143ba4fde59070dd10a).
The [manifest](protocol.json) records the frozen scope. A single cache or
passing contract smoke cannot satisfy adoption.

- All six AQuA tables, four pinned mechanisms (uniform, class-dependent,
  asymmetric, instance-dependent), nominal rates 5% and 15%, shared seeds.
  Keep original tests untouched and source IDs stable. Record realized rates;
  fail if corruption changes any row outside train. Ground truth belongs only
  to the evaluator. Average repetitions within datasets before aggregation.
- Review ceil(1%) with minimum 20, maximum 200, capped by available rows.
  Report errors per 100 reviews, AP, coverage, full pipeline time and resource
  use per backend and dataset/mechanism/rate. Also report downstream held-out
  log loss after correcting verified planted labels at equal budget; include
  noisy and original-label reference predictors.
- Cleanlab 2.9.0 receives the exact same OOF probability array and observed
  labels as the candidate. Report self-confidence and normalized-margin
  sensitivity. Independent comparators are CatBoost + Cleanlab with identical
  folds and pinned AQuA SimiFeat. Select one fixed strongest comparator by pooled
  precision, retaining results for every arm. Report dataset-paired uncertainty.
- Adoption requires at least 5 additional planted errors per 100 reviews over
  that fixed comparator across all six tables, positive paired gain, improvement
  on at least 4/6 datasets, and no greater than 1% relative downstream loss
  degradation at equal review budget. Evaluate Causilo, Kumo Tabular and TabPFN
  separately in pinned applicable modes; report exclusions rather than silently
  reducing coverage.
- Real-error claims additionally require at least 5 additional confirmed errors
  per 100 reviews in a separately adjudicated audit. Source and permissions are
  not selected in Notion. Start from the [audit manifest](audit_manifest.template.json). Two blinded reviewers adjudicate the union of queues
  and random control rows; a third resolves disagreement. Ambiguous rows count
  conservatively as unconfirmed. Synthetic recovery cannot establish this claim.

### Reproduce a cache evaluation

Install `python -m pip install -e '.[label-error-benchmark]'`, then:

```sh
python -m tfm_toolkit.tools.evaluation.label_error_detection.benchmark cache.json --output result.json
```

The JSON input contains `row_ids`, `classes`, `fold_ids`, `probabilities`,
`observed_labels`, `original_labels`, and `metadata`. All arrays share row order.
The evaluator reports all-row Cleanlab quality rankings and a confident-learning
queue: flagged rows first, then unflagged rows, each by self-confidence with
stable input-order ties. This fills the identical review budget even when the
filter flags fewer rows. AP uses the corresponding two-tier score. Full baseline arbitration and downstream evaluation remain pending.
The output explicitly lists missing adoption evidence and cannot pass the gate.

### Dataset preparation, correction, and aggregate acceptance

[Dataset preparation](DATASETS.md) reconstructs all six outer splits from
original prepared files, records hashes and stable source IDs, and builds
observed-label grouped OOF folds. It preserves raw features for fold-local
estimator preprocessing. It does not certify arbitrary supplied files as the
published full datasets; approved source hashes/row counts are still required.

The evaluator-only `downstream.evaluate_corrections` accepts original training
labels separately from observed labels, a full positional ranking for every
arm, untouched held-out features/labels, a fresh estimator factory, and explicit
class order. It restores original labels only inside each arm's equal budget;
unreviewed planted errors stay noisy. It returns held-out log loss and timing,
plus noisy and original-label reference fits. Detector suggestions are not used
as ground truth.

The strict aggregate checker consumes completed result records:

```sh
python -m tfm_toolkit.tools.evaluation.label_error_detection.aggregate results/*.json --output aggregate.json
```

Each record needs metadata `backend`, `dataset`, `mechanism`, `nominal_rate`,
`seed`, data/split/OOF SHA256 identities, model version, execution mode and Git
commit; outer-partition integrity evidence; every comparator; full pipeline time;
and downstream log loss. The frozen protocol requires 144 cells per backend
(6 datasets × 4 mechanisms × 2 rates × 3 seeds). Missing/duplicate cells fail.
It chooses one fixed comparator per backend by pooled precision, computes
paired dataset gains, and reports a seeded 95% bootstrap interval over datasets.
The positive paired-gain check requires its lower bound above zero. The loss
guard is conservative: no individual cell may degrade by more than 1% relative
to the chosen comparator. These interpretations are fixed before quality runs.
The checker never certifies a real-error claim: the separate audit requires
human evidence review. Numeric records alone do not prove provenance.

### GPU Studio smoke

[smoke.py](smoke.py) makes a generated 120-row planted fixture and collects
three-fold GPU Causilo probabilities with one estimator, seed 42, version 1.5.
This checks a concrete probability execution mode, not AQuA performance.
Generate a self-contained managed request from the committed checkout:

```sh
python -m tfm_toolkit.tools.evaluation.label_error_detection.build_studio_smoke --output smoke.sbatch
```

On node-05 read `/home/dooho/AGENTS.md`, activate `/opt/gpu-studio/use.sh`, run
`studio submit --dry-run smoke.sbatch`, check `squeue --me`, then use
`studio submit smoke.sbatch`. Direct `sbatch` is disabled. The generated script
embeds the collector and smoke source, bootstraps checksum-pinned pip 26.3 in
job-local temporary storage, and installs Causilo 1.5.1 there. It uses no
node-local checkout/interpreter paths: managed jobs can execute on other nodes.
It requests one GPU, 24 GB and 15 minutes; Studio chooses its CPU profile
(currently 6 or 10). Keep at most one outstanding job from this chat.

Retain the returned Slurm ID and asset lease. Monitor `sacct -j JOB_ID` and
`/data/research/studio/runs/1003/LEASE/results/output/studio.log`. Results go
through `NUMS_RESULT_DIR`, temporary files through `TMPDIR`. The older
[studio.sbatch](studio.sbatch) recipe is only usable with paths demonstrated
accessible from every eligible worker. Neither `/studio/dooho` nor submission
host `/home/dooho` paths can be assumed shared. Reuse saved probabilities for
CPU evaluation and preserve the dependency freeze. Runtime installation is
inside the bounded GPU allocation; it does not change system packages.

## Sources & license

- Candidate, collector, fixture and evaluator are independently implemented.
  Cleanlab confident learning and class-normalized probability evidence inform
  the design. Cleanlab 2.9.0 is an external AGPL-3.0 benchmark dependency;
  no Cleanlab code is copied into the toolkit. The candidate has no Cleanlab
  runtime dependency. Toolkit source licensing remains the shared project decision.
- [AQuA pinned revision](https://github.com/autonlab/aqua/tree/84d3abd1c6e64b09057de854c4f908e733598457)
  is an external MIT benchmark dependency, not vendored. Preserve its notices
  if later incorporating code. Its exact noise implementations and SimiFeat
  must be run rather than silently replaced with proxies.
- Runtime model terms use shared registry `causilo-code`, `causilo-1.5-weights`,
  `kumo-code`, `kumo-weights`, `tabpfn-code`, and `tabpfn-3.5-weights`.
  Causilo weights permit noncommercial benchmarking and scholarly results;
  commercial/product use needs separate permission. No weights are distributed.
- Official UCI Adult, Mushroom, Dry Bean and Car sources state CC BY 4.0.
  Credit Fraud's original Kaggle source is database ODbL/contents DbCL, version 3.
  COMPAS uses fairml's processed table: its software MIT license does not settle
  third-party data rights. Dataset hashes/split reconstruction and approved
  publication scope must be pinned before full evaluation. Tool maintainer owns
  the remaining data-permission and audit-source decisions. Planned outputs are
  source/config hashes and aggregate research scores; no public data or model
  redistribution is implied.

### Protocol issues discovered before full runs

AQuA loaders use 85/15 stratified random_state=1 except Adult, which uses
provided files and a header behavior that drops its first actual test row.
COMPAS requires the processed fairml table; Credit Fraud drops Time. Keep these
choices explicit. Class-dependent noise accepts a transition matrix rather
than a nominal rate. The frozen Toolkit extension uses class-varying cyclic
flip rates proportional to encoded class index plus one, normalized by original
training class frequencies so the expected rate is the nominal rate. No clipping
is allowed; the exact matrix is recorded. Upstream sampling adds its original
small epsilon and normalizes probabilities; realized rates remain measured. Instance noise
uses model features and upstream truncated-normal parameters yielding [p,p+.1]
flip probabilities; record realized rates. SimiFeat returns a Boolean mask,
requiring an explicit stable tie policy for all-row ranking/AP. Its full pairwise
half-dataset matrix is about 58 GB float32 on Credit Fraud, requiring suitable
bounded remote CPU memory. AQuA's pinned environment uses Cleanlab 2.3.1 and
must be isolated from the required 2.9.0 comparison environment.

## Current evidence and continuation

Draft implementation: [PR #8](https://github.com/nums-ai/tfm-toolkit/pull/8),
branch `codex/label-error-detection-tool`, starting at backbone commit
`7298e17a1b3a0b32458431c3c008e7572b51177f`. The code through `747036c` passes
27 small contract/evaluator tests, the example, wheel imports/assets and
generated request shell syntax. These establish software contracts only.
There is no measured model-backed adoption delta yet.

Studio smoke jobs 4530 and 4542 failed during setup, before model inference:
respectively unavailable node-local paths and missing ensurepip. Job 4547
(lease `989181945b7a4141836614bc7c3ec987`) is the single outstanding retry.
It embeds source from `75025f3` and uses the checksum-pinned pip bootstrap.
At this checkpoint it is PENDING with reason JobHeldUser in the managed queue.
Check that exact job and retained lease before submitting anything else.
A committed-project NUMS preview was rejected with “The hub rejected the
request. Check its state before retrying.” No project job was submitted by
those read-only previews. The working route is managed `studio submit`.

Continue by monitoring 4547 through terminal state, evaluating its saved OOF
cache on CPU, then running actual approved AQuA tables. Freeze source hashes,
the recorded class-dependent rate matrix, instance-noise feature model, SimiFeat tie
policy, and each backend execution mode before comparing quality. Implement
and measure the remaining exact noise/comparator paths; do not substitute a
proxy or treat the aggregate checker as evidence that runs occurred. Complete
all 144 cells per applicable backend, downstream corrections and paired
uncertainty. The human audit source and reviewers remain a required external
labeling dependency; a clarification is pending. Preserve the full Notion
Success Criterion. A smoke or pilot cannot complete the Goal.


### Exact upstream noise preparation

`noise.make_aqua_noise` verifies the exact AQuA checkout and byte-identical
required source files before importing its unchanged noise modules. The separate
noise runtime pins Python 3.11, numpy 1.26.4, scipy 1.11.4, pandas 2.2.3, and
scikit-learn 1.3.2; upstream's two sparse keywords are incompatible with the newer
evaluation runtime. Class-dependent and instance-dependent modules additionally
import PyTorch. Do not silently patch upstream or replace a mechanism.

```sh
python -m tfm_toolkit.tools.evaluation.label_error_detection.noise_smoke --aqua-checkout /path/to/pinned/aqua --output upstream-noise-contracts.json
python -m tfm_toolkit.tools.evaluation.label_error_detection.prepare_noise --dataset car_evaluation --data-directory /prepared/car --aqua-checkout /path/to/pinned/aqua --mechanism uniform --nominal-rate 0.05 --seed 42 --output car-uniform-05-seed42.json
```

The first command passed replay and protected-partition checks for 12 actual
upstream uniform/asymmetric configurations on 120 generated rows. This is
correctness evidence only. Class-dependent source execution and instance noise
remain unverified; the instance mechanism still requires a pinned trained AQuA
feature model and training-only data through the Python API. The preparation CLI
does not substitute a proxy for that missing recipe. Original test labels and
features never enter the injector. Preserve source files, hashes, realized flip
rates, matrices, seeds, and the preparation commit with every noise artifact.


### Backend and independent-baseline integration checkpoint

Optional probability estimators now live in `tfm_toolkit.backends.probabilities`;
see [BACKENDS.md](BACKENDS.md) for exact package/model revisions, mode and access
requirements. Their six mocked contracts exercise class-column reordering,
duplicate query indices, explicit devices, cache/checkpoint mismatches, and
propagation of provider auth errors. No provider package or weights were
installed by these tests, and they do not prove GPU execution or data coverage.
Kumo config and small-classifier bytes both require their pinned SHA256 values.

`baselines.CatBoostProbabilityEstimator(seed=..., cpus=...)` fixes the independent
CPU baseline at CatBoost 1.2.8, 300 iterations, depth 6 and learning rate .05.
Categorical schema comes from training features only; unseen query categories
remain native categories, numeric missing values remain missing, and file writes
are disabled. The same fresh estimator configuration is intended for every
review arm's downstream correction fit. This call contract is mocked; measured
CatBoost OOF/downstream results are still pending. CatBoost is an external
[Apache-2.0 benchmark dependency](https://pypi.org/project/catboost/1.2.8/),
not copied source; see its [classifier API](https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier).

The saved-cache evaluator can return complete positional permutations through
`evaluate_cache(path, include_full_rankings=True)` for equal-budget downstream
correction. Ranking timings include score ordering; quality/AP calculation is
an evaluator metric, separate from ranking. The complete per-cell execution
runner and exact SimiFeat/instance-feature paths are still required before full
benchmark reporting. Thirty-nine small tests pass at this checkpoint.
