# Label Error Detection

Status: Implemented OOF review workflow with partial model-backed measurements.
Full adoption benchmark and independent real-error audit pending. No improvement claim.
Reviewed aggregate records are in [benchmark_results.json](benchmark_results.json);
private rows, labels, per-row queues and model weights are excluded.

See [POOL_EXECUTION.md](POOL_EXECUTION.md) for the metadata probe status and
requirements for the planned Pool matrix runner.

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
mocked contracts and bounded GPU measurements. Causilo has measurements on Car,
Mushrooms, Adult and Dry Bean; Kumo has Car and Dry Bean measurements. TabPFN
remains unmeasured.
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
`7298e17a1b3a0b32458431c3c008e7572b51177f`. The suite contains 118 small tests: 107 pass locally and 11 Linux lifecycle
cases run in the allocated 17-case CPU supervisor suite (job4639),
covering row/class alignment, corruption recipes, cache identity, comparator
contracts, correction budgets and aggregate rejection. They do not establish
model quality.

Studio job 4547 completed the generated Causilo fixture on an H100: candidate
and Cleanlab each found 14/20 planted errors. This is contract evidence only.
Studio job 4573 completed a real original-source Car Evaluation pilot at commit
`963063f180e41de37f3d7d7383caf564f9880734`: 1,468 training rows, 260 untouched
test rows, exact AQuA uniform 15% seed 42 (224 realized flips), five grouped
folds and Causilo 1.5.1 with eight estimators. The candidate found 17/20 errors
versus 20/20 for matched Cleanlab and independent CatBoost + Cleanlab:
**−15 errors per 100 reviews**. Its held-out correction loss was .2893315
versus .2858640 for matched Cleanlab self-confidence, **1.21% worse**.
The pilot therefore fails the quality target and downstream guard. Its SimiFeat
comparator was missing; the cell remains partial. Preserve this negative result.

The managed common-batch route is working; direct sbatch is disabled. Earlier
setup failures and NUMS project-worker environment rejection are retained in
job logs. All submitted jobs through 4573 are terminal; inspect the current
queue before each new submission. Source/recipe/replay seals and trained
reference checkpoints are now required for newly produced noise and SimiFeat
artifacts. These receipts support review; JSON checks alone do not prove a job
ran. Original inference hardware/job provenance is retained when replaying OOF
caches; evaluation provenance is recorded separately.

Studio job 4578 completed exact Car SimiFeat at `b374522` in 2m25s.
The unchanged upstream recipe, observed-label identity and retained trained
checkpoint pass validation: 13/20 errors (65 per100), AP .3604443,
137 flagged rows, full ranking pipeline 56.5736s. Its downstream correction
loss was initially unmeasured; CPU job 4599 later measured .2851760 (below).
This does not turn the earlier Causilo partial cell complete.

Continue with the remaining instance-dependent and class-dependent cells,
remaining Kumo and authorized TabPFN execution, then all 144 cells per backend
and paired uncertainty. The frozen v0 method has no demonstrated improvement. Any new
method needs separately frozen development/confirmation evidence rather than
selective reruns of failed cells. Human audit source, reviewers and TabPFN access
remain external dependencies. Preserve the full Notion Success Criterion.
A smoke or pilot cannot complete the Goal.


### Exact upstream noise preparation

`noise.make_aqua_noise` verifies the exact AQuA checkout and byte-identical
required source files before importing its unchanged noise modules. The separate
noise runtime pins Python 3.11, numpy 1.26.4, scipy 1.11.4, pandas 2.2.3, and
scikit-learn 1.3.2; upstream's two sparse keywords are incompatible with the newer
evaluation runtime. Class-dependent and instance-dependent modules additionally
import PyTorch. Do not silently patch upstream or replace a mechanism.

```sh
python -m tfm_toolkit.tools.evaluation.label_error_detection.noise_smoke --aqua-checkout /path/to/pinned/aqua --output upstream-noise-contracts.json
python -m tfm_toolkit.tools.evaluation.label_error_detection.prepare_noise --dataset car_evaluation --data-directory /prepared/car --aqua-checkout /path/to/pinned/aqua --mechanism uniform --nominal-rate 0.05 --seed 42 --cpus 6 --output car-uniform-05-seed42.json
```

The first command passed replay and protected-partition checks for 12 actual
upstream uniform/asymmetric configurations on 120 generated rows. This is
correctness evidence only. Original-source class-dependent execution is now
measured on Adult (job 4621, below); this does not verify complete mechanism
coverage. Instance-dependent results remain unmeasured and require the pinned
trained AQuA feature model and training-only data. The preparation CLI does not
substitute a proxy for that recipe. Original test labels and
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
review arm's downstream correction fit. Its contract is mocked and the real Car pilot above also measured
CatBoost OOF and downstream correction. CatBoost is an external
[Apache-2.0 benchmark dependency](https://pypi.org/project/catboost/1.2.8/),
not copied source; see its [classifier API](https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier).

The saved-cache evaluator can return complete positional permutations through
`evaluate_cache(path, include_full_rankings=True)` for equal-budget downstream
correction. Ranking timings include score ordering; quality/AP calculation is
an evaluator metric, separate from ranking. The per-cell runner is implemented. Exact SimiFeat/instance-feature execution
paths require successful model-backed verification before full reporting.


### Exact reference execution

The bounded `studio_pilot --operation car-reference` entry bootstraps an isolated
NumPy 1.26.4 / sklearn 1.3.2 / Torch 2.14.1 / torchvision 0.29.2 runtime,
retrieves official Car sources and the pinned AQuA checkout, prepares replayed
uniform corruption, and calls `aqua_reference --operation simifeat`. It preserves
the original model and Adam state between halves, exact preprocessing, full
pairwise computation, Boolean-score AP and stable source-order ties. It saves
the actual model/optimizer bytes next to the JSON receipt. It does not claim
strict OOF behavior for upstream SimiFeat.

Reference receipt validation now recomputes exact transformed features, category
vocabularies and scaler statistics from source features. Remote execution also
inspects checkpoint contents using Torch weights-only loading on CPU, checking
source/configuration, expected finite MLP tensor shapes and nonempty Adam state.
Byte hashes or tensor structure alone cannot prove training execution. The
retained SimiFeat checkpoint contains the final continued-training state;
regenerating its first-pass features and complete mask requires replaying the
training recipe. Job 4578's 56.5736s boundary includes artifact validation; newer
reference runs record that validation time separately for matched timing.

`studio_pilot --operation car-noise-contracts` is a 15-minute one-GPU recipe
for actual Car class-dependent and trained instance-dependent source execution
at both rates and all three seeds, retaining replay seals and trained checkpoints.
This is single-table corruption correctness evidence, not detection performance.

Kumo job 4586 completed on H100 in 1m59s at `4be027a`, with ten CPUs and
24 GB. SDM 0.3.0 small classifier used eight estimators, verified pinned config
and weight bytes and offline inference. On the same Car/uniform15/seed42 cell,
candidate yield was 17/20 versus 20/20 for matched Cleanlab and CatBoost +
Cleanlab (−15 per100). Candidate AP .9174985; matched self-confidence AP .9989539.
Candidate pipeline 5.0144s; matched SC 5.0121s. Downstream loss was .2936758
versus .2944991 for matched SC (0.28% lower), but .2769845 for CatBoost +
Cleanlab (candidate 6.03% worse). No pooled comparator is selected from this
single cell. SimiFeat downstream is missing and full coverage remains pending.
Job 4583 was cancelled during setup after catching a launcher backend-name typo;
4586 is the corrected successful execution.

### Separate experimental channel method

`experimental_channel.rank_experimental_channel` is an optional, separately
versioned experiment; the default detector and v0 pilot results are unchanged.
It estimates an identity-shrunk directional noise channel from high-margin
anchors in a different calibration fold, solves for a latent posterior on the
simplex, and multiplies posterior error by bounded raw disagreement. Numerical
or channel-support failures explicitly use raw disagreement and record why.
Settings were frozen before generated development fixtures.

Generated directional fixtures show possible headroom; separated cases saturate
all methods. Systematic rare-class suppression and model-supported planted
errors remain explicit failures. These fixtures cannot establish identifiability,
benchmark gain or real-error precision. Previously inspected Car pilots are
development evidence for any later v1 evaluation. Keep independent complete
confirmation separate, and report raw disagreement as a mechanism control.

The bounded pilot accepts `--dataset mushrooms|adult|dry_bean|car_evaluation`,
`--nominal-rate .05|.15` and the three frozen seeds. The existing operation
names beginning with `car-` remain for compatibility; dataset identity is
always recorded in the artifact. `--with-reference` runs exact SimiFeat in the
isolated reference runtime before a Causilo/Kumo cell, including its correction
arm. Official Credit Fraud source acquisition is verified for the research and
aggregate-publication scope below; no Credit Fraud model benchmark has run.
COMPAS source permission remains unresolved.

Kumo's Car cell was completed using retained predictions in CPU job 4599
(two CPUs, 8 GB, 2m15s), with original inference job 4586 preserved. All
comparator queues now have equal-budget downstream measurements. SimiFeat
loss was .2851760. Safe CPU weights-only inspection of its original trained
checkpoint also passed. This is one measured cell, with negative candidate
yield, not full-backend adoption evidence. Cold ranking times remain those
measured in the original GPU/reference jobs; replay timing is recorded
separately. Small private own-job artifacts were hash-checked before replay.

Studio job 4602 completed the original Mushrooms/uniform15/seed42 cell in
3m41s at `b1fac1b`: 6,905 training rows and budget70. Causilo v0 and all
matched Cleanlab arms each found70/70 errors with AP1.0 and identical
correction loss .1521415. CatBoost+Cleanlab also found70/70 (AP .9999644,
loss .1522724). SimiFeat found11/70 (15.7143 per100), AP .1482983 and
loss .1626807. Causilo v0 pipeline14.8532s; SimiFeat12.3702s.
The frozen experimental channel and raw-disagreement control each found70/70
with AP1.0. Experimental loss .1533360 (0.785% above matched SC), control
loss .1521415. There is no review-yield gain at this cell's ceiling.
The remote wheel build and public imports/protocol assets passed in this job.
Full six-table/mechanism/rate/seed coverage remains unmeasured.

Dry Bean job 4605 retained complete Causilo/CatBoost OOF caches but stopped
at reference preprocessing verification before downstream results. CPU diagnostic
4610 (two CPUs, 4 GB, 33s) established that transformed float32 feature bytes
are identical across the source/evaluation environments; one scaler-fit statistic
differs by at most 2.8422e-14. Validation now permits only 64 float64 eps of
fit-statistic roundoff while keeping feature hashes and all other preparation
fields exact. SimiFeat validation runs before any model fitting.

`replay_cell --allow-incomplete-cold-timing` can recover quality and correction
results from failed-run OOF caches without regenerating predictions. When an
original cold-run result is absent, the output is explicitly partial and the
aggregate gate rejects its incomplete cold timing. New OOF caches retain common
preparation timing early, before later stages can fail. `studio_pilot` supports
the same recovery flag and all four exact noise mechanisms.

Cached execution now requires recorded original preparation components for a
verified pipeline time. A missing flag also fails aggregation. Repeated replay
cannot promote partial timing; only an explicitly verified retained result can
restore original preparation/OOF components, while ranking is measured anew.
SimiFeat keeps its own validated artifact time and source job. Historical pilot
records require declared review annotations backed by their original cold-run
outputs; their raw retained producer records stay unchanged. Cache-only replay
raises if a cache disappears and cannot fall back to inference.

CPU replay4617 (two CPUs/8 GB/2m43s) recovered the Dry Bean/uniform15/seed42
quality and correction results from original job4605 caches. V0 and matched SC
each found116/116 errors; AP .9584338 versus .9829052. V0 loss .3273066
versus SC .3265957 (+0.218%). CatBoost+Cleanlab116/116, AP .9730548,
loss .3251807. SimiFeat100/116 (86.2069 per100), AP .4324324, loss .3278299.
The channel experiment found115/116 (99.1379 per100), AP .9561776,
loss .3254604; raw disagreement116/116, AP .9619078, loss .3250085.
There is no yield gain. The recovered record remains partial because original
cold preparation timing was not retained. Retry4615 failed before evaluation
when its private input relay expired;4617 verified the same retained inputs and
ran without model inference.

Studio job 4621 completed Adult/class-dependent15/seed42 at `b573e92`:
32,561 training rows and budget 200. Causilo v0 found 198/200 errors (99 per100),
versus 199/200 for matched Cleanlab self-confidence (99.5 per100), a gain of
**−0.5 errors per100 reviews**. AP was .7347187 versus .7747309; correction
loss .3540880 versus .3565659. V0 pipeline 35.0292s and matched SC 35.0184s
include verified original cold preparation and OOF time. The record is measured,
with no missing comparator arms, but does not meet the additional-error target.

Allocated CPU source-acquisition job 4627 verified the official Kaggle Credit
Fraud version-3 archive and all 284,807 CSV rows. The canonical original CSV SHA256
is `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`;
see [SOURCE_ACQUISITION.md](SOURCE_ACQUISITION.md) for license evidence and
aggregate-results-only publication scope. This is source evidence, not a Credit
Fraud model result. COMPAS permission, TabPFN access and the independent human
audit remain pending. NUMS Pool metadata-only probe job 3324 was submitted from
`d244541` and was last observed pending; no Pool execution or model/data result
is established. Full coverage and the Success Criterion remain unmet.


Kumo's seven-class Dry Bean cell completed in Studio job4632 at `3a24b2e`
(one H100, six CPUs, 24 GiB, 3m55s): original uniform15/seed42,
11,569 training rows, budget116, all comparator corrections and native verified
cold timing. V0 and matched Cleanlab each found116/116, giving zero yield gain.
AP .9515850 versus .9812965; correction loss .3263314 versus .3258922
(0.135% higher); pipeline12.9132s versus12.9054s. CatBoost+Cleanlab116/116,
loss.3251807; exact SimiFeat100/116, loss.3278299, pipeline28.8918s.
The frozen channel experiment/control also tied116/116. Strict accepted coverage
is Causilo2/144, Kumo2/144 and TabPFN0/144;428 cells remain missing.


### Private human-audit records

`audit.evaluate_audit` and the CLI validate supplied records against frozen
source bytes, the full row inventory, rankings, equal-budget queues and their
union. Start with [audit_manifest.template.json](audit_manifest.template.json).
Freeze the source permission evidence, ranking/configuration identities,
backend/model/checkpoint/mode, producer commit, OOF/split hashes, review budget,
random control and reviewers before review. Keep these files and evidence private.
Do not expose ranking arm, rank, model suggestions or other decisions to reviewers.
Use non-sensitive queue and provenance identity strings, without local paths or
credentials. Large source-file validation belongs in bounded remote CPU execution.

```bash
python -m tfm_toolkit.tools.evaluation.label_error_detection.audit \
  --manifest /private/audit-manifest.json \
  --source-file original.csv=/private/original.csv \
  --source-file rows.json=/private/rows.json \
  --rankings /private/rankings.json --decisions /private/decisions.json \
  --output /private/audit-aggregate.json
```

The versioned `two_definitive_agree_v2` policy requires two matching definitive
votes: primary agreement, or a third reviewer agreeing with a definitive primary.
A third-only error after two ambiguous votes remains unconfirmed. Two definitive
primary votes cannot be silently overridden. Confirmed errors need recorded
evidence and a verified corrected label different from the source label. Ambiguous
and unresolved rows remain in each review-budget denominator, with separate counts.

Output includes aggregate yields, random-control yield, gain against the strongest
supplied frozen comparator and declared execution identities. Optional
`--provenance-file SHA256=/private/artifact` checks the bytes of a declared config,
OOF or split file; this establishes file identity only. Supplied records cannot
establish genuine independence/blinding, source permission, source-inventory
extraction, correction truth or freeze chronology. Those need external review.
A numeric audit gain does not establish that the required fixed synthetic
comparator was included. `claim_allowed` remains false, and the synthetic/full-goal
gate is unchanged. Generated contract fixtures are not human audit evidence.

Causilo Dry Bean now has a separate native-cold measurement, job4634 at
`26c736d` (one H100, six CPUs, 24 GiB, 4m05s). The frozen uniform15/seed42 cell
has every comparator and verified original timing. V0 and SC each116/116;
AP .9584338 versus .9829052; loss .3273066 versus .3265957; full pipeline22.0318s
versus22.0267s. This fresh run closes coverage for that cell; original4605/4617
partial artifacts remain partial. Strict accepted coverage is Causilo3/144,
Kumo2/144 and TabPFN0/144:427 cells are missing, with no adoption gain established.


Adult instance-dependent15/seed42 completed in job4641 at `b41ce05`
(one H100, ten CPUs,24 GiB,4m57s):32,561 training rows, budget200, realized flips
19.3606% under the unchanged published nominal-rate recipe. All comparator
corrections and native cold timing passed. V0 found197/200 versus matched
Cleanlab200/200 (−1.5 errors per100); AP .7172569 versus .8686196;
loss .3960599 versus .3955006 (+0.141%); pipeline30.3488s versus30.3383s.
CatBoost+Cleanlab196/200, loss.3952340; exact SimiFeat40/200, loss.4019210.
Experimental channel/control each200/200; experimental AP.8283455 remains below
SC.8686196, and there is no review-yield gain against SC. Accepted strict coverage
is now Causilo4/144, Kumo2/144 and TabPFN0/144:426 cells remain missing. This adds
actual instance-dependent source/model execution, not an adoption or real-error claim.
