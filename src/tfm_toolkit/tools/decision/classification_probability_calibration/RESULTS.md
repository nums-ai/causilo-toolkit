# Calibration validation record

Status: **Full Success Criterion unverified.** One official Kumo IID split is
measured below: blend128 reduces log loss by 0.160986% against the strongest
fixed policy, short of the 2% target. Full-inventory and other-backend evidence
remain outstanding. Contract tests and pilots are intermediate milestones.

## Implementation

- Draft: https://github.com/nums-ai/tfm-toolkit/pull/7
- Branch: `codex/classification-probability-calibration-tool`
- Backbone: `7298e17a1b3a0b32458431c3c008e7572b51177f`
- Source-verification implementation: `8ddf8fd`; prepared callbacks, streamed record replay and FP32 canonicalization are included in the current PR head.
- Shared Predictor and backend adapters were not changed. No merge performed.
- Source specification: https://app.notion.com/p/42f90e8b99738147872ac66a19c1ab05

## Checked evidence

`python -m unittest discover -s tests`: **84 passed**.
These are small offline correctness fixtures, not model benchmarks. Coverage
includes class ordering, leakage rejection, absent-class fallback, group/time
folds and budgets, numeric time preservation, official row hash drift, source
regime verification, and source-hashed atomic resume.

The pinned split CSV SHA256 is
`9d384edf87b010b02bd1317e30c2b88db378b9d8d73558256f5c651c5b855d84`.
Classification deduplication confirms **98 datasets / 1,446 splits**.
The original ordered `churn/r0f0` train/test hashes match the pinned export
using little-endian int64 row positions. This verifies the hash convention,
not a completed inference comparison.

The installed-wheel import, example and full-capture CLI were checked outside
the checkout. The example uses synthetic saved scores and supports no quality
claim.

## Studio jobs

| Job | Request / lease | Observed result |
| --- | --- | --- |
| 4535 | `9b76a84d7a2045ad8dace4bc817e87df` | Failed `1:0` after 16 seconds, before model evidence; host-local checkout assumption. |
| 4541 | `72f4e3d5b71345f1957ee0308d206d78` | Failed `1:0` after 16 seconds; retained log proves shared UID path is inaccessible in managed common-batch VM. |
| 4551 | `47e3453879584667b78f97566fc45464` | Failed after 49 seconds: bare worker Python has no pip; H100 detected but no model inference. |
| 4558 | `9e2062a4125146b4950e53dba8571abc` | Failed after 82 seconds: registered runtime has no installed Causilo distribution metadata. |
| 4564 | `745768a12d4248699ee4567fc9688cb5` | Failed during SDK setup: registered inference Python also has no pip. |
| stalled before native submission | `b873bb196e43459e942580a324f082b4` | Operations verified no native job, asset lease or staged source archive. The same-ID call cannot resume this general Studio intake. Preserve its record and use supported replacement recovery. |
| 4587 | `2fe010dd114c497ea4448498a4544be4` | Failed `1:0` after 84 seconds. Hash-pinned SDK extraction and registered imports succeeded; managed container omitted both checked job identity variables. No model inference occurred. |
| stalled before native submission | `1f88fab5d0164bffb8caba81d6bbc87c` | Source `4e89de1` includes the identity fix. Initial preview drift was rejected before admission; reviewed same-ID retry created a durable Hub STAGING route but no native intake, lease or job. Operations confirmed no supported self-service recovery. |

Direct `sbatch` is rejected by current Studio policy. Supported entry points are
`studio submit` for batch scripts and `nums submit --target studio` for committed
registered-runtime projects, after sourcing `/opt/gpu-studio/use.sh`. The current
request uses the registered project path. Before each
submission, `squeue --me` was checked. No unrelated job was changed or released.

Job 4541 retained output:

```text
host=vmnode-0fll2kiu4ipv job=4541 result=/results/output
/proc/self/fd/3: line 10: cd: /data/research/studio/runs/1003/tfm-calibration: Permission denied
```

Retained results on node-05 are under
`/data/research/studio/runs/1003/<lease>/results/output/`.
These are private runtime artifacts, not distributed benchmark data.

Job 4551 was self-contained and used the approved read-only
`beyondarena-inputs:v1` input at `/inputs/beyondarena`. Dry-run verified asset
manifest SHA256
`0567d163fdc27061924126ab94e3ca2ae6c90abe2cca78bdf01ae1278db47a91`.
It requested one GPU, three CPU threads and a 15-minute runtime limit; managed
placement can allocate more CPUs under the account policy. Its script was configured to fetch toolkit
commit `cff4c5bb289b7575669393ddcf422782e1662b94`, install Causilo 1.5.1 and
the pinned calibration dependencies, verify published source receipts, then
capture the complete official `churn/r0f0` test partition. It stopped before
SDK installation and produced no predictions. The planned model
mode is local `light`, one estimator, seed 19, KV cache disabled; checkpoint
revision is `4ca2275bae85014a19422e8c18fcf8f24c5c14e1`. Fit and calibration
remain disjoint; nested budgets are 128, 512 and the full 25% IID pool. Package
versions, checkpoint hash, device, job ID, arrays, plans and metrics will be
retained if the job executes successfully.

## Remaining evidence and next actions

The context-selection owner supplies additive Causilo.prepare_proba and has accepted ownership of analogous Kumo/TabPFN providers. The calibration wrapper and capture runner accept their class-aligned DataFrame callback contract directly. These CPU contracts are not executed model support.

1. Resume model verification through the approved eight-GPU long-sweep Pool
   route. The Studio identity-fix retry is the second confirmed pre-native orphan;
   no further Studio requests are being submitted to accumulate stalled routes. Both
   original records and peer workloads remain untouched. The application fix
   accepts the exact request ID explicitly; targeted identity/resume fixtures pass.
   Back off at least 60 seconds after rate-limited reads; prefer Slurm reads once
   a job ID exists. Keep at most one outstanding native job from this chat.
   Monitor the replacement through completion and retain its evidence.
2. Replay the saved pilot probabilities with the latest implementation; report
   raw and every baseline, observed deltas and label efficiency. Keep pilot
   status explicit. The current request uses the canonical source-derived
   partition; one completed split would still be a pilot, not full coverage.
3. Exercise full-source capture against actual published assets and pinned
   metadata. Then use the documented NUMS Pool route for long sweeps with
   explicit CPU/memory bounds, preserving all other workloads.
4. Integrate the coordinated probability providers from the context-selection owner;
   execute pinned Kumo Tabular and TabPFN workflows. Source review
   is not executed backend support. Respect actual model/execution/output terms.
5. Attempt all 98 datasets / 1,446 splits for each applicable implementation,
   preserve every exclusion/failure, and evaluate 128/512/full regimes on paired
   cohorts. Verify the exact complete Notion criterion before claiming success.

## Coordinated backend dependency review

The public context-selection branch was fetched read-only at
`f6e2d9671f75ccca50585b53e78d6ab94b6f8882`. Its separate `backends/kumo.py`
and `backends/tabpfn.py` were inspected against capture's prepared-callback
contract. No shared files were merged or copied into this tool branch.

| Provider | Reviewed pins and classification mode | Evidence limit |
| --- | --- | --- |
| Kumo | structured-data-models 0.3.0; small local checkpoint at v1.0.1 / `3c3e10bbdb590ace29e7026847f92db3c603096d`; cached fit, eight estimators, batch one, explicit seed; fit-only schemas and encoded class alignment | Compatible source contract; no calibration model run yet |
| TabPFN | tabpfn 10.3.0; explicit approved original v3.5 safetensors filename and SHA256; fit_with_cache, fixed estimator count, one preprocessing job, pretraining limits enforced | Compatible source contract; no calibration model run yet |

The backend owner reports a completed real Causilo GPU pilot, which is setup
and backend capability evidence only. Its full-official-train predictions are
not eligible for this tool's held-out calibration comparison. Reserve the
calibration pool before base fit and generate fresh predictions for this goal.

## Registered-runtime attempts

The stalled request used source `5febec6de0c25aaa82bc984080cb12ad458e2ff6`;
job 4587 used `fbfca002bcbc796fc2cf5675e1be82ca060e5b75`.
The later stalled request uses `4e89de1e669ea63aac5a9dcc2c29145bf1628838`.
Dry-run pins: `tabular-eval-runtime:v1` SHA256
`e92f10093e8a284b9c86c35479683d7ad2aa9008ab18b5f45bd2b9caa1834841`,
BeyondArena input SHA256
`46b8cf78ba56dfd8adb8eca87a3c947783be4c8216b7a56c625868f029787ecf`,
and checkpoint input SHA256
`c690225b4d5eaedb301c40642cc2968a8fd9186e17d7e54d50218376487197d8`.
The preview bounds the node-05 allocation to one GPU, six CPUs, 128 GiB RAM and
192 GiB scratch. The application command has a 15-minute timeout including
setup; the native scheduler profile reports an unlimited Slurm time limit, so
monitor the allocation as well as the command.

The no-pip bootstrap verifies and extracts the public pure-Python Causilo 1.5.1
wheel in a temporary directory (SHA256
`9d4c82528162404d77612ea5fde71978417ae708e1c278e2723ae499d7f27e77`).
It does not alter the registered inference stack. Source archive execution gets
an explicit matching submitted Git revision. The capture/replay command uses
canonical source partitions and indexed records, and fails explicitly unless
model capture and all calibration methods complete.

The persistent Goal remains active. Neither pending scheduling nor this record
changes the success definition.

Admission checks return `job_id: null`, `phase: STAGING`,
`state: UNKNOWN`. The logs endpoint returns `The hub rejected the request.
Check its state before retrying.` Newer peer jobs have scheduler IDs, so the
operations owner has been asked to distinguish a live staging wait from an
orphaned admission and identify supported recovery. These observations do not
prove that this request is terminal. Operations subsequently confirmed the
intake stalled before native submission: no asset lease, NFS request directory,
committed source, allocation/release receipt, or Slurm/current accounting job
exists for this ID. The Hub created its route at 02:43:49 KST and project index
at 02:43:54 KST. The first exception is unavailable. A same-ID call cannot resume
general Studio intake, and no self-service same-ID recovery exists. Operations
also verified that ordinary `nums cancel` rejects this unbound STAGING route
before changing any request or scheduler state. No cancel was attempted. The
request record is preserved; a fresh dry-run and one replacement are authorized
by the original safe-retry instruction. No model or calibration deltas are available.
`nums doctor --json` passes installation, Python, Git, destination and authenticated
hub checks (client 0.20.12, API 1); this does not validate request materialization.

The shared Kumo owner observed a real CUDA generator mismatch in job 4579 and
corrected it in `c7e13d1a5b49a29f49842e6db61e91891ec7d50d`. The one-line provider
change uses `torch.Generator(device=self.device)`. Its retry is separate backend
validation, not calibration evidence. Use this corrected provider rather than
the earlier reviewed Kumo implementation for future CUDA capture.

A Pool dry-run using the Studio registered manifest was rejected by the hub
(`The hub rejected the request. Check its state before retrying.`). It created
no job. The full-sweep Pool environment/input route still requires verification;
this is not evidence that Pool itself is unavailable.
Operations identified the exact reason: Pool reserves at least eight GPUs per
job. The runtime and both directory cache assets are active and ready on VESSL
and Nebius. A full sweep can use eight disjoint GPU workers; one-GPU smoke work
belongs on Studio. That preview created no Pool job.

Operations recorded both durable orphan reproductions and the distinct
application failure in their [deployment state record](https://github.com/nums-ai/research-cluster-infra/blob/b00c10fea32d438669df44e7c4908124deec9c6d/docs/current-state.md#studio-requests-left-in-staging-before-native-admission--2026-12-08).
The first masked intake exception remains unavailable. No supported general
self-service recovery exists for these two routes.

Capture resume now freezes model/data/runtime settings separately from compute
identity. New records retain the current NUMS/Slurm identity; existing records
and hashes remain immutable. A two-request partial-capture integration fixture
passes, alongside nine identity fixtures and eight source/capture contracts.

The additive Kumo official-split smoke is prepared, not submitted. Five targeted
contracts and shell syntax checks pass. It verifies the standalone provider at
`c7e13d1` (SHA256 `0e0e41c27776f64086590cec2c9579d53b0684ad3b1da23ac388bd12dd070fa0`),
SDM 0.3.0 wheel and small classifier before private runtime use, then captures
the same canonical churn split and replays every feasible budget. It does not
claim a calibration result from the backend owner's generated model smoke.

The full-sweep dispatcher and immutable index merger are integrated. Fourteen
targeted tiny orchestration/transport tests pass. The frozen plan contains 294
backend/dataset tasks and exactly 4,338 official attempted identities across
all three backends. Each GPU worker owns a distinct dataset directory and four
pinned CPUs. The dispatcher checks a measured allocation of at least 32 CPUs /
256 GiB RAM, bounds its command envelope and drain window, writes per-task
receipts and never overwrites alternative attempts based on test scores.
The merger checks original dispatch index hashes, record hashes, identity and
configuration consistency, then produces a streaming-replay-compatible index.
These prepared runners have not yet executed a Pool sweep.

Causilo checkpoint lookup now uses verified content SHA256
`b378d856b0d4cf894426b5d2023db186c44b5e0d1b9261046ccb1f433bc99bf2`
within the approved mounted asset instead of assuming an HF cache layout.
The primary HF tree API confirms that hash at classifier revision
`4ca2275bae85014a19422e8c18fcf8f24c5c14e1` (1,100,272,392 bytes).
Four small checkpoint fixtures pass, including bounded lookup, altered bytes,
escaped symlinks and preserving original filenames through internal cache links.

The three-backend Pool bootstrap is integrated. Thirteen targeted runtime,
continuation, live-output and owned-process termination fixtures pass, along
with shell syntax and diff checks. Its private overlay pins Causilo 1.5.1,
SDM 0.3.0 and TabPFN 10.3.0 with the exact original 3.5 checkpoint; source and
dependency-lock hashes are recorded in the module. A tool-only CPU contract
preflight and fresh official calibration pilots precede full dispatch. Setup,
pilots and capture share one original eight-hour deadline. Actual combined
runtime/model verification remains required; the accepted request is tracked below.

## Initial full-sweep Pool request, withdrawn before allocation

Pool job **3322**, request `6b90eee711874fc09865edc43862518c`, was accepted with
source **`46b2acc0aeac9d99cef3af7c1bb61f05f9b4e112`** on Nebius. It was pending
for the normal round-robin user turn before withdrawal. Authoritative final
status is CANCELLED, no node assigned, zero allocated GPUs and zero GPU hours.
The reviewed whole-node profile is eight GPUs, 124 CPUs and 1,536 GiB RAM;
capture workers pin four CPUs each (32 total). The native profile has no time
limit. The application wrapper bounds setup, pilots and dispatch to eight hours
including forced termination; allocation monitoring remains necessary.

The structured receipt confirms the environment SHA256 `e92f10093e8a284b9c86c35479683d7ad2aa9008ab18b5f45bd2b9caa1834841`,
BeyondArena cache SHA256 `46b8cf78ba56dfd8adb8eca87a3c947783be4c8216b7a56c625868f029787ecf`,
and Causilo checkpoint cache SHA256 `c690225b4d5eaedb301c40642cc2968a8fd9186e17d7e54d50218376487197d8`.
The detached submission checkout preserves the frozen source; the earlier
Studio submission checkout and orphan records remain unchanged.

Use the Pool request ID with `nums status/logs/results/fetch`. Its numeric job ID
belongs to Pool and must not be queried against the unrelated Studio Slurm
controller. No calibration model probability or quality delta is yet available.

Operations confirmed that personal retained directories cannot be mounted
directly into a later Studio CPU project. The supported directory-asset route
shares the data with the team, which has not been separately authorized.
The pending request was therefore withdrawn before any allocation to add private
CPU replay to the same full Pool pipeline. No unrelated request was changed.

The revised runtime reserves two hours of the original eight-hour budget for
three parallel CPU-only replays, each pinned to four distinct CPUs. GPU setup,
pilots and capture share the preceding six-hour ceiling and drain window.
Original index hashes are bound to terminal dispatch receipts; each CPU worker
keeps a request-local index snapshot, invokes the unchanged source-verifying
benchmark and retains its actual backend report. Combined certification requires
all three full coverage/method/source/partition gates and original criterion
statuses. Incomplete evidence remains unverified. Forty targeted Pool tests pass;
the accepted replacement is recorded below.

The actual 40-row capture → source verification → benchmark → CPU collector
fixture exposed sklearn 1.9.1's implicit five-fold validation of frozen
estimators. This rejected the declared three/four-label class support and
caused five applicable methods to fail. An explicit prefit partition (empty
base-fit side, all calibration rows on the validation side) preserves the
no-base-refit guard and the original minimum support policy. The fixture now
scores all seven applicable methods with zero failures and remains correctly
unverified for the full criterion. Seventeen calibrator contracts and eleven
CPU replay contracts pass. Six larger-pool method/class cases match the earlier
adapter within `1e-12`. These are synthetic correctness deltas, not model quality
evidence. Metadata CSV handles are also closed explicitly; the integration
fixture passes with ResourceWarning treated as an error.

## Current private GPU-and-CPU Pool request

Pool job **3323**, request **`97deff93ea53414ea702dc1e4bcd9e12`**, is accepted on
Nebius with frozen source **`ad1db83b778e7bfdcf8c2af4163c4f95ab196149`**.
The reviewed profile and immutable runtime/input hashes match job 3322 above.
Latest structured status is PENDING for the normal round-robin user turn;
no GPU has yet been allocated. No other native job from this chat is outstanding.

The command includes private GPU capture and CPU replay in one eight-hour hard
bound, with two hours reserved for CPU work. Monitor this exact Pool request to
completion. Unit preflight logs contain synthetic fixtures and must not be
interpreted as real dataset progress or quality results. A criterion claim
requires the request/source-bound actual combined CPU summary, its original
backend reports, complete coverage gates and measured target comparisons.
No calibration model-quality delta is currently available; the Goal is active.

Operations verified Pool 3323 is a real bound job, seventh among eight active
FIFO entries in the account queue; the account's leading request was waiting
for capacity while all four Nebius nodes had eight GPUs allocated. The full
request is preserved. A separate one-GPU Kumo pilot was accepted as Studio job
4636, request `730008c3898f4171ba3a4cf47fa5c42e`, source `ad1db83`.
It failed `125:0` after 71 seconds before Python: GNU timeout rejects the compound
duration `14m45s`. The corrected manifest uses `885s` plus a 15-second kill
allowance. The submission host accepted that exact GNU timeout command with a
no-op child. Five local smoke contracts pass; the additional actual GNU parser
fixture skips on the Mac where coreutils timeout is absent and runs on Linux.
The Pool launcher already uses a valid seconds value and is unaffected.

## Measured Kumo official-split pilot

Job **4637**, request `12c2780f3b404b81bf28a8005b50d9f1`, completed `0:0` in
104 seconds. Source: `d17caa0b93980b8fdef4a0ca1030d4d0c8742f0f`. Device: NVIDIA
H100 80GB HBM3. Runtime: Python 3.12.16, SDM 0.3.0, torch 2.15.0, sklearn 1.9.1,
scipy 1.18.1, numpy 2.5.5, pandas 2.3.3. Mode/checkpoint/provider pins are those
in `kumo_studio_smoke.py`: small v1.0.1 classifier, eight estimators, batch one,
model seed 42, canonical calibration seed 19.

Fresh official `churn/r0f0` source-verified capture covers 1,667 test rows and
nested calibration counts **128 / 512 / 834**. All seven applicable methods
completed at all three budgets; failures are empty. The retained replay index
hash matches the captured index; the provider hash matches its pin. No test
label influenced fit, calibration reservation, folds or blending weights.

At 128 labels:

| Policy | Log loss | Brier (sum of class errors) |
| --- | ---: | ---: |
| raw | 0.1239263953 | 0.0575306172 |
| sigmoid | 0.1269840020 | 0.0583044671 |
| isotonic | 0.3226904381 | 0.0580540274 |
| temperature | 0.1307076437 | 0.0580838627 |
| beta | 0.1373082726 | 0.0577316816 |
| conventional policy | 0.1239263953 | 0.0575306172 |
| blend | 0.1237268908 | 0.0573707440 |

Raw is the strongest fixed 128-label policy on this one paired cohort. Blend
log loss is **0.160986% lower**, and Brier is **0.277892% lower**. The strongest
fixed paired 512-label reference is beta (log loss 0.1235366424); blend128 is
**0.154002% worse**, within the 1% margin on this split. Warm recalibration
median is 2.605 ms per 1,667-row batch, and blend128 fitting takes 60.022 ms.

The 2% log-loss target is **not met** here. Only one IID dataset/split was
measured; grouped/temporal coverage is absent and a one-dataset bootstrap gives
no useful cross-dataset uncertainty. Full criterion status remains unverified.
The result is not used to retune the frozen candidate or choose dataset-specific
test comparators. Detailed configs, scores, reliability, plots, receipts and
raw predictions remain in the private Studio result tree.

The next Causilo request `7f66763596164bb38d07d75d4a2a1e73` at source `d17caa0`
again remained STAGING with no native job. Operations confirmed no controller
intake/claim/batch, asset lease, NFS staged source or Slurm job, and no supported
self-service same-ID recovery/cancel. It is preserved without a duplicate.
Both registered caches were ready; cache count is not a proven cause. The
separate one-cache TabPFN official pilot is now prepared with four passing tiny
contracts; actual model execution remains pending.

TabPFN pilot job **4644**, request `64b8cea9c8ce4ed1be22d6fa65916385`, source
`fcd3c698e1b8a75c23d769fdec762c92c6e51c45`, is accepted and running. The exact
GNU timeout prefix was executed successfully on the submission host before
submission. No other native Studio calibration job is outstanding.

A Causilo one-cache alternative is prepared, not submitted: explicit
`--download-checkpoint` retrieves the same approved immutable classifier bytes
into private scratch with SHA256 verification and a bounded download. The
registered dataset cache remains required. Two targeted checkpoint-mode
fixtures pass. This does not recover or mutate the earlier unbound requests,
does not establish cache count as the cause, and leaves Pool 3323's frozen
mounted-checkpoint execution unchanged.

## Additional backend pilots

TabPFN job **4644** completed `0:0` in 108 seconds. Its retained result listing
contains the capture index, all evaluation reports and an empty failures file.
Aggregate report retrieval encountered the service rate limit; no quantitative
TabPFN calibration claim is made before auditing those reports. The pinned
TABPFN-3.5 license permits noncommercial research and limits subsequent output
uses; predictions remain private and are not distributed with this tool.

Causilo's bounded private-download alternative passed the dry run and was
accepted as Studio job **4646**, request `4c3f106679d04e6aace79071dec33283`,
source `c9146c0163d05f2f49a52366d86508fbbe48214d`. It uses the same approved
classifier hash, one GPU, the registered dataset cache and the existing
885-second timeout plus 15-second kill allowance. It is pending; no model
measurement is claimed yet. Prior unbound requests remain preserved.

Full Pool job **3323** remains pending for its round-robin user turn, with
zero allocated GPUs and zero GPU-hours at the latest check. The full success
criterion remains unverified.

TabPFN report retrieval subsequently succeeded (nine small files, 70,427 bytes).
All eight audit checks pass: source commit, provider pin, replay index checksum,
official partitions, calibration boundaries, all methods, no failures, and
three budgets with seven methods each. Detailed outputs and the numerical audit
remain private under the pinned model's permitted research mode. Full coverage
and success remain unverified.

Causilo job **4646** failed `1:0` after 95 seconds: the downloaded weights were
verified, but the SDK also requires `config.json` beside `model.safetensors`.
The private-download bundle now includes that 220-byte companion from the same
immutable snapshot, SHA256
`900b2bbbab73ae8e681bab2e418ce8a38143785706e092505b691544cea68764`.
The model configuration hash is recorded in provenance. Two targeted mode
fixtures pass, including the exact weights/config download pairing and shared
deadline. No successful Causilo calibration measurement is claimed.

The complete-bundle retry passed a fresh dry run and was accepted as Studio
job **4649**, request `676515e7b04f448a80c55d01758eb460`, frozen source
`629531905b903fa87070ff9dd5fc3ab48d8d4645`. The final accepted plan uses
node-05, one GPU, six CPUs and 128 GiB; application threads remain capped at
three. It waits normally under account limits, with no queue changes or
other outstanding native Studio calibration jobs.

## Studio workspace reservation blocker

Operations read-only diagnosis at 06:51–06:52 KST confirmed request
`676515e7b04f448a80c55d01758eb460` matches its Hub asset lease, controller
intake, owner/generation and native job **4649**. It is first of five in the
common Studio queue. The bound node-05 plan requires **192 GiB scratch**, but
the quota volume permits only **82,292 MiB** of new reservation. Nine confirmed
terminal workspaces retain their full 192 GiB quotas (**1,728 GiB total**);
completed predecessor 4648 is among them despite about 1.55 GiB actual usage.
Other terminal workspaces have had quotas reduced. GPU, memory, image and
dataset readiness do not explain this wait.

No supported user recovery command exists. Preserve the accepted job: the
controller will process it in original order when node-05 reservation headroom
returns. No release, cancellation, resubmission, accounting or filesystem
changes were made. This is separate from earlier unbound STAGING requests.
Full Pool 3323 remains live and normally pending; its source and queue are
unchanged. No Causilo calibration score or full success is claimed.
