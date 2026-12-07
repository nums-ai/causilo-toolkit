# Attribution implementation handoff

The persistent Goal is active. Full acceptance is **not met**.

- Branch: `codex/prediction-attribution-tool`, isolated from PR #3 at
  `7298e17a1b3a0b32458431c3c008e7572b51177f`.
- Draft PR: https://github.com/nums-ai/tfm-toolkit/pull/11 . Do not merge it or #3.
- Source criterion: https://app.notion.com/p/42f90e8b997381e7b202c9bc1750bfd9 .
  Status is In progress; criterion/protocol unchanged; Owner was not guessed.
- Current code includes exact/permutation APIs, additive scalar factories,
  pinned practical baselines, exact replay, full-width references, reporting,
  source/checkpoint receipts, and bounded Studio/Pool runners. Existing shared
  Predictor and adapters are unchanged.

## Checked evidence

| Backend/mode | Actual evidence | Limit |
| --- | --- | --- |
| Causilo 1.5.1, one estimator, KV cache/retained preprocessing, fixed native256 | Job4607, source1bc6bd7: 88 remote tests, two exact synthetic games, 40 timed requests, no failures. Candidate L1=0/nDCG=1 on both queries. | One query and five repeats per task. Versus fastest qualifying shapiq, measured p95 reduction 2.16% regression / -1.00% classification. 30% target not met. |
| Kumo SDM0.3.0 small, one estimator, q500, native singleton | Job4612, source22ebe9f: 105 remote tests, two exact synthetic games, eight timed requests, hashes verified. Candidate L1=0/nDCG=1 on both. | One timed repeat, no p95 claim; batching and TabArena unverified. |
| TabPFN10.3.0, approved3.5 base | Job4616, source669e656: 112 remote tests passed; weights verified; both fits stopped at checkpoint loader. | Zero games/timings. Extensionless HF cache target selected Torch reader for safetensors bytes. |

Raw model games, counts, versions, logs and joined scheduler receipts are in
this chat's outputs: `fixed256-4607/`, `kumo-4612/`, `tabpfn-4616/`, and
`precision-4601/`. They are synthetic data, not TabArena completion evidence.

## Active jobs and next steps

1. Pool job3321, request `78dc5b605d6d4f04b38fdf45d9118a7c`, source
   `669e656b5b3d1b59f6fba71fc365c676dbdc2073`: accepted for Causilo exact-only
   oracle collection, 18 datasets x32 official test queries, **no method timings**.
   Last checked pending in the managed round-robin queue. Follow its current
   status before any retry; source is immutable even if this checkout advances.
2. Retry TabPFN after the verified extension-preserving staging fix. The factory
   now keeps the exact repository basename in private indexed directories,
   hardlinks verified bytes where possible and copies only across filesystems.
   SHA256/size are checked again; lifetime follows the prepared object. No SDK
   patch or deserialization-policy change. Twenty-four backend stub tests pass.
3. The next successful TabPFN smoke also runs four-query/three-repeat synthetic
   fixture auditing remotely. Managed synthetic metadata is checked before work;
   five focused metadata tests pass. This is fidelity evidence, not p95 adoption.
4. Reuse saved exact tables for remote CPU fidelity evaluation. Then measure
   actual qualifying operating points on the same fitted predictor/game. Run
   all51 datasets per backend and independent full-width references, retaining
   nonconvergence, capability exclusions and failed cells. Passing pilots cannot
   complete the Goal.

## Protocol and resources

Manifest SHA256:
`856b1b73ee64d11567b965c85adb5faeadd4ad4bec346f3fe6fb8a428ee968e7`.
All51 official repeat0/fold0 tasks; all18 original widths <=10 exact audited.
Seed42; 32 whole train donors and32 fixed held-out queries. Full train context
is passed; never silently truncate. Mask original columns before preprocessing.
Bind the original predicted class and scalar scale within a comparison.

- Native batching failed Causilo singleton parity. Core defaults to singleton.
  Fixed-native256 is a separate explicit mode; original prediction/class binding
  use that mode too. Per-query mixed-mask validation remains mandatory and its
  tolerance is unchanged. Native singleton equivalence is not claimed.
- Count actual native calls and padding rows separately from logical game costs.
  Timings include fresh binding and received-prediction checks; setup, reference,
  parity, binding and solver costs are visible separately.
- Exact fidelity: signed normalized L1 (floor1e-8), dataset-balanced aggregation,
  mean top3 nDCG, near-zero absolute errors, reconstruction and material signs.
  Full-width references: seeds1701/2903/4517, budgets4096/16384/65536, all-pair
  L1<=.05 and nDCG>=.98. Nonconverged rows keep coverage/cost evidence.
- SHAP0.54.1 direct original-column masker is the practical baseline. Boolean
  lifting is a fidelity control only. shapiq1.9.0 KernelSHAP shares the game.
- Do no heavy local work on the Mac. Full suites, models and datasets run on
  approved isolated remote compute. Local checks stay tiny and single-threaded.

Submission host: `node-05-dooho`; activate `/opt/gpu-studio/use.sh` and follow
`/home/dooho/AGENTS.md`. Own remote checkout:
`/home/dooho/research/tfm-prediction-attribution-01a2514d/repo`.
Use managed `nums submit`, not direct sbatch or node-local home paths in jobs.
Check `squeue --me` before each Studio submission. Keep at most one outstanding
Studio job from this chat under shared one-GPU/13-CPU limits; let it queue.
Never touch other goals' jobs, code or environments.

Pool uses eight one-GPU workers, each four disjoint CPU cores and48GiB physical
RSS watchdog;3600s per dataset,14100s internal total,14400s external timeout.
The watchdog samples each second, not a cgroup cap. Fresh affinity bootstrap
avoids preexec hooks with BLAS threads; cleanup targets only owned process groups.
All51 plan cells and partial shards survive failures. Exact-only/oracle-only
phases are explicit partial work. Fifteen Pool and eight runner focused tests
pass; actual Pool orchestration still needs remote verification.

Use complete commit, Python fingerprint and exact requestID. Preserve original
NUMS status/submission receipts and join actual numeric job IDs externally;
containers may omit Slurm environment variables. `RESULT_DIR`/`NUMS_RESULT_DIR`
are retained output; caches are request-scoped under TMPDIR. Pinned non-Torch
locks plus selected SDK --no-deps retain immutable-image Torch2.15.0+cu132.
NUMS API can return429 under shared traffic: back off, use Slurm for Studio,
and never resubmit an accepted request to bypass monitoring delays.

## Terminal setup/measurement history

| Job | Exact outcome |
| --- | --- |
|4521| Worker could not see submission host home checkout. Use source packaging. |
|4531| RESULT_DIR unset after15 then-current tests. Result mount fallback fixed. |
|4545|24 tests passed; old Slurm-only guard rejected managed runtime. Receipt identity fixed. |
|4557|60 tests/5 optional skips; CUDA available; missing sklearn before fit. Dependency overlay fixed. |
|4574|64 tests; actual models fitted; native mixed-mask maximum differences .0055164523 regression/.0006820560 classification. Guard stopped before attribution. |
|4601|76 tests; four native task/cache configurations measured and failed parity; repeated singletons stable. Eight strict configurations failed fitting because split-K controls require cuBLASLt. Native/cache-on fixed shapes32/256 passed own-game checks. |
|4607|Completed as Causilo pilot above; latency target not met. |
|4612|Completed as Kumo singleton compatibility pilot above. |
|4616|112 tests; TabPFN verified safetensors sent through Torch reader due resolved suffix loss; fixed staging awaits retry. |

Toolkit source licensing remains a maintainer decision. Runtime/model terms
are pinned in the README and shared registry. Use research-approved modes;
keep checkpoints and raw datasets out of commits and published artifacts.

## Latest control-plane checkpoint

TabPFN retry request74612c25a0d04b95b5795ec3aff3f720 uses immutable3df5fc8
source andef628ddfb50c9b5aab60e00f9ad0d49c8336e01299c47abc74b2036c978f576a.
Its first receipt was unconfirmed; exact-ID retry returned No verified Studio
resourceprofile, **no job submitted**. No corresponding Slurm job was observed.
Do not create a different request to evade uncertain state. Retry those exact
settings only after readiness recovers, unless deliberately staging a newrun.
Whoami confirmsdooho@nums.world with GPU service access. LegacySSH transport
is not configured; do not change sharedCLI configuration. HTTPS429 calls need
backoff. Pool3321 remains pending round-robin at lastsuccessfulcheck,0 allocated
GPUhours; its acceptedrequest is not being resubmitted.

New local focused checks: passiveKumo provenance26 and numeric-mask contracts18
passed. These additions need current remote suite/model verification. Synthetic
CPU mode can use a bounded isolated Studio0GPU allocation while GPU readiness
is unavailable; keep the one-outstanding-Studio-job rule. Full-table prediction
outputs and bulk fidelity analysis must remain on approved remote compute. Fetch
only small aggregates/receipts to the control Mac, not bulk tables or datasets.

## Current checked CPU evidence and report gates

Job4628 /94d5d477ff4f4592b8277c89341b1953 completed0:0 in4m03s,0GPU/6CPU.
Source42d2a37 passed127 remote tests and produced756 synthetic measurements.
Budget128 candidate matched every exact fixture/query. Budget32 interaction
median L1=.75147, mean nDCG=.93899: retain asfailedoperatingpoint. No TFM
latency adoption follows. New synthetic artifacts retain rawvectors and exact
tables; an independent all-permutation four-player test audits exactweights.

Report now checks per-wide-dataset/method full32x20 local-budget coverage,
completed reference stages and actual positivecost evidence. Oracle-only
records cannot masquerade as timings; partial reference attempts cannot pass
completed-protocol gates. Nonconverged baselines remain anchored to knownf0.
Native padded paritycosts are distinct from logical gamecosts. Fullrunner
records initial prediction/repeat-parity/warmups and total wrapperendpoint
traffic; fit-internal passes are excluded. Current focused report19, runner9,
syntheticmetadata6 and core19 checks passed locally; current fullsuite/model
verification still required. Pooljob3321 is still an accepted queued request,
never resubmit it to bypass queueing or API limits.

## Completed all-backend fixed-mode pilot

Job4633 /df3050a457ff4ce6adad180b33bbc7d0 completed0:0 in1m36s, sourceacaa4dd.
139remote tests passed; Kumo+TabPFN four exact games/80 timed requests allpassed
onH10080GB. Bothtasks/backend candidate medianL1=0/nDCG=1. Same-mode fastest
shapiq p95 reductions: Kumo5.77%reg/-3.72%class, TabPFN5.81%reg/1.22%class.
None meets30%. TabPFNcheckpointstaging andKumopassivecallback now GPUverified;
allthree requestedbackends have realmodel workflowproof atfixednative256.

Journal/recovery is integrated;17focused tests pass. Currentcode still needs
remotefullsuite verification afterjournal addition. Nextofficialdatapilot:
Causilo airfoil_self_noise+maternal_health_risk, officialfulltraincontext,32fixed
donors,1query/1repeat, unchangedbudgetgrid, fixednative256. Scopeexplicitpilot,
notfullcoverage. ThischecksOpenML loader andactual taskworkflow while Pool3321
waitsforroundrobin. Retainfulltablesremotely andonlysmallreceipts/aggregatessent
toMac. Do notresubmitacceptedPoolrequest.

## Input-preflight fallback prepared

CPU-only data_preflight module has9 mocked tests passing. It validates official
inputs without loading models, under4CPU/48GiB process bounds; modes
data-preflight(two tasks) /data-preflight-all(all51) require a0GPU900s isolated
job. It has not executed actualdata yet. Waituntil officialStudio requestb308
admission is resolved before anydifferentStudio request (oneoutstandingrule).
Pool3321 lastsuccessfulstatus:pendingroundrobin,5900squeued,0allocatedGPUhours.
A status/resource coordinationupdate wenttotheexistingresearchleadchat under
userAGENTS task-relatedfollow-upauthorization; nootherjobs werechanged.
