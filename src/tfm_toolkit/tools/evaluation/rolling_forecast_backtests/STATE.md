# Rolling Forecast Backtests validation state

The complete acceptance criterion remains the one in
[Notion #7](https://app.notion.com/p/42f90e8b9973810fa739ca364ed9fb7d).
Do not treat a synthetic pilot, manifest inventory, or successful model smoke as
completion. The persistent Goal remains active.

Draft implementation: [PR #10](https://github.com/nums-ai/tfm-toolkit/pull/10).
Direct tensor scoring is in commit `7a2fb606e3b149b58c601c16f8e8fc1c2b7460cb`.
Its ten affected replay contracts pass. Five measured synthetic repetitions at
that clean commit gave a median model-change rerun 48.5% faster than the native
FEV/common-scorer harness and 7.9% slower than cache control. The raw JSON is
attached to Notion #7. This passes only the pilot thresholds, not the full
same-backend/all-97 gates. The earlier failed cache threshold remains recorded
below as a diagnosed regression, not the current pilot result.

## Implemented and checked

- Isolated branch `codex/rolling-forecast-backtests-tool`, based on
  `7298e17a1b3a0b32458431c3c008e7572b51177f`. PR #3 and original checkouts are untouched.
- Cutoff-filtered immutable forecast inputs; provider/model/config/code/input
  identities; atomic checksummed per-window JSON artifacts; canonical output rows
  with forecast specification identity; scorer-only reuse; restart without append.
- Public Predictor factory/context-builder point bridge. The starting shared API
  has no quantile output, and forecasting context was a proposal at the base.
- 28 small CPU contract tests pass, including exact GluonTS 0.15.1 metrics/tensors
  for six synthetic upstream windows, constant/missing targets, FEV 0.10.0 native
  equality at daily/monthly/15-minute frequencies, corruption and process exit
  immediately before/after cache replace. Command: `python -m unittest discover -s tests`.
- Installed-wheel public import was checked in a separate environment outside
  the source directory before later reference-runner additions; repeat final wheel
  verification when implementation is complete.
- Actual pinned GIFT checkout validates exactly 97 distinct configuration names.
  Manifest SHA-256: `d89f8247cf455a953cdfb961b1ddd8fe452bfd8e3131b641fcc54234b710d949`.
- Required `c81dada...` loader and shared asset's `40124b1...` loader are byte-identical:
  source SHA-256 `5a3ddfd9701418a43a8a8a15090b6e654645888cdd36912e65fd4a48608da35c`.
  This does not by itself verify data or prepared-input parity.

## Compute and exact outstanding work

- Read `/home/dooho/AGENTS.md` on node-05. Submission host is reachable through
  `ssh node-05-dooho`; activate `/opt/gpu-studio/use.sh` before queue operations.
- Direct `sbatch` is disabled by the current service. `studio submit` accepts a
  managed script but can place it on node-03/04 where node-05 home paths do not exist.
- Job **4532**, lease `77441bebbe514123809e33f3537118a8`, failed before inference:
  `cd: /home/dooho/research/tfm-rolling-backtests-01a2514d/repo: No such file or directory`.
  Its terminal Slurm state is FAILED, exit 1. No model result exists for this job.
- Packaged retry **4546**, request `f53bf43f04e04b25b270161f3e666faf`, failed
  before inference: the registered runtime has no Python `pip` module. The source
  `ac40e9c` had assumed pip existed. The repair uses the runtime's verified
  `/usr/local/bin/uv` and explicitly stages the missing auxiliary packages.
- Retry **4556**, request **`fbdc144aa94f420882b653b42e7cc1b0`**, completed,
  exit 0, on node-05/H100. Source is `dfc47aef68d83a08d953b7cf80d55525d8e132c8`.
  It ran two actual Causilo point windows: cold 2 forecast calls in 15.542 s,
  warm 0 calls/2 cache hits in 0.636 ms with identical rows. This is a synthetic
  point smoke, not all-97, FEV, native-quantile or adoption evidence.
  Original result is `logs/gpu-4556/model-smoke.json` in this chat's remote root.
  Its payload job_id is null because the container does not receive SLURM_JOB_ID;
  use the authenticated request/Slurm receipt and keep the payload unchanged.
- No Studio job from this chat remains outstanding after 4556. Check the queue
  before the next submission and keep at most one outstanding. Other chats'
  jobs belong to their owners. Never infer termination from a logging timeout.
- Retry uses the committed `studio/nums-smoke.yaml` and `run-smoke.sh`, a 900-second
  process timeout, one GPU and four computation threads. Dry-run chose node-05,
  6 allocated CPUs, 128 GiB RAM and 192 GiB scratch. Output is `/results/model-smoke.json`.
- Model asset: `causilo-1-5-checkpoints:v1`, read-only at `/inputs/model`, archive
  SHA `c690225b4d5eaedb301c40642cc2968a8fd9186e17d7e54d50218376487197d8`,
  public Causilo 1.5 HF revision `4ca2275bae85014a19422e8c18fcf8f24c5c14e1`.
- Runtime: `ts-eval-runtime:v1`, image SHA
  `817ecd23819c6948fd9b87af38a22c03db46cdb7a1fec0dbcfac6da3056cc1e1`;
  Python `/opt/ts-eval/runtime/venv/bin/python`. Model overlay installs causilo 1.5.1
  in scratch without changing any existing source environment.
- Monitor with `nums status REQUEST --json`, `nums logs REQUEST`, `nums results REQUEST`
  and Slurm `squeue`/`sacct`. Hub rate limiting occurred while peer chats
  also polled; reduce hub polling frequency and retain the same handle.

## Remote CPU and full-data audit

- Remote root: `/home/dooho/research/tfm-rolling-backtests-01a2514d`.
  The private `cpu-venv` installs this tool's pinned reference requirements.
  CPU work runs in user-service cgroups with explicit CPUQuota, MemoryMax,
  TasksMax, RuntimeMaxSec and low scheduling/IO priority. `cpu_audit` records
  observed limits, exit codes and cgroup memory peak; GPU inference stays in Slurm.
- All 35 integrated contracts passed remotely at `a1920d2`: one CPU, 2 GiB cap,
  90-second deadline; observed cgroup peak 281,370,624 bytes. Three subsequent
  staging/source-identity contracts passed at `a6df81d` under one CPU/1 GiB.
- Actual `saugeen/D/short` replay passed all 20 windows and 6,000 rows at
  `a1920d2`. Official MASE 3.4130492934385144 and CRPS 0.4937202057525053
  are identical in the frozen reference and replay. Peak cgroup memory was
  160,628,736 bytes and elapsed audit 9.82 s. This is a deterministic fixture
  forecast on real data, not a model-quality result.
- Original data for all 97 configurations is now staged at `data/` under the
  remote root: 55 source directories, 170 files including the dataset card,
  1,590,360,458 bytes. Staging verified every file against pinned Hub Git/LFS
  metadata; verified manifest digest is
  `d42584810ab83f1f74a2fbd8b622729ea9db4e4efdfbf13d93da8b23cbcc9a94`.
  Evidence: `logs/data-verified-a6df81d.json`. Do not download this dataset to
  the Mac control machine. Jena's qualified sources are selected from the
  official notebook, rather than ambiguous unqualified Hub directories.
- **Superseded serial audit:** user unit **`tfm-rolling-gift97-a6df81d`** on node-05,
  invocation `33409390050d4f8eabc24ea081b247a8`, MainPID 2032828 at last check.
  It uses an isolated immutable clone `cpu-audit-a6df81d`, one CPU, 8 GiB RAM,
  128 tasks and a 21,600-second deadline. Last serial state: intentionally stopped after preserving 9 completed configurations.
  Watch with `systemctl --user show UNIT -p ActiveState -p SubState -p Result
  -p ExecMainStatus -p ExecMainPID` and `journalctl --user -u UNIT` over SSH.
  Results update atomically at `logs/gift97-correctness-a6df81d.json` after each
  configuration. Resource/exit evidence is `logs/gift97-resource-a6df81d.json`.
  First completed configuration: `bitbrains_fast_storage/H/short`, 5,000 windows.
  Its immutable source/data and caches are preserved. The four disjoint shards below replace this unit; do not restart it concurrently.
- The active audit covers frozen deterministic decile forecasts only. Real
  backend saved forecasts and all full workflow speed/restart gates remain required.
- Forecast-context integration now exists through an injected public builder and
  the native quantile capability in `context_bridge.py`; no sibling implementation
  was copied or merged. A real external-builder import smoke passed six frequency
  families. The owner confirmed immutable commit `b25e6e945d7c390f945d3f4b5e6aa1005097a1dd`
  is publicly fetchable on `codex/forecasting-context-tool` (draft PR #13).

## Remaining full criterion evidence

- Original Arrow data identity and official window/target/output-key parity for
  all 97 configurations, separately per supported backend; official global
  MASE/CRPS ≤1e-6 including undefined/population policy. `gift_replay` is implemented
  and running on the original pinned full data; the last completed partial report
  contains 9 configurations and 8,451 windows. This remains fixture-only evidence.
- Approved shared asset `ts-eval-gift-eval:v1` contains prepared Parquet inputs,
  not original Arrow directories. It records HF revision
  `30841734ac5cfddbd0c3bad6d09d2b6b32becbb0`, loader `40124b11a577684c4dc9293cc00dbd5265d9d0a1`,
  input-manifest SHA `b7ee3db20203431105489487ad4ac05cf44a50788be6f7641da6f558406946f0`.
  Verify any reconstruction against original pinned data before claiming parity.
- Causilo point smoke is complete; model-backed full coverage is not. Kumo
  portability and TabPFN runtime/checkpoint/approved-use setup remain unverified.
  Coordination requests were sent to the existing context-selection and
  forecasting-context chats; do not duplicate their shared adapter ownership.
- Shared reduction must run on all three required providers; specialist arms
  stay separate. Current Predictor bridge is point-only, not evidence for quantiles.
- Five repeated paired workloads across all coverage, changed model identity,
  scorer-only changes, fixed 40% interruption/restart, zero recomputation of
  unchanged completed windows, zero future reads, canonical clean-restart parity.
- Same-backend FEV ≥30% rerun speedup and ≤10% slowdown to the independent cache
  comparator with matching complete prep/scoring/output boundaries and peak RAM.
  `workflow_benchmark` is a synthetic development pilot, not the full gate.
  After correcting preparation fairness, a debug repetition failed the cache
  overhead gate. No adoption speed claim is supported.

Continue useful implementation and validation. Preserve exact errors, incomplete
coverage and measured deltas. Do not mark the Goal complete until all acceptance
evidence is checked against the full scope.

## Native quantile pilot in progress

- Source `bfd9905b347a9a8dc7367a8fd9a1bb27a216fe9c`; eight targeted
  workload contracts passed remotely in unit `tfm-rolling-model-contracts-pinned`
  (1CPU,2GiB,128tasks,90s). The first attempt lacked BLAS thread caps and failed
  while importing NumPy; capped retry passed. Retain both receipts.
- Managed Studio request `c411f793207541529598a17b6ffc836d`, job **4577**,
  last state PENDING. One GPU,6CPUs,128GiB, node05 placement in preview;
  timeout1800s. This is this chat's only outstanding Studio job. Monitor it
  through terminal state before submitting another. Do not change its source.
- Runtime/input versions match GPU4556. Native quantile Causilo source is pinned
  at `9507adc1a700b8f39a80355f7e18be3eb232b85c`; context source is hash-pinned.
  Synthetic only: five windows,horizon2,three row budgets4/8/16,changed first24,
  seed42. Repeated completed outputs have matched serialization/scoring boundaries;
  interruption timing is explicitly diagnostic due partial row construction.
- An initial large inline command preview was rejected before any job was created.
  A normal committed runner preview succeeded, followed by job4577. No GPU pilot
  result or full97 adoption pass is claimed at this checkpoint.

## Audit sharding and native pilot setup corrections

- Serial fixture service stopped intentionally after9 complete configurations/8,451
  windows. Pre-stop cgroup MemoryPeak685,420,544bytes,CPUUsageNSec3,649,990,863,000.
  Original report copied to `logs/gift97-preserved-a6df81d.json`; all fsynced forecast
  artifacts retained. The original cpu_audit metadata ended mid-run; the explicit
  stop receipt is required when interpreting that running-state file.
- Four active replacement units: `tfm-rolling-gift97-83431f3-s0` through `s3`.
  Source immutable clone `cpu-audit-83431f3` at
  `83431f3d28d7ca6264ed9e628eeaeef9f302566a`. Each owns22 remaining configs,
  CPUQuota100%,MemoryMax4GiB,Tasks128,RuntimeMaxSec21600,Nice15,IOWeight10;
  four CPUs/16GiB total maximum. All reuse the compatible original fixture cache
  with disjoint configuration identities. Config assignments and invocationIDs
  are in `logs/gift97-shard-plan-83431f3.json` and systemd receipts.
- New reports `logs/gift97-correctness-83431f3-sN.json`, resources
  `logs/gift97-resource-83431f3-sN.json`. Merge them with preserved9 using
  `merge_audits`; its strict pins, data-file hashes, explicit source-commit allowlist,
  duplicate rejection, exact reported NaN/inf encodings and tolerance checks prevent
  partial/sharded coverage from being presented as a full pass. Resource and full
  metric-population evidence remain separately required.
- Key microbenchmark:100,000-observation history,3 repeats,old median0.2001908s,
  compatible serializer0.1576577s,1.26978x; identical SHA256. This measures key
  serialization only, not an end-to-end speedup.
- Native quantile attempts4577,4582,4595 all failed before inference: worker lacks
  `.git`; then missing GluonTS; then missing aiohttp. Fixed explicit source arg,
  pinned reference overlay and full dependency resolution respectively. Keep the
  original logs/receipts. Direct authenticated SSH to this chat's matching NUMS
  request `results/output/studio.log` works while NUMS HTTP terminal retrieval is
  rejecting requests. Do not read unrelated request directories.
- Latest native source includes an optional CPU-only Studio `--preflight` mode,
  exact official/FEV five-window equality and0 forecastcalls; run that before the
  next GPU attempt. Synchronous native bridge keeps explicit backend weights
  resident while refitting each context; every workflow arm uses identical
  resident backend callables and recorded warmups. Eleven bridge contracts pass.
- Fresh-process saved-pilot verifier has5 passing bounded remote tests; merged
  audit contracts have8 tiny tests (remote check receipt pending at this edit).
- TabPFN v3.5 is publicly accessible and its correct repo is Prior-Labs/tabpfn_3_5.
  A precise user question is pending about professional license authority and
  noncommercial evaluation/output use under the pinned license. No weights were
  downloaded or terms accepted. Do not describe this as a Hugging Face access denial.

## Current checkpoint: two completed native pilots and bounded streaming execution

This section supersedes earlier live/pending statuses above. Goal remains active;
full97 criterion is unverified. Latest strict fixture coverage is13/97 configurations,
11,267 windows; four immutable83431f3 CPU shards remain running. No Studio job
from this chat is outstanding. Do not edit their checkout or discard partial caches.

- Causilo4600/request0af76d818633472187b5557b1ff7a1a8 completed node05/H100,
  sourceb1e6882e0de1c699bb4010f4f8044141b845f57c: five synthetic windows,
  three settings, five repetitions,759 calls including warmups. Model-change
  medians toolkit0.416635897s, FEV1.138055043s, control0.421139089s. Whole-process
  RSS3,373,973,504bytes. Fresh CPU restart300hits/0calls; official MASE/CRPS error0.
- Kumo4613/request0b996268c27a47ed97f1e568cdc5cdef completed node05/H100,
  source200ecfc56c795b52ad2f44314d8e649366667430: same bounded workload,759calls.
  Model-change medians toolkit1.167030651s, FEV3.429497952s, control1.166219339s.
  Whole-process RSS2,412,466,176bytes. Fresh CPU restart300hits/0calls; official
  MASE/CRPS error0. Native report SHA256
  6f7048f6e7b21ffdef4b185868306314c5bfebda8080371fceddb6d836fde42b.
- These are synthetic integration pilots, ZERO model-backed GIFT coverage. The
  FEV arm uses native windows/common scoring. Pilot interrupted timing boundaries
  and per-scenario RSS remain limitations. Exact raw reports and joined receipts
  are retained in this chat's outputs and own managed request directories.
- SQLiteWindowManifest retains keys/ranks/input-target digests, not full histories.
  StreamingForecastSink format2 writes bounded Parquet parts, a disk tensor index,
  exact logical digests and a final COMMITTED marker. run_stream_arm uses one
  scenario/source iterator at a time, fixed canonical prefix, duplicate/missing
  checks and official global output scoring inside the timer.
- Saved native Causilo/Kumo forecasts passed CPU streaming integration:60 total
  hits/0calls, exact rows/tensors/scores/official metrics, no vendor modules loaded.
- Real ett2/D/short fixture integration passed21 official windows,7 expanded series,
  exact native FEV histories/targets. Three actual SIGKILL subprocesses stop at25/63
  stable combinations. Fresh cached processes hit25/compute38 vs stock63; all
  canonical full outputs and official metrics match. Fixture only, no speed claim.
- Period optimization contracts pass11 frequencies and exact old cache keys.
  Bounded30,000-observation microbenchmark: converter2.26857x; context adapter
  104.93850x; exact external context tables. This is not workflow speed evidence.
- New studio/gift_forecaster.py builds pinned lazy Causilo/Kumo profiles whose
  identities are stable across datasets and checkout relocation; fresh context
  binding per call, resident native weights. Caller owns synthetic nonbenchmark
  warmups, global RNG seeds and hardware metadata. Nine targeted remote contracts
  passed in tfm-rolling-gift-factory-contracts.
- Next: real-GIFT model worker and five-repeat orchestrator, metadata census for
  full global selection/cost planning, then concrete Pool execution. Pool preview
  accepts8GPU resources; no Pool job has been submitted by this chat.
- TabPFN3.5 professional authority/noncommercial use question remains pending;
  no weights downloaded or terms accepted. Correct public repository is
  Prior-Labs/tabpfn_3_5; do not misreport an access denial.

### Follow-up verification and setup result

- Source681e5b1:58 selected source/streaming/factory/context/manifest contracts
  passed in tfm-rolling-stream-source-regression (1CPU/2GiB/180s). Twelve FEV
  contracts passed separately in tfm-rolling-fev-stream-regression (1CPU/2GiB/90s).
- Source84dc600 extends declared-point median enforcement to both `median` and
  `native median`; all7 source/scoring tests pass in
  tfm-rolling-native-median-contracts (1CPU/2GiB/90s), including rejecting
  wrong point values for both declaration forms before publishing metrics.
- Real-GIFT setup launcher run-gift.sh stages only selected original Arrow files,
  pinned reference source and approved model. Use `COMMIT backend config --stage-only`
  with the committed NUMS runtime manifest for setup without inference; omit mode
  or use --benchmark only when the new gift_workload module is available.
- Two source681e5b1 CPU Studio setup previews succeeded with node05/0GPU/6CPU,
  but actual submissions were rejected before creating a job: `No worker with a
  verified Studio resource profile is available.` No request/job ID exists for
  those attempts. Retain this access issue separately from completed4600/4613.

### Complete official workload census, not forecast qualification

- Source526a9b305fb1ba1a25d99c96669a8085b000b2d2, immutable remote
  census-526a9b3. Eight tiny census contracts passed remotely before execution.
- Unit tfm-rolling-gift97-census-526a9b3, invocation
  d93961d7636b4bd7895a79e326bf9846 completed0 in52.52s (wrapper52.92s),
  CPUQuota100%,MemoryMax2GiB,Tasks128,deadline1800s. cgrouppeak206,696,448bytes.
- All97 configurations:371,330 official windows,1,113,990 original3-profile
  combinations,6,507,952,801 history observations/pass,40,670,379 label positions,
  maxhistory140,208,maxhorizon900. Source/data/CSV identities agree throughout.
  No Observation histories constructed; no forecasts generated. Missing-value scans
  were disabled and their counts are explicitlynull. This does not advance the
  fixture correctness coverage or native model-backed coverage.
- Smallest integration case us_births/M/short:2windows,H12,totalhistory444.
  Prefer this for the first real model worker test; still keep all97 finalscope.
- GlobalWorkloadPlan c8fde4b has5 boundedremote passing tests including every
  possible prefix on a mixed-size fixture, exactintegerrounding atlargecounts,
  order/shard invariance and required-manifest completeness. Full97 global40%
  prefix is445,596 combinations. Plan metadata is not execution evidence.
- Saved census/resource reports: logs/gift97-census-526a9b3.json and
  logs/gift97-census-526a9b3-resource.json; copies retained in chat outputs.

### Official populations and real-data model setup

- All97 target-population scan at526a9b3 completed0 in54.32s,1CPU/2GiB.
  Unit tfm-rolling-gift97-population-526a9b3, invocation
  b1b71fad702f4c39982cf7971c2d7119; cgrouppeak205,316,096bytes.
  40,670,379 forecast-label positions:430,883NaN,40,239,496valid,0infinite.
  Source/label scans match the no-scan census exactly on every configuration's
  window/series/source metadata digests and counts. Missing history populations
  and metric-defined populations were not measured by this census.
- Joined partial13 fixture audit has exact official window counts and
  point+decile row cardinalities:11,267windows/8,907,700rows. This cardinality
  cross-check does not independently compare individual output keys.
- ManagedStudio setup4645/request65183cfdd3284b97be759ec50e72677c completed0
  in50s on node05,1GPU/6CPUs,source526a9b3,us_births/M/short. Verified original
  Arrow metadata, context/provider Git blobs, vendor revision and actual Causilo
  checkpoint SHA; four profiles constructed zero models and made zero calls.
  Preflight artifact SHAa433374e5601ad8b393ffacfae34e57477c710159c9dbe4779e14cf5b0d8ae99.
  HTTP nums status now works for this request. No Studio job outstanding.
- Workload command was bounded with timeout600. Managed Slurm TimeLimit showed
  UNLIMITED; decreasing it to15minutes via scontrol was denied because NUMS
  controls the job. Do not bypass managed control or claim a scheduler deadline.
  Monitor command/job completion and preserve both boundary facts.
- ScenarioMemoryMonitor1f974c7 has9 passing boundedremoteLinux tests including
  the live fresh-child reset check. Linux own-process VmHWM reset gives a
  kernel-reported scenario highwater; fallback sampling is explicitly approximate.
  Neither includes children or GPU memory; proc accounting itself is asynchronous.
  Resetting the shared mm highwater can affect subsequent ru_maxrss, so it must
  not be presented as an untouched lifetime peak.
