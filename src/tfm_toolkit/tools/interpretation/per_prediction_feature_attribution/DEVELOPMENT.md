# Attribution implementation handoff

The persistent goal remains active. A passing pilot is intermediate; no full
acceptance or speed claim has been established.

- Lead branch: `codex/prediction-attribution-tool`, isolated clone in this chat's
  workspace, based on `7298e17a1b3a0b32458431c3c008e7572b51177f`. PR #3 and the
  original research checkout were not changed.
- Source protocol: Notion `42f90e8b997381e7b202c9bc1750bfd9`. All 51 TabArena
  repeat-0/fold-0 tasks, 18 exact tasks, 32 donors/queries, three backends and
  the complete success criterion remain required. See README for frozen seeds,
  budgets, normalization floor and reference-convergence rule.
- Implemented: exact enumeration, paired permutation paths with request-local
  coalition reuse, reuse-disabled control, exact weighting when the visited
  table is complete, scalar probability binding, optional backend factories,
  direct SHAP invariant reuse and shapiq baseline, workload loader and runner.
- Focused checks: 11 core, 14 backend/checkpoint, 5 pinned-SHAP, 6 evaluation,
  2 replay, 4 execution and 9 report contracts passed. The one-query synthetic audit
  is development evidence only. An earlier wheel import passed; rebuild the
  final wheel after remaining changes.

## Studio state — monitor before any new submission

Submission host: `node-05-dooho`. Read `/home/dooho/AGENTS.md`; activate
`/opt/gpu-studio/use.sh`. Keep at most one outstanding job from this chat.

- Job **4521**, lease `5dce61752b3b4ae982df3d2feb377d0c`: FAILED. Managed
  placement selected another worker, which lacked node-05's `/home/dooho`
  checkout. Retained log is under
  `/data/research/studio/runs/1003/LEASE/results/output/studio.log`.
- Job **4531**, request `0ee79d63750c4d919eb8de2b3aab60a3`: FAILED. Source and
  immutable runtime staged successfully and 15 then-current offline tests
  passed; script stopped before model execution because `RESULT_DIR` was unset.
  Corrected to `NUMS_RESULT_DIR` with a documented fallback.
- Job **4545**, request `2aadc17d70534dd7971f9711f3119c17`: **FAILED** after
  45 seconds. It passed 24 remote offline contracts, then the old combined
  Slurm/CUDA guard stopped before inference. That log cannot distinguish which
  condition failed. Current code accepts a managed Studio receipt when the
  container omits Slurm variables and prints a separate CUDA/device probe.
  No live-model success has been established. No outstanding job at this
  checkpoint; a new retry must record its receipt below/in chat outputs.

```sh
source /opt/gpu-studio/use.sh
squeue -j 4545
sacct -j 4545 --format=JobID,State,ExitCode,Elapsed
nums status 2aadc17d70534dd7971f9711f3119c17 --json
nums logs 2aadc17d70534dd7971f9711f3119c17
```

Remote isolated source:
`/home/dooho/research/tfm-prediction-attribution-01a2514d/repo`.
Managed Studio requires `studio submit` or committed-project `nums submit
--target studio`; direct `sbatch` is rejected. Direct batches do not package
node-local home paths. Use the committed manifest and monitor retained results.
Transient “no verified worker profile” readiness rejection created no job.

## Next required work

1. Submit the current corrected smoke with full commit, source fingerprint and
   exact preselected NUMS request ID. Check squeue first; keep one outstanding.
   Monitor to termination and get actual Causilo mixed-mask parity evidence.
2. Run the current complete offline contracts remotely, verify final wheel
   imports, and validate live classification, Kumo and TabPFN execution modes.
3. Save/reuse exact coalition tables for CPU fidelity evaluation; do not use
   replay time as live backend latency. Full-width references and nonconverged
   rows remain separate from the exact audit.
4. Execute the full manifest and baseline grid on authorized remote compute;
   use NUMS Pool for long sweeps. Report all 51 coverage cells per backend,
   dataset-balanced exact and full-width fidelity, scored rows/requests, setup,
   memory and warm single-row p95 against the fastest qualifying baseline.
5. Review measured deltas, improve any failing operating point, and create a
   reviewable draft PR/results record. Complete the goal only on checked full
   evidence. Preserve exact setup/licensing/measurement blockers if encountered.

SHAP Boolean lifting is a mathematical control, not the practical timing
baseline: it hides donor invariants. Categorical schemas must match exactly,
including category order, so preprocessing cannot silently change the game.
Kumo/TabPFN factory tests use stubs and do not prove live compatibility.

Recent additions: mixed donor/mask versus singleton parity; immutable model-byte
verification for all three factories; saved-game replay; 153-cell report with
manifest-derived exact coverage gates; clean-source fingerprint checks; managed
Studio/Pool identity handling. Live timings include fresh class binding with
separate solver/binding costs. Full-width reference calls/rows/timing are saved.
The new code still requires remote full-suite and model verification.

## Managed runtime diagnosis after the receipt fix

Job 4557 (request `b8f3455fef7d4ab1ba8bc6f2f3af2275`) is terminal FAILED.
It passed 60 remote tests (5 optional-SHAP tests skipped), verified the staged
source fingerprint, and confirmed CUDA available with exactly one GPU and
Torch 2.15.0+cu132. No Slurm variable was present inside the container; the
managed receipt route worked. The forecasting image lacks scikit-learn, so
Causilo import failed before fit. This is fixed by a pinned temporary tabular
dependency overlay; immutable-image Torch is retained.

Current smoke runs both regression and categorical classification with
Causilo1.5.1, one estimator, KV caching and retained preprocessing. It saves
partial exact games and five fresh requests for each of four methods; all
outputs remain a pilot. Local focused checks now total 55, including four
lightweight pilot contracts. The next retry must use the new full commit,
Python source fingerprint and exact new NUMS request ID. Monitor it from
this chat's output progress file; do not restart an accepted live request.

## Current integration after job 4574

Draft PR: https://github.com/nums-ai/tfm-toolkit/pull/11 (base PR3 branch; do not merge).
Job 4574 / request 4dc496c848f24ea1afd8ca2de7f00a57 is terminal FAILED.
All 64 remote contracts passed without skips; actual CUDA models fitted.
Mixed-mask versus singleton maximum differences: regression 0.00551645232469411,
classification 0.0006820559501647949. Both stopped before attribution/timing.
The dependency overlay and managed execution receipt fixes worked.

Core defaults now score singleton rows; optional expected_prediction checks
protect the received scalar and full coalition. Native backend factories stay
unchanged. Primary nDCG aggregation is mean of dataset means. Focused current
checks: core 14, evaluation 7, report 9, precision diagnostic 8 passed locally;
complete current suite and actual diagnostic require remote execution.
Next submit the committed precision mode with new source fingerprint/request.
Audit all 12 sequential configurations and native/cache-on fixed-shape probes.
Never relax tolerance or infer conformance from a new dispatch mode's agreement
without recording its own original prediction and native-singleton deltas.
All 51 x 3 backend acceptance, exact and full-width references, and matched
latency remain outstanding. Goal stays active.

## Fixed-shape evidence and next actual explanation pilot

Job 4601 terminal FAILED after 3m23s: all 76 remote tests passed, four native
configurations measured, eight strict configurations failed before parity
(reduced-precision split-K control requires cuBLASLt). Native cache on/off
changes singleton predictions; repeated singleton inputs were stable. Native
cache-on own-game padding audits at N32 and N256 passed both tasks. At N256
maximum mixed/reverse regression error was 1.169e-7, classification zero;
original-native-singleton deltas remain up to .004474 and .000168 respectively.
Retained raw evidence and external scheduler receipt are in chat outputs.

Factory now supports explicit native_batch_rows mode before class binding,
counts all padding, preserves original schema and returns requested indices.
Default native dispatch remains unchanged. Launcher fixed256 runs both task
exact games plus all four methods, with original prediction from that mode.
Logical game costs and actual native padded costs are separate for parity,
oracle, reference and warm requests. Current focused backend/received/pilot
checks: 29 passed. Fullrunner now defaults to singleton and saved full-width
references must reproduce and reconstruct the received prediction.
Submit fixed256 from clean committed source with fresh fingerprint/request;
check squeue, one outstanding job only, monitor to terminal. Next require
actual model baselines, other backends, and full TabArena benchmark. No mode
compatibility or attribution speed claim follows solely from the padding probe.

## Completed first attribution model pilot

Job4607 / request73dfd1ee3b604d6892121f5c08a51af6 completed0:0 in1m24s.
Source1bc6bd796734771d3f5d12470caf89518f6604d9 passed88 remote tests.
Both fixednative256 Causilo exact games and all40 timed requests succeeded.
Candidate L1=0/nDCG=1 on both one-query fixtures. Versus fastest qualifying
shapiq, measured p95 reduction was2.16% regression and-1.00% classification;
30% target not met. Keep goal active. Numerical exact tables independently
recomputed from saved values in a tiny CPU check; no backend rerun was needed.

Generic smoke now supports pinned Kumo and TabPFN with explicit profiles and
positive budget/repeat controls. Next initial singleton runs budget16/repeats1
under900s, one outstanding Studiojob only. Full non-Torch Linux dependencies
are locked; selected SDK installs no-deps preserve image Torch. Approved
TabPFN checkpoint876MB is fetched remotely after allocation checks; Kumo
small chosen onlyforpilot. No current Kumo/TabPFN live result yet. Pool runner
is integrated but must finish lead resource review before actual submission.

## Kumo compatibility and staged larger-run path

Job4612 / requestbdc8e5be9fa14b529b46de653f38f899 completed0:0 in3m29s.
Source22ebe9fea143d07324446111b61b22229a19988f passed105 remote tests.
Kumo SDM0.3.0 small/oneestimator/q500, native singleton: both exact synthetic
games and all8 requests completed; candidate L1=0/nDCG=1. One timed repeat
cannot support p95. Actual checkpoint hashes verified against immutable Hub.

Source now includes bounded Pool orchestration, fresh affinity bootstrap,
explicit oracle-only collection and exact-only selection. Focused Pool15 and
runner8 tests passed locally. Next stage TabPFN900s singleton pilot and
Pool18x32 Causilo exact-game collection (fourCPU/48GiB perGPU child;3600s
dataset/14100s parent/14400s external). Dry-run each request; no Pool job has
yet been submitted. Keep one outstanding Studio job from this chat and monitor
all accepted jobs. No full51/18 acceptance or30% speed target has been met.
Notionitem42f90e8b997381e7b202c9bc1750bfd9 now Inprogress with draftPR and
pilot regressions; criteria/protocol unchanged. Owner was not guessed.
