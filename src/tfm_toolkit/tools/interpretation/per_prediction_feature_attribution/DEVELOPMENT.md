# Attribution implementation handoff

The persistent Goal is active. **Full acceptance is not met.**

- Branch: `codex/prediction-attribution-tool`, isolated from PR #3 at
  `7298e17a1b3a0b32458431c3c008e7572b51177f`.
- Draft PR: https://github.com/nums-ai/tfm-toolkit/pull/11 . Merge neither PR.
- Acceptance source: https://app.notion.com/p/42f90e8b997381e7b202c9bc1750bfd9 .
  Status is In progress; criterion and protocol remain unchanged.
- Existing shared Predictor and adapters are unchanged. The tool has exact and
  paired-permutation APIs, additive scalar factories, pinned baselines, checkpoint
  verification, saved-game replay, coverage reporting and recovery journals.

## Current execution state

Studio CPU job **4648** is accepted and pending in the protected queue. Request
`3282ff87f5094bda966f31591b772102`, source
`c505f5b8437b2fd10e4e60dca9b586a9ab0fa7de`, Python fingerprint
`3bedf84b000b3694f07ab7a3a53c92d7583cf41b26f9d00d5a1367d245144a69`.
It reruns all 51 input checks with zero GPUs, six allocated CPUs, four application
CPU cores, 48GiB address-space bound and 900s external timeout. Monitor to terminal
before any different Studio submission. No Pool job is outstanding.

1. Official-input validation is corrected; rerun all 51 checks remotely.
   Preflight 4642 attempted all 51: 21 passed and 30 failed one dimension guard.
   The pinned TabArena generator stores `N*2/3` and `N/3` for every fold. These
   fractional averages must not be independently truncated to integer counts:
   that expects `N-1` rows when N is not divisible by three. Preserve the actual
   official repeat 0/fold 0/sample 0 indices and all original columns. Validate
   raw dimensions, three-fold metadata and a complete valid partition with
   legitimate floor/ceiling fold sizes; never resplit or discard rows.
2. Timing now uses reproducible interleaved rounds instead of fixed method blocks.
   Keep budgets, model seeds and the game unchanged. Warmups must exercise the
   same fresh class-binding path as measured requests. The new schedule is `interleaved_rounds_v1`; prior one-repeat
   official measurements confound methods with execution order.
   Twenty-seven focused loader, request, schedule and recovery tests passed
   together locally; current full-suite and actual-input checks remain remote.
3. After input verification, submit corrected source for exact-game collection.
   Pool job 3321 (`78dc5b605d6d4f04b38fdf45d9118a7c`, source `669e656`) was
   cancelled while queued because its immutable source has the loader defect.
   Terminal cancellation was confirmed at 2026-12-07T21:20:01Z: 6,674 seconds
   queued, zero GPU hours, no node assigned. Use a new request for changed source.
4. Reuse saved exact tables for remote CPU fidelity analysis, then measure
   qualifying operating points. Full acceptance still needs all 51 datasets per
   backend, all 18 exact datasets × 32 queries, independent full-width references
   with nonconvergence coverage, and the matched-fidelity 30% p95 improvement.
   A passing pilot cannot complete the Goal.

## Checked evidence

All model pilots below used actual H100 80GB GPUs. Synthetic fixed256 pilots used
one query and five timed repeats per task, 32 donors, 64 context rows and one
estimator. They do not establish full-workload p95 or supported-input coverage.

| Backend and mode | Completed evidence | Candidate p95 reduction versus fastest qualifying shapiq, regression / classification |
| --- | --- | --- |
| Causilo 1.5.1, KV cache and retained preprocessing, fixed native256 | 4607: 88 tests, two exact synthetic games, 40 timings | 2.16% / -1.00% |
| Kumo SDM 0.3.0 small, q500, fixed native256 | 4633: two exact synthetic games, 40 timings | 5.77% / -3.72% |
| TabPFN 10.3.0, approved 3.5 base, fixed native256 | 4633: two exact synthetic games, 40 timings | 5.81% / 1.22% |

Candidate normalized L1 was zero and nDCG was one on every listed pilot query.
None meets the 30% target. Job 4633 passed 139 tests and verified filename-preserving
TabPFN checkpoint staging and passive Kumo feature-footprint capture on GPU.
Kumo native-singleton compatibility also passed job 4612: 105 tests, two exact
games and eight timings; its single repeat supports no p95 claim.

Official Causilo pilot 4640 (`b308d875170e4af2ba5e80725c7d1413`, source `d623a8c`)
completed 0:0 in 4m25s, passed 147 tests and produced 52 timings. Airfoil Self Noise
and Maternal Health Risk used full official train context and 32 donors, but only
one query and one timed repeat each. Under the common fidelity bar and candidate +0.02 guardrail, observed candidate
versus fastest qualifying baseline latency was 227.75 versus 210.60ms (SHAP) on Airfoil and
678.09 versus 460.79ms on Maternal Health. These are diagnostic observations,
not p95 results. Both methods used the same native-call and padded-row counts;
the maternal difference also appears in identical class-binding work. Preserve
this inconclusive timing result rather than attributing it to fewer model calls.

CPU-only synthetic job 4628 (`94d5d477ff4f4592b8277c89341b1953`, source `42d2a37`)
completed 0:0 in 4m03s: 127 tests and 756 measurements, four queries, three repeats.
Candidate budget 128 matched all tested exact fixtures. Budget 32 failed the
interaction fixture: median normalized L1 0.75147, mean nDCG 0.93899. Newer
synthetic artifacts retain raw vectors and exact tables; an independent
all-permutation four-player test audits exact weights.

CPU input preflight 4642 (`dfd9a369da12460da45cba07e7f2286a`, source `813bc6d`)
finished all attempts in 3m01s, exit 1:0. All 156 tests passed; 21 input tasks
passed and 30 failed the dimension check described above. It fitted no models.
It enforces four CPU cores and a 48GiB address-space limit in an isolated job.

Small aggregates, logs and scheduler receipts are retained in the implementation
chat outputs: `fixed256-4607/`, `kumo-4612/`, `tabpfn-4616/`, `precision-4601/`,
`fast-backends-4633/`, `synthetic-4628/`, `official-pilot-4640/` and
`input-preflight-4642/`. Raw official prediction tables and datasets stay remote.

## Frozen protocol and reporting

Manifest SHA256:
`856b1b73ee64d11567b965c85adb5faeadd4ad4bec346f3fe6fb8a428ee968e7`.
Use all 51 official repeat 0/fold 0 tasks; 18 original widths are at most ten.
Seed 42 selects 32 whole train donors and 32 fixed held-out queries. Pass full
train context, mask original columns before preprocessing, and bind the original
predicted class and scalar output scale within each comparison.

- Core scoring defaults to singleton. Native Causilo batching failed singleton
  parity; explicit fixed-native256 explains its own received prediction. No
  equivalence to native singleton is claimed. Mixed-mask tolerance is unchanged.
- SHAP 0.54.1 direct donor masking is the practical baseline; Boolean lifting is
  a separate fidelity control. shapiq 1.9.0 KernelSHAP uses the same predictor/game.
- Report signed normalized L1 with floor 1e-8, dataset-balanced aggregation,
  mean top-3 nDCG, near-zero absolute errors, residuals and material signs.
- Full-width references use seeds 1701/2903/4517 and budgets 4096/16384/65536;
  all-pair L1 ≤0.05 and nDCG ≥0.98 determine convergence. Keep failed and
  nonconverged queries in coverage and cost reporting.
- Timings include fresh binding, masking, preprocessing, prediction, attribution
  and received-prediction checks. Setup, references, parity and warmups are
  reported separately. Count native padding and logical game rows separately;
  fit-internal passes are outside wrapper endpoint totals.
- Report gates require full 32-query × 20-repeat timing points, complete reference
  stages and actual positive cost evidence. Oracle-only shards cannot pass timing
  gates. Partial recovery preserves completed records without inventing work.
  Manual source, checkpoint, hardware and synthetic audits remain necessary.

## Compute and source receipts

The Mac is a lightweight control machine. Full suites, datasets and models run on
approved isolated remote compute. Fetch only small aggregates and receipts; keep
bulk prediction tables and bulk fidelity analysis remote.

Submission host: `node-05-dooho`. Read `/home/dooho/AGENTS.md` and activate
`/opt/gpu-studio/use.sh`. Own remote checkout:
`/home/dooho/research/tfm-prediction-attribution-01a2514d/repo`.
Use managed `nums submit`; direct sbatch is disabled. Check `squeue --me` before
every Studio submission. Keep at most one outstanding Studio job from this chat
under the shared one-GPU/13-CPU limits. Never change other tasks' workloads.

Pool uses eight one-GPU workers with four disjoint CPU cores and a 48GiB physical
RSS watchdog each; dataset timeout 3,600s, internal total 14,100s, external timeout
14,400s. The one-second watchdog is not a cgroup cap. Fresh affinity bootstrap
avoids preexec hooks with BLAS threads; cleanup targets only owned process groups.
Actual Pool orchestration still needs remote verification. Explicit exact-only
and oracle-only phases remain partial work.

Record full Git commit, Python fingerprint, exact NUMS request ID, installed
versions, checkpoint hashes, device and external scheduler job ID. Managed
containers may omit Slurm variables. Use `RESULT_DIR`/`NUMS_RESULT_DIR` for retained
outputs and request-specific TMPDIR for caches. Pinned non-Torch overlays retain
immutable-image Torch 2.15.0+cu132. Back off on shared API 429 responses; use Slurm
for Studio monitoring. Never resubmit accepted requests to bypass queueing.
Legacy SSH transport is unconfigured; do not change shared CLI settings.

## Retained failure history and licensing

| Job / request | Outcome |
| --- | --- |
| 4521 | Worker could not see submission-host home checkout; use managed source packaging. |
| 4531 | RESULT_DIR was unset after 15 tests; result-mount fallback corrected. |
| 4545 | 24 tests passed; old Slurm-only guard rejected managed runtime; receipt identity corrected. |
| 4557 | 60 tests and five optional skips; CUDA available, sklearn missing before fit; dependency overlay corrected. |
| 4574 | 64 tests, models fitted; mixed-mask errors 0.0055164523 regression / 0.0006820560 classification stopped attribution. |
| 4601 | 76 tests; four native task/cache configurations failed parity while repeated singletons were stable. Eight strict configurations failed fitting because split-K controls require cuBLASLt. Cache-on fixed shapes 32/256 passed their own-game checks. |
| 4616 | 112 tests; resolved HF cache path lost safetensors suffix and selected Torch reader. Verified bytes are now staged under exact repository filenames, with private lifetime management, no SDK or deserialization-policy change. Job 4633 verifies the fix. |
| 74612c25a0d04b95b5795ec3aff3f720 | Exact-ID retry returned no verified Studio resource profile; no job submitted. Superseded by a deliberate new-source run, not an uncertain duplicate. |

Toolkit source licensing remains a maintainer decision. Runtime and model terms
are pinned in the README and shared registry. Use research-approved execution
modes; never commit checkpoints or publish raw datasets. The existing research
lead has received task-related progress and resource updates under user AGENTS
authorization. No unrelated chat or workload was changed.
