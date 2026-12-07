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

## Compute and exact outstanding job

- Read `/home/dooho/AGENTS.md` on node-05. Submission host is reachable through
  `ssh node-05-dooho`; activate `/opt/gpu-studio/use.sh` before queue operations.
- Direct `sbatch` is disabled by the current service. `studio submit` accepts a
  managed script but can place it on node-03/04 where node-05 home paths do not exist.
- Job **4532**, lease `77441bebbe514123809e33f3537118a8`, failed before inference:
  `cd: /home/dooho/research/tfm-rolling-backtests-01a2514d/repo: No such file or directory`.
  Its terminal Slurm state is FAILED, exit 1. No model result exists for this job.
- The packaged retry is **4546**, request **`f53bf43f04e04b25b270161f3e666faf`**,
  source commit `ac40e9cdf0f1b4bfd6faca1197589d42ad0c6cdb`.
  Last confirmed state: PENDING, protected Studio queue, not terminal.
  Keep monitoring this exact request. Do not duplicate, release, hold, reprioritize,
  or infer termination from a log/status timeout. Keep at most one outstanding
  Studio job from this chat; other chats' jobs belong to their owners.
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
  and Slurm `squeue -j 4546`/`sacct`. Hub rate limiting occurred while peer chats
  also polled; reduce hub polling frequency and retain the same handle.

## Remaining full criterion evidence

- Original Arrow data identity and official window/target/output-key parity for
  all 97 configurations, separately per supported backend; official global
  MASE/CRPS ≤1e-6 including undefined/population policy. `gift_replay` is implemented
  and checked on tiny fixtures, not executed on the full data.
- Approved shared asset `ts-eval-gift-eval:v1` contains prepared Parquet inputs,
  not original Arrow directories. It records HF revision
  `30841734ac5cfddbd0c3bad6d09d2b6b32becbb0`, loader `40124b11a577684c4dc9293cc00dbd5265d9d0a1`,
  input-manifest SHA `b7ee3db20203431105489487ad4ac05cf44a50788be6f7641da6f558406946f0`.
  Verify any reconstruction against original pinned data before claiming parity.
- Model-backed Causilo evidence is still queued. Kumo Tabular/TabPFN shared
  adapters, approved checkpoints and execution/license setup remain unverified.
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
