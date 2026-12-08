# Regression intervals implementation state

This is development work for Notion #12. The complete target in README.md is
unchanged and unverified. Do not mark the tool recommended or the task complete
from fixture parity or the Concrete pilot.

Current execution blocker: source-audit request
`20ed6208dfdd470d961489c20c7148e8` remains STAGING/UNKNOWN with no confirmed job.
Its plan hash is `1acf25acaa154e13643ab4fa244c6024f6f600a9a4c5c34a70fdb42b7cac513c`.
Both public status paths agree. An exact same-ID retry did not resolve it.
The broker permits only status before native binding; public cancel cannot
terminalize/fence the intent. Operator reconciliation is required. Keep this
as the sole outstanding Studio request; do not create a fresh request, infer
absence from an empty queue, or change the frozen submission checkout at
`/home/dooho/research/tfm-regression-intervals-tool/checkout-staged` (2610040)
while it is unresolved. New local code is ahead of that source. User assistance
has been requested; no operator resolution is yet confirmed.

- Branch: `codex/regression-prediction-intervals-tool`, starting from backbone
  `7298e17a1b3a0b32458431c3c008e7572b51177f`.
- Draft review: https://github.com/nums-ai/tfm-toolkit/pull/6, targeting the
  backbone branch. Do not merge it or PR #3 as part of this work.
- Implemented: point conformal, native CQR, frozen scale and one-inference
  native-width CQR; exact finite rank; input/error contracts; calibration
  partition policies; pinned inventory; MAPIE parity; independently validated
  asymmetric arms; fixed curves/matched-width diagnostics; train-defined
  slices; dataset-equal descriptive cohort aggregation; strict row provenance.
- Validation: 93 fixture contracts have passed across incremental checks with
  MAPIE1.6.0, including capture-to-CSV strict replay for grouped and temporal
  fixtures. The last complete discovery was92 tests; the additional resolved
  configuration test and changed capture paths passed targeted checks afterward.
  Reserve the final complete-suite recheck for approved remote CPU. Installed
  wheel/example were checked during development; recheck packaging after changes.
- Measured evidence: `results/pilot-4528.json`. Causilo/H100 concrete r0f0 only;
  point coverage93.90%, CQR92.15%; exact MAPIE parity and **0% improvement**.
  Unscaled point p95 overhead2.34%. No scaled-route serving claim.
- Subsequent Studio attempts:4537 failed because isolated asset workers do not
  share submission-host `/home`; retained logs identify that exact error.
  Retry4548 also terminated FAILED with the same missing-home error. Both are
  terminal, not running. The replacement uses committed NUMS staging from this
  tool’s benchmarks/nums.yaml; verify the new request handle before submitting
  anything else. Never duplicate a pending job due to an observation timeout.
- Studio4606 completed at e564d1a12c4199b112ccd2ae6926870fc9a7e6fd, request
  b8ade34f6c814fb4a45e3c45cc266c3a. All18 Concrete splits passed strict replay,
  including source receipts, official row order and calibration reconstruction.
  Point matches MAPIE exactly on18/18; symmetric CQR matches on16/18 and rejects
  empty intervals on2/18. Default asymmetric MAPIE remains valid on18/18.
  Native-scaled CQR coverage91.13%, score0.66531, width0.46550; the asymmetric
  baseline has91.37%,0.67412,0.48266. These are nominal descriptive aggregates,
  not matched-coverage gains. Several native-route p95 overheads exceed10%.
  This cohort does not establish adoption. All earlier Causilo jobs are terminal.
  Actual isolated runtime is Torch2.15.0/Causilo1.5.1 on H10080GB;24 worker
  contracts passed. Runtime114.04s; peak sampled group RSS3.28GB, budget24GiB.
- Inventory:44 datasets/554 splits.98 IID splits fail the fixed20%/50-row rule;
  retain all as explicit exclusions.39 splits have group-time constraints.
- Full assets are versioned and ready, but use committed source at `/workspace`
  and immutable inputs at `/inputs`; do not assume submission-host home paths.
- Kumo and TabPFN tool-owned capture adapters are integrated. Studio CPU4619
  completed at b5b41e6, request9b3789990e2b4641a90479805694ccec: both actual
  SDK imports and31 contracts passed in42.83s, peak sampled group RSS771MB,
  budget4GiB/120s. Source35a8664 adds the declared LightGBM4.6 dependency missing
  from the base image before TabPFN model use. Do not confuse import with fit.
  Kumo GPU4622/requestc327820c30624a908768bec6ed28a583 completed exit0;
  checked result: `results/kumo-4622.json`, one Concrete split, strict replay,
  exact point/CQR MAPIE parity and all nine observed p95 cells within10%.
  Native-scaled CQR improves nominal score0.24%/width4.03%, below target;
  the same-backend CQR grid does not bracket90%, so no matched-width win.
  TabPFN CPU4623/requestd359c01a937e4f34bb63104a4e4ff231 completed exit0
  with LightGBM4.6,31 contracts,31.48s/773MB peak sampled RSS. TabPFN GPU4624,
  requestd2177c5857bd4c29be41929662da25f0, source5124523, failed and is terminal.
  `results/tabpfn-failed-4624.json` preserves the exact error: resolving the HF
  snapshot symlink loses the safetensors suffix and selects torch.load. The
  fix materializes a real named hardlink to the same verified bytes, preserving
  safe format detection. No weights_only bypass or checkpoint change.
  Fixed-source retry4629/requestd65ec3f661bf4b869fe89fd82bec8898 completed
  and passed strict replay at e2ad59c. `results/tabpfn-4629.json` is the separate
  external reference: point/CQR exactly match MAPIE, CQR coverage90.12%, score
  0.64274,width0.43113. Native-scaled CQR gains only0.00068% nominal score and
  0.0756% nominal width; matched CQR grid does not bracket90%. One of nine old
  timing cells exceeds10% (scaled CQR/batch128:+13.26%). No5% adoption evidence.
  User confirmed TabPFN professional, permitted noncommercial research use.
- Dataset terms audit: three earlier flags have affirmative underlying grants
  (diamonds MIT, ASlib GPLv3, ChEMBL-derived QSAR CC-BY-SA3.0 with attribution
  and transformation provenance still needed). Ten inspected permission-basis
  gaps remain, plus original5Gchallenge/source authority. Three competition
  purpose restrictions and original5Gaccess/sharing conditions were observed;
  applicable existing permissions/exceptions remain unverified. Other pending
  cases are missing evidence, not observed bans. A public ZIP or HF mirror's
  license metadata alone does not establish the published asset's authority.
- Full-source/calibration CPU preflight4631/request8803fe6e2d8243c784d7495e3be72746
  failed before loading source payloads: fourteen already-verified UCI records
  lacked descriptive basis text, despite present CC-BY4.0 terms/primary links.
  The fixed ledger and a committed-ledger test preserve the same33/11 decisions.
  Retry20ed6208... is unconfirmed as described above; no full-source eligibility
  result is claimed. The audit predeclares all554 entries and considers only
  the33 inspected research-basis cases;
  eleven permission/access evidence cases remain explicit. The generalized
  capture derives group/time policy from the pinned inventory and saves proofs.
- Fixed999-level nested native bands are implemented in `nested.py` with11
  fixtures and optional saved-output replay (eight further fixtures). Live
  capture/coherence integration and seven live-callback fixtures are implemented.
  Real backend family coherence,
  real serving cost and any efficiency gain remain unverified. No claim follows.
- The three tool-owned backend adapters' optional quantile callbacks
  now expose requested levels for future grid/pair coherence audits. Fake SDK
  contracts are not real-model family verification. Robust serving protocol v2
  includes all four existing benchmark routes and12 batch/route cells, with
  total interval/point and incremental interval/native costs and block uncertainty.
  Native-scaled point makes two model calls; do not conceal that extra cost.
  Predictions and ready metadata are persisted before timing starts; incomplete
  or failed timing cannot erase valid captures or establish a latency pass.
- Expanded input controls now share a reproducible200k caller context and
  target-free proper-train UTC datetime preparation. Full proper-pool scaling
  stays unchanged, context hashes are independently replayed, and raw clocks
  remain split proofs. These changes are fixture-verified, not new GPU evidence.
  Grid and serving profiles are committed for each provider; do not submit them
  while the unconfirmed source audit remains outstanding.

Remaining: full-source preflight, approved full-data capture, all available
backend/route arms, source-receipt and row audits, proper independent-unit slice
support, dataset-level paired uncertainty with within-dataset groups/blocks,
strongest qualifying matched-coverage comparator selection, memory/calibration
and end-to-end p95 measurements, and checked>=5% score AND width improvements.
Preserve failures, exclusions and inconclusive results. A passing pilot is not
completion.
