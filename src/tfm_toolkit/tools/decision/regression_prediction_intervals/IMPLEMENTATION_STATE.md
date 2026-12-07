# Regression intervals implementation state

This is development work for Notion #12. The complete target in README.md is
unchanged and unverified. Do not mark the tool recommended or the task complete
from fixture parity or the Concrete pilot.

- Branch: `codex/regression-prediction-intervals-tool`, starting from backbone
  `7298e17a1b3a0b32458431c3c008e7572b51177f`.
- Draft review: https://github.com/nums-ai/tfm-toolkit/pull/6, targeting the
  backbone branch. Do not merge it or PR #3 as part of this work.
- Implemented: point conformal, native CQR, frozen scale and one-inference
  native-width CQR; exact finite rank; input/error contracts; calibration
  partition policies; pinned inventory; MAPIE parity; independently validated
  asymmetric arms; fixed curves/matched-width diagnostics; train-defined
  slices; dataset-equal descriptive cohort aggregation; strict row provenance.
- Validation: 31 offline tests pass with MAPIE 1.6.0. Installed wheel/example
  checked during development. Re-run relevant checks after any source changes.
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
  retained prediction/parity/serving evidence is awaiting publication/audit.
  No actual model
  result is claimed for either until a completed job and replay are checked.
  User confirmed TabPFN professional, permitted noncommercial research use.
- Dataset terms audit: three earlier flags have affirmative underlying grants
  (diamonds MIT, ASlib GPLv3, ChEMBL-derived QSAR CC-BY-SA3.0 with attribution
  and transformation provenance still needed). Ten inspected permission-basis
  gaps remain, plus separate5G gated-access provenance. These are missing
  evidence, not observed prohibitions. Do not call all44 approved without basis.

Remaining: completed cohort/model smoke, approved full-data capture, all available
backend/route arms, source-receipt and row audits, proper independent-unit slice
support, dataset-level paired uncertainty with within-dataset groups/blocks,
strongest qualifying matched-coverage comparator selection, memory/calibration
and end-to-end p95 measurements, and checked>=5% score AND width improvements.
Preserve failures, exclusions and inconclusive results. A passing pilot is not
completion.
