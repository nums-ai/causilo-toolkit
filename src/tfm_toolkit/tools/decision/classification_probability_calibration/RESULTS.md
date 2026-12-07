# Calibration validation record

Status: **Full Success Criterion unverified.** No model quality delta has been
measured. Contract tests and the queued pilot are intermediate milestones.

## Implementation

- Draft: https://github.com/nums-ai/tfm-toolkit/pull/7
- Branch: `codex/classification-probability-calibration-tool`
- Backbone: `7298e17a1b3a0b32458431c3c008e7572b51177f`
- Source-verification implementation: `8ddf8fd`; prepared-callback compatibility is included in the current PR head.
- Shared Predictor and backend adapters were not changed. No merge performed.
- Source specification: https://app.notion.com/p/42f90e8b99738147872ac66a19c1ab05

## Checked evidence

`python -m unittest discover -s tests`: **67 passed**.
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

| Job | Lease | Observed result |
| --- | --- | --- |
| 4535 | `9b76a84d7a2045ad8dace4bc817e87df` | Failed `1:0` after 16 seconds, before model evidence; host-local checkout assumption. |
| 4541 | `72f4e3d5b71345f1957ee0308d206d78` | Failed `1:0` after 16 seconds; retained log proves shared UID path is inaccessible in managed common-batch VM. |
| 4551 | `47e3453879584667b78f97566fc45464` | **Pending / JobHeldUser**, latest observed state. One outstanding job from this chat. |

Direct `sbatch` is rejected by current Studio policy. The actual supported path
is `source /opt/gpu-studio/use.sh` followed by `studio submit`. Before each
submission, `squeue --me` was checked. No unrelated job was changed or released.

Job 4541 retained output:

```text
host=vmnode-0fll2kiu4ipv job=4541 result=/results/output
/proc/self/fd/3: line 10: cd: /data/research/studio/runs/1003/tfm-calibration: Permission denied
```

Retained results on node-05 are under
`/data/research/studio/runs/1003/<lease>/results/output/`.
These are private runtime artifacts, not distributed benchmark data.

Job 4551 is self-contained and uses the approved read-only
`beyondarena-inputs:v1` input at `/inputs/beyondarena`. Dry-run verified asset
manifest SHA256
`0567d163fdc27061924126ab94e3ca2ae6c90abe2cca78bdf01ae1278db47a91`.
It requests one GPU, three CPU threads and a 15-minute runtime limit; managed
placement can allocate more CPUs under the account policy. It fetches toolkit
commit `cff4c5bb289b7575669393ddcf422782e1662b94`, installs Causilo 1.5.1 and
the pinned calibration dependencies, verifies published source receipts, then
captures the complete official `churn/r0f0` test partition. The planned model
mode is local `light`, one estimator, seed 19, KV cache disabled; checkpoint
revision is `4ca2275bae85014a19422e8c18fcf8f24c5c14e1`. Fit and calibration
remain disjoint; nested budgets are 128, 512 and the full 25% IID pool. Package
versions, checkpoint hash, device, job ID, arrays, plans and metrics will be
retained if the job executes successfully.

## Remaining evidence and next actions

The context-selection owner is implementing additive `Causilo.prepare_proba`, returning a class-aligned DataFrame callback. The calibration wrapper accepts that callback directly; this contract fixture is not yet executed model support.

1. Monitor job 4551 to a terminal state. Do not submit a second outstanding
   Studio job from this chat. Recover its retained log and predictions, diagnose
   any failure, and safely retry only after the old job is terminal.
2. Replay the saved pilot probabilities with the latest implementation; report
   raw and every baseline, observed deltas and label efficiency. Keep pilot
   status explicit. Its old manually stratified pool is not evidence of a
   completed canonical full-inventory capture.
3. Exercise full-source capture against actual published assets and pinned
   metadata. Then use the documented NUMS Pool route for long sweeps with
   explicit CPU/memory bounds, preserving all other workloads.
4. Resolve shared probability-provider ownership with the source/context chat;
   implement and execute pinned Kumo Tabular and TabPFN workflows. Source review
   is not executed backend support. Respect actual model/execution/output terms.
5. Attempt all 98 datasets / 1,446 splits for each applicable implementation,
   preserve every exclusion/failure, and evaluate 128/512/full regimes on paired
   cohorts. Verify the exact complete Notion criterion before claiming success.

The persistent Goal remains active. Neither pending scheduling nor this record
changes the success definition.
