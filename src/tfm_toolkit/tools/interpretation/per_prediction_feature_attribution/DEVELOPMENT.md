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
- Focused checks: 9 core contracts, 8 backend stub contracts, 5 real pinned-SHAP
  contracts and 4 evaluation contracts passed. The one-query synthetic audit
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
- Job **4545**, request `2aadc17d70534dd7971f9711f3119c17`: last observed
  **PENDING**, waiting for capacity in the protected Studio queue. This is the
  sole outstanding submission from this chat. Do not resubmit while it exists.
  It uses source commit `b6ca87c041a35ac7b360c4cec02baf9d4df8ab5c`, one GPU,
  managed CPU profile, immutable `ts-eval-runtime:v1`, and `timeout 900`.
  Changes after that commit still require remote integration verification.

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

1. Monitor 4545 to termination, retain logs/results and diagnose any failure.
   Get a concrete live Causilo explanation and singleton/batch parity evidence.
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
