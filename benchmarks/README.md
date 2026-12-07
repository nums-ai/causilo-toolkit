# Feature benchmarks

Define one primary claim for each benchmark. The benchmark demonstrates when a
user should adopt a feature and which trade-offs they can expect. A contract
test is sufficient evidence for interface and correctness claims, such as
class-order parity or deterministic replay.

## Design a comparison

| Field | What to record |
| --- | --- |
| Claim | User workflow, TFM mechanism, and expected benefit |
| Practical baseline | The model's default route, an established tool, or the direct implementation users would reasonably choose |
| Mechanism control | The same model without the proposed context policy, reuse, or other technique, where feasible |
| Workload | Dataset and revision, split or manifest, context and query sizes, seeds, and invocation pattern |
| Decision rule | Primary metric, target delta, and guardrails for quality, cost, or coverage |
| Reproduction | Command, Git revision, model and dependency versions, and hardware or hosted execution mode |
| Results | Paired per-backend metrics, variability, failures, and unsupported cases |

Compare within a backend using the same model version, task inputs, split, and
execution mode. Match relevant budgets or show how the result changes across
budgets. When substituting a hosted backend, include request time in user-facing
latency and record request counts. Break out setup and repeated inference if
reuse is part of the claim.

Start with a small reproducible case for development and CI. Use the full
declared evaluation when reporting adoption results. Record measured results
and thresholds separately. Include a **Sources and use** section in the
benchmark README. Cite the papers and implementations that informed the
feature, and record terms for incorporated assets and benchmark inputs and
outputs. See the [feature licensing guide](../docs/licensing.md).

## Example design for per-query context selection

- **Claim** — Selecting labeled rows for each query lets the TFM use a smaller
  context budget while preserving predictive quality.
- **Practical baseline** — The same backend's usual global context. Compare
  candidate selection with a static selection at the same row budget and a
  tuned nearest-neighbor selector.
- **Workload** — Held-out tabular tasks, with context rows drawn only from
  training data. Predeclare row budgets and query batch sizes.
- **Metrics** — Test loss and end-to-end p95, including retrieval and context
  assembly. For example, a proposed gate could require p95 to be at least 30%
  lower than global context with at most 1% higher test loss, plus lower loss
  than the best matched-size selector. Report the table sizes and backend modes
  where the gate holds.

Store each runnable comparison under
`benchmarks/<group>/<feature>/` with its execution instructions. Use the same
feature name in its [example](../examples/) and PR.
