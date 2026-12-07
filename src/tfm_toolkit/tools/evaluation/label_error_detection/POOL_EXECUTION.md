# Pool execution runbook

Status: the metadata-only probe is implemented; the matrix runner described
below is planned. Request `09e518577b4f41e5a5a5d8ca1e89b77e`, job `3324`, was
submitted from `d244541b2634315c1c0672452c9c2d705ba542ef` and was last observed
pending, waiting for the user turn under round-robin scheduling. The lead owns
current job status. No successful Pool runtime, model execution or dataset
processing is established by submission or preview readiness.

## Probe and acceptance boundary

[nums.pool-probe.yaml](nums.pool-probe.yaml) selects registered environment
`tabular-eval-runtime:v1` and runs [pool_probe.py](pool_probe.py). The probe reads
allowlisted worker metadata, package versions without importing providers,
cgroup/affinity information and bounded `nvidia-smi` metadata; it writes
`pool-probe.json` to the actual persistent `RESULT_DIR`. It performs no model
or dataset work. Its application limits are two CPUs, 2 GiB address space,
30 CPU seconds and 120 wall seconds. Its workspace declaration is 8 GiB.

The checked Pool request reserves a whole node: eight GPUs, 108 CPUs and
1,738 GiB RAM. Application limits do not reduce that allocation or prove scheduler
enforcement. Retain the authoritative preview and scheduler receipt, then compare
them with the actual probe output. A registered image name alone does not prove
its executable, mounts, dependencies or GPU access work on Pool.

Current [_execution.py](_execution.py) accepts at most 13 application CPUs and
only zero/one GPU in its documented NUMS node branch. It rejects an observed
eight-GPU Pool context. Do not spoof reserved variables or treat Studio's
stripped environment as Pool evidence. After the probe completes, implement a
separate, tested Pool context using its observed fields, with allocation and
application bounds recorded separately. Do not simply broaden Studio checks.

## Planned matrix runner

1. Freeze an execution manifest for the five approved original sources (Adult,
   Mushrooms, Dry Bean, Car Evaluation and official Credit Fraud), four exact
   AQuA mechanisms, two rates, three seeds and Causilo/Kumo: **240 cells**.
   Every source requires its canonical hashes and matching permission receipt.
   This is a subset of the **432-cell** six-source, three-backend protocol.
   Preserve the full protocol and explicit missing cells; COMPAS permission,
   TabPFN access/results and the independent human audit remain unresolved.
2. Prepare verified environments once per allocation: separate pinned reference
   and model environments, the toolkit wheel, pinned AQuA checkout, canonical
   source files and provider checkpoints. Record package freezes and hashes
   before cells start. Reuse immutable inputs and compatible environments;
   avoid the per-invocation installs, source fetches and clones in
   [studio_pilot.py](studio_pilot.py). Kumo still requires verified checkpoint
   bytes and offline mode before provider import. Reuse of an image must be
   checked against its actual runtime inventory.
3. Start with bounded sequential cell subprocesses and one explicitly visible
   application GPU. Adapters currently accept `cuda:0`; using all eight GPUs
   concurrently requires isolated per-process GPU visibility and accounting
   for combined CPU/RAM use. A whole-node grant is not evidence that eight
   simultaneous reference or Credit stages fit.
4. Assign each artifact an immutable key including source revision, mechanism,
   rate, seed and backend where applicable. Share exact noise/reference inputs
   between backends only after row, observed-label, recipe and checkpoint
   verification. Current dataset-only pilot cell/reference paths cannot safely
   hold a matrix. Keep one writer per cell: `run_cell._write` uses a shared
   `.tmp` name and replaces its destination. Use unique retry directories and
   publish completed artifacts without overwriting retained evidence.
5. Give each setup, noise, reference, OOF and correction stage explicit wall,
   CPU and memory bounds and process-group cleanup. The pilot's 890-second
   overall deadline, 180-second instance stage and 700-second SimiFeat stage
   are not established full-matrix limits. Record stage failures/timeouts/OOMs,
   retain completed caches and continue independent cells. Missing comparators
   or cold timing leave a partial cell; failed references cannot silently be
   omitted. Optional channel experiments must not determine v0 cell success.
6. Persist source/config/seed/split identity, model revision, device, actual
   worker context, request-to-job mapping, scheduler receipt and environment
   hashes. Write setup/failure receipts even when no result is produced.
   Original OOF provenance and preparation timing belong to the inference run;
   CPU replay records evaluation provenance separately and cannot manufacture
   lost cold timing or infer missing caches. Keep the existing cache integrity
   and identity checks in [run_cell.py](run_cell.py).

## Credit scale and private output bounds

Credit has 284,807 original rows; the upstream 85% training partition has
242,085 rows. A half-training similarity matrix is approximately
`(242085 / 2)^2 * 4 = 58.6e9` bytes, or about **58 GB / 54.6 GiB**, for one
float32 matrix alone. This is an approximate quadratic scaling calculation,
**not measured SimiFeat memory**. Multiple intermediates, feature/model storage
and device placement can raise the peak. Measure exact reference execution in
its own bounded stage; extra node GPUs do not automatically shard this matrix.
Kumo currently sends the full fold context and query to one GPU forward call;
full-Credit capacity and runtime remain unverified. Do not silently truncate,
subsample, change execution modes or substitute a proxy to make a cell pass.

Set explicit private scratch and persistent-output budgets before submission,
including source copies, OOF JSON, noise/reference artifacts, trained checkpoints,
logs and temporary files. JSON conversion/serialization makes additional memory
copies. Retain a hash/size inventory and check free space between stages; the
probe's 8 GiB workspace is not a matrix storage estimate. Clean scratch only
after required persistent artifacts are verified. Source data, original labels,
row identities and per-row rankings/caches remain private; official Credit
publication is aggregate results only, with required attribution. Never expose
private result mounts as public artifacts.

A successful probe establishes worker observations only. Completed subset cells
establish their measured results only. Preserve negative and ceiling results,
missing coverage, downstream guards and the unchanged full Success Criterion;
neither Pool execution nor a five-source sweep certifies adoption or real-error
claims.


## Implemented stage supervision

[_bounded_process.py](_bounded_process.py) provides `run_bounded` for the planned
matrix coordinator. The caller still verifies actual allocated-worker authority
before invoking it. The helper sets child CPU affinity within the observed parent
set, caps retained logs, watches sampled aggregate descendant RSS, owns the child
process group and writes exclusive private receipts without overwriting retries.
It restores the child's original signal mask and keeps the original leader
unreaped while cleaning its group, avoiding reused-PID ownership. Threaded callers
route cancellation through `cancel_event`; they install no global signal handlers.

A receipt's `exit_code` describes the requested command and is null for a failed
launch; `supervisor_child_exit_code` retains the bootstrap outcome separately.
Callers must require a complete JSON receipt, successful stage status and
`cleanup_complete=true` before continuing. A receipt path existing is not proof
of completion. Failed cleanup requires stopping the allocation, not starting more
stages beside potentially live children. Commands must not daemonize or escape
supervision; credentials do not belong in argv or logs. No environment values are
serialized by the helper.

RSS sampling is a watchdog, **not a kernel-hard memory limit**: it can miss spikes
or escaping processes, double-counts shared pages and excludes GPU memory. Keep
the authoritative allocation as the outer hard bound. This helper does not make
an unverified eight-GPU worker context acceptable and does not implement the
matrix coordinator or certify benchmark coverage.

CPU job4638 exposed an exit-reporting mismatch for missing executables. Corrected
source `b41ce05` passed all17 stdlib supervisor contracts in allocated CPU job4639
(two CPUs/4 GiB/19s, no models or datasets). The local full suite has118 cases:
107 passed and11 Linux lifecycle cases skipped; those11 ran successfully inside
the17-case Linux suite. Source/test hashes match the retained job receipt. The
failed first receipt remains retained. This is process correctness evidence,
separate from Pool runtime observations and detector adoption evidence.
