# Original-source acquisition and evidence receipts

Status: seventeen tiny mocked source-acquisition contracts pass (118 small cases
across the tool; Linux lifecycle cases run in allocated CPU validation). Allocated Studio CPU job 4627 completed official anonymous
Credit Fraud version-3 acquisition and validated all 284,807 original CSV rows.
The reviewed CSV fingerprint is now pinned in the canonical source lock. No
Credit Fraud model benchmark has run. Acquisition and license evidence permit
only the documented research and aggregate-results publication scope below.
A HEAD404 or a GET404 on the wrong `/creditcardfraud/3` route does not establish
an authentication requirement.

Run `python -m tfm_toolkit.tools.evaluation.label_error_detection.fetch_sources`
inside an **allocated remote Linux Slurm job**, with explicit `--cpus` equal to
`SLURM_CPUS_PER_TASK` (1–13). It refuses the Mac and submission-shell execution
without `SLURM_JOB_ID`, `SLURMD_NODENAME`, and `SLURM_JOB_NODELIST`. The
worker variables distinguish a worker job from a submission-host `salloc`
shell; do not fabricate them to get past the guard. Every actual download, prepared-file copy, source-row
scan, and Dry Bean extraction checks that context. Run one dataset per command;
the lead must coordinate jobs with the existing one-outstanding-job limit.
Use a worker-accessible checkout/output location and an explicit time/memory
limit in the existing approved job-submission workflow.

For example, these are commands to put **inside** an allocated two-CPU job,
not commands to run directly on the Mac or submission host:

```sh
python -m tfm_toolkit.tools.evaluation.label_error_detection.fetch_sources \
  --dataset mushrooms --cpus 2 --output-root /studio/USER/label-error/sources-v1
python -m tfm_toolkit.tools.evaluation.label_error_detection.fetch_sources \
  --dataset dry_bean --cpus 2 --output-root /studio/USER/label-error/sources-v1
```

Availability of `SLURMD_NODENAME` and `SLURM_JOB_NODELIST` in the managed Studio
worker environment has not yet been observed. Verify them on the actual
allocated worker before acquisition; a missing variable is an explicit setup
blocker, not permission to weaken or spoof the worker guard.

Use a remote environment with toolkit dependencies and `openpyxl` for the Dry
Bean workbook. An acquisition-only job needs no model/provider packages or GPU
inference. A short CPU job with two CPUs, 8 GiB memory, and a 20-minute limit is
a concrete starting request; failures and insufficient resources must remain
visible instead of triggering local fallback. This module does not submit jobs.

## Fixed sources and full-source record counts

Only the endpoints below are accepted by the public acquisition function.
There is no arbitrary URL, mirror fallback, cookie jar, token handling, login,
or automated terms acceptance. Generic downloads retain their same-authority
HTTPS rule. The explicit Credit Fraud option below has one narrow, separately
validated official Kaggle-to-GCS redirect exception. Partial HTTP responses and
bounded-size violations fail closed.

| Dataset | Exact original URL / member | Full source records |
| --- | --- | ---: |
| Adult train | `https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data` | 32,561 |
| Adult test | `https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test` | 16,281 |
| Mushrooms | `https://archive.ics.uci.edu/ml/machine-learning-databases/mushroom/agaricus-lepiota.data` | 8,124 |
| Car Evaluation | `https://archive.ics.uci.edu/ml/machine-learning-databases/car/car.data` | 1,728 |
| Dry Bean | `https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip`, exact member `DryBeanDataset/Dry_Bean_Dataset.xlsx` | 13,611 |
| COMPAS fairml | `https://raw.githubusercontent.com/adebayoj/fairml/bb04b103ddb442925ca25fc79b271ea1d53bfed1/doc/example_notebooks/propublica_data_for_fairml.csv` | 6,172 |
| Credit Fraud | Explicit `--official-credit`: `https://www.kaggle.com/api/v1/datasets/download/mlg-ulb/creditcardfraud?datasetVersionNumber=3`; or unapproved prepared `creditcard.csv` | 284,807 |

Count sources are [UCI Adult names](https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.names),
[UCI Mushroom](https://archive.ics.uci.edu/dataset/73/mushroom),
[UCI Car](https://archive.ics.uci.edu/dataset/19/car+evaluation),
[UCI Dry Bean](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset),
the exact fairml artifact above, and the
[official Kaggle metadata description](https://www.kaggle.com/api/v1/datasets/view/mlg-ulb/creditcardfraud).
Full-source counts are checked, along with exact field counts/original header
schema. Adult acquisition retains all official test records; the later loader
records its explicit upstream/official header policy. Upstream reconstruction
omits one test record and therefore reports 16,280 retained test rows.

`dataset_sources.lock.json` is a required packaged JSON resource; missing or
malformed resources fail closed. The four established UCI entries may not
silently disappear. When it has an entry, acquisition requires
its exact original-file SHA256 map and full-source record counts. Explicit
`expected_hashes` / `--expected-receipt` must agree with that canonical entry;
they cannot override it. A changed publisher file fails instead of silently
creating a newly approved revision. Tiny tests explicitly substitute an empty
lock registry; production never disables a lock because row counts differ.
The lead owns this lock separately; this module does not modify it. Current
canonical entries cover original Car, Mushrooms, Dry Bean, Adult and Credit
Fraud bytes from recorded allocated jobs. Credit Fraud's first official retrieval
was reviewed and pinned after job 4627; its original first-acquisition receipt
correctly records that no canonical CSV lock was available at acquisition time.

The COMPAS file is pinned additionally to SHA256
`efc28b32b72462af9a07236bfe04b2a9ac07971fad35f87704b2b92bbfe6cf06`.
It is the 12-column processed fairml artifact, not another raw COMPAS variant.
The UCI URLs are public originals but not immutable revision addresses; the
first receipt freezes the actual acquired bytes. Do not equate a matching
filename/schema/record count with byte identity to a previously reviewed run.

Dry Bean keeps the original archive filename and extracts only the exact
expected XLSX member under its original basename. Other ZIP members are never
extracted, even if they contain traversal paths. The archive and extracted
file have separate recorded digests. Download, archive, and extracted member
sizes are bounded. No bulk archives are processed on the control Mac.

## Receipt semantics and reuse

Each command creates a new `OUTPUT_ROOT/DATASET/` containing original files,
`receipt.json`, and (for UCI) `publisher-terms.html`. Existing dataset directories
are refused. Acquisition stages files and publishes a final directory only
when validation succeeds. The module never overwrites a prior receipt. Treat
that directory as immutable; evaluators must verify file hashes again before
using it. The receipt distinguishes:

- **Observed facts:** original-file `source_sha256`, byte counts, parsed record
  counts, retrieval and resolved URLs, response metadata, acquisition UTC time,
  job ID, allocated CPUs, and host. Hashes identify content; they do not grant
  rights or alone prove published origin.
- **Source authority:** official UCI HTTPS retrieval, exact pinned fairml
  artifact/hash, or an unverified user-prepared Kaggle claim. These statuses
  are separate from permission.
- **Terms evidence:** for UCI, the official dataset page is downloaded and
  must expose its CC BY 4.0 license link. The page's bytes/hash are retained.
  `permitted_use="research_benchmark"`, `provenance_urls`, and `terms_evidence`
  are emitted only for these sources, based on that observed publisher grant;
  attribution and identification of changes remain required. If the page
  changes or does not expose the statement, acquisition fails instead of
  silently approving the source. The optional official Credit Fraud path uses
  its exact publisher metadata/license identity and restricts publication to
  aggregate research-benchmark results, as described below.
- **Pending claims:** neither a full benchmark nor its performance criterion
  is established by downloading a dataset. Row counts alone cannot approve
  a tiny fixture, arbitrary supplied artifact, or intended-use mode.

For a later acquisition requiring identical bytes, pass the previous receipt:

```sh
python -m tfm_toolkit.tools.evaluation.label_error_detection.fetch_sources \
  --dataset mushrooms --cpus 2 --output-root /studio/USER/label-error/replay-v1 \
  --expected-receipt /studio/USER/label-error/sources-v1/mushrooms/receipt.json
```

Every required source filename must match the receipt's exact digest. Changed
upstream bytes fail. Keep old receipts, and review a deliberate source revision
as a new acquisition rather than modifying the old receipt in place. A source
receipt can support the later run manifest; the complete benchmark still needs
frozen split/fold hashes, source-ID alignment, all noise/rate/repetition cells,
backend results, and measured success gates.

## Explicit official Credit Fraud acquisition

The default remains the user-prepared path; it does not acquire or approve an
arbitrary file. Anonymous official acquisition requires explicit opt-in:

```sh
python -m tfm_toolkit.tools.evaluation.label_error_detection.fetch_sources \
  --dataset credit_fraud --cpus 2 --output-root /studio/USER/label-error/sources-v1 \
  --official-credit
```

This command may run only inside the allocated worker guard. It does not
import Kaggle SDKs, read account/credential files, set tokens, authenticate, or
accept clickwrap. Its separate opener disables environment proxies, auth,
cookies, and automatic redirects. Publisher metadata is retrieved unchanged
from `https://www.kaggle.com/api/v1/datasets/view/mlg-ulb/creditcardfraud` and
saved as `publisher-metadata.json`, with its byte SHA recorded. It must declare:

- `ownerRef="mlg-ulb"`, `ref="mlg-ulb/creditcardfraud"`;
- `currentVersionNumber=3` and a version-3 entry whose status is `Ready`;
- `totalBytes=150828752`;
- `licenseName="Database: Open Database, Contents: Database Contents"` exactly.

Only the exact versioned API URL in the table is used. Its response must be
HTTP302 to HTTPS `storage.googleapis.com` (default port or explicit 443), path
`/kaggle-data-sets/310/23498/bundle/archive.zip`, without userinfo or fragments.
Any other host/path/port/scheme fails before requesting that target. The object
must return HTTP200 without another redirect. The publisher-issued signed
query is used only transiently for this retrieval; receipt URLs and errors
omit it. Do not print signed URLs in job logs.

The ZIP is streamed with a 128 MiB cap and retained under its original object
basename `archive.zip`. Only the single exact root member `creditcard.csv` is
extracted. Both declared and extracted CSV sizes must be **150,828,752 bytes**;
exact schema and **284,807** records are then checked. Duplicate root entries,
encryption, wrong-sized members, and traversal-only member names fail. Other
members are not extracted. Receipt `source_sha256` identifies the CSV;
`archive_sha256` and `publisher_metadata_sha256` retain the other original
artifacts separately. Size/count checks are not a substitute for the digest.

After all checks, this official anonymous source and observed declared license
may produce `permitted_use="research_benchmark"`, verified provenance URLs and
terms evidence referencing [ODbL1.0](https://opendatacommons.org/licenses/odbl/1-0/)
and [DbCL1.0](https://opendatacommons.org/licenses/dbcl/1-0/). Retain attribution to
ULB/Worldline and the official version-3 source. The permitted publication scope
is **aggregate results only**: no raw dataset, corrupted raw rows, or per-row
records are redistributed. The receipt states whether a repository canonical
CSV lock was available at acquisition time. Job 4627 verified full-source
retrieval: `creditcard.csv` has 150,828,752 bytes and 284,807 records, with canonical
SHA256 `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`.
The archive SHA256 is
`a0360ce715992212e9ac72d8ccdca97f4be87dc1fdf2bed011358f7ab409a28a`.
These observed fingerprints identify the reviewed official retrieval; they are
not publisher-supplied checksums. No Credit Fraud model benchmark is established
by this acquisition receipt.

## Prepared Credit Fraud files remain unapproved

If the account holder has already lawfully obtained the official version-3
file, this alternative copies and inspects it only inside the allocated job:

```sh
python -m tfm_toolkit.tools.evaluation.label_error_detection.fetch_sources \
  --dataset credit_fraud --cpus 2 --output-root /studio/USER/label-error/sources-v1 \
  --prepared-credit /approved/user-prepared/creditcard.csv
```

The two Credit Fraud options are mutually exclusive. Prepared receipts record
only a source **claim**, not proof of official retrieval or version identity.
Origin and permission remain pending, even if schema, counts or a caller's
expected hash match. Approval fields are absent; a prepared copy is never
silently promoted by the official acquisition option. Canonical-lock checking,
when available, still applies and does not itself approve a prepared file.
No synthetic or similarly named mirror replaces the official data.

## COMPAS permission remains unresolved

COMPAS acquisition proves exact bytes from pinned fairml, not separate rights
to the underlying third-party data. Fairml's software MIT license is not used
as a data-rights grant. This receipt likewise omits the approval fields and
records the separate data-rights decision as pending. Preserve the acquisition
receipt; attach genuine rights evidence through a separately reviewed run
manifest if resolved. Do not edit an observed receipt into fabricated approval.

The benchmark's full-coverage gate should require explicit
`permitted_use="research_benchmark"`, `provenance_urls`, `terms_evidence`, and
matching `source_sha256` in its reviewed source manifest. The unresolved
COMPAS and prepared-Kaggle receipts intentionally cannot satisfy that gate by themselves.
