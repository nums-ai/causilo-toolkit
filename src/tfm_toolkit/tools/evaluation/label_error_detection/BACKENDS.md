# Pinned local probability estimators

Status: implemented with mocked contracts and bounded GPU evidence (see the tool
README). Causilo's Car pilot was negative (17/20 versus 20/20 matched Cleanlab);
Mushrooms reached the shared 70/70 ceiling, and Adult class-dependent job 4621
found 198/200 versus 199/200 with verified native cold timing. Historical recovered Dry Bean
results remain partial; fresh Causilo job4634 completed the same cell with all
comparators and native cold timing (116/116 tied SC, zero yield gain).
Kumo completed the same negative Car pilot on H100 (job 4586):
17/20 candidate versus 20/20 matched Cleanlab, pipeline 5.0144s. TabPFN
execution and all six-dataset adoption results remain unverified. Kumo also
completed seven-class Dry Bean (job4632): candidate and matched Cleanlab each
116/116, AP .9515850 versus .9812965, with all comparator corrections and
verified native cold timing. No review-yield gain was measured. These are
optional provider wrappers for the OOF detector, not substitutes for the shared
label-returning `Predictor` API. No existing adapter or configuration is changed.

```python
from tfm_toolkit.backends.probabilities import (
    CausiloProbabilityEstimator, KumoProbabilityEstimator,
    TabPFNProbabilityEstimator,
)

factory = lambda: CausiloProbabilityEstimator(device="cuda:0", seed=42, n_estimators=1)
# Alternatively, after the provider-specific preparation below:
factory = lambda: KumoProbabilityEstimator(device="cuda:0", seed=42, n_estimators=8)
factory = lambda: TabPFNProbabilityEstimator(
    device="cuda:0", seed=42, n_estimators=8,
    checkpoint_path="/approved/checkpoints/tabpfn-v3.5-20260909.safetensors",
)
```

Every constructor requires `device` (`"cpu"` or `"cuda:0"`), nonnegative integer
`seed`, and positive integer `n_estimators`. Constructors are inert; they do not
import provider packages, download weights, authenticate, or accept terms.
`fit(X, y)` explicitly selects and imports only the chosen provider and checks
its package version. `classes_` contains sorted observed labels.
`predict_proba(X_query)` returns a DataFrame in exact query row order, preserving
the input index (including duplicate indices), with columns aligned to
`classes_`. Provider arrays follow their documented query-order contract;
DataFrame outputs additionally have their positional index checked. Invalid
probability shapes, classes, finite values, range, and row sums fail closed.
Float32 row-sum roundoff up to absolute `1e-6` is accepted without rescaling.
Features must match the context schema exactly; query labels are never accepted.
Call `collect_oof` with a fresh factory for every fold and save its source IDs,
fold IDs, and aligned probabilities once for both candidate and Cleanlab.

## Causilo

Install `causilo==1.5.1` only in the approved execution environment. The adapter
uses `CausiloClassifier(model_version="1.5", device=..., random_state=...,
n_estimators=...)`, followed by `fit` and `predict_proba`. It checks the installed
`MODEL_SOURCES["1.5", "classification"]` against repository
`nums-ai/causilo-1.5`, revision
`4ca2275bae85014a19422e8c18fcf8f24c5c14e1`, before model construction.
Causilo's standard library setup may fetch its checkpoint during explicit fit;
use only an approved setup and model-use mode. The adapter records the asserted
source in `provenance_`; source revision metadata is not a local weight SHA256
verification. See the toolkit license registry entries `causilo-code` and
`causilo-1.5-weights`. Capability/resource coverage requires measured results.

## Kumo Tabular

Pin `structured-data-models==0.3.0`, corresponding to source
`c4e648505c09bbd54768618223b0b8f91b296313` (Python >=3.11, PyTorch >=2.7).
[The pinned constructor](https://github.com/NVIDIA/structured-data-models/blob/c4e648505c09bbd54768618223b0b8f91b296313/sdm/models/kumo/tabular/model.py)
uses HF tag `v1.0.1`; this adapter requires it to resolve to immutable revision
`3c3e10bbdb590ace29e7026847f92db3c603096d`. The selected file is
`small/classifier.pt`, SHA256
`1ff91f484e19021aaf7d9eff6cc07e6d95a60b4aaad473e83e2ab2c3bfd2b617`.
Model code is Apache-2.0 and weights are
[OpenMDW-1.1](https://huggingface.co/nvidia/Kumo-Tabular/blob/3c3e10bbdb590ace29e7026847f92db3c603096d/LICENSE).

Prepare the Hugging Face cache **before execution**. The bounded
`studio_pilot --operation car-kumo` recipe invokes `prepare_kumo` inside the
allocation: it anonymously retrieves only pinned config/small-classifier files,
checks both hashes, and binds the SDM release tag to that immutable revision.
No terms are accepted or credentials accessed. It then starts a fresh model
process in offline mode.
Set `HF_HUB_OFFLINE=1` in the submitting environment **before importing**
Hugging Face or SDM. The adapter never changes global environment settings. Its
fit checks active hub offline mode and the actual `HF_HUB_CACHE` root:

- `models--nvidia--Kumo-Tabular/refs/v1.0.1` must contain the pinned revision.
- `snapshots/<revision>/config.json` must match SHA256
  `de7d618ec4019293e976e37371612ff9b8e71c22336c463a7225b0f130e78318`.
- `snapshots/<revision>/small/classifier.pt` must match the exact SHA256.

A missing or mismatched cache fails before importing SDM or constructing the
model; it never falls back to online retrieval. Merely supplying a weight file
or an operator assertion is insufficient. Use a stable cache while jobs run.

Fit constructs `KumoTabular(task="classification", size="small", device=...)`.
Prediction uses one forward pass with the selected `num_estimators`,
`estimator_batch_size=1`, a seeded device-specific `torch.Generator`, and the
unmodified SDM default recipe in inference mode. Context and query features are
converted together to maintain categorical code identity. The query's target
column contains missing values only, and is removed before prediction; only
observed context labels enter `y_context`. SDM's named probability columns are
checked and explicitly reordered by original class value.
[Official workflow and class-order guidance](https://docs.nvidia.com/sdgm/structured-data-models/quickstart).

The default recipe handles numerical/categorical features, keeps at most 500
features per estimator, and extends the native ten-class head using ECOC.
All six AQuA tables fit the class/feature scope. The 60,000-row pretraining
context is not a hard maximum. Full Credit Fraud context capacity and runtime
must be measured on the selected one-GPU device, not inferred from a smoke.
[Limits](https://docs.nvidia.com/sdgm/structured-data-models/guides/kumo-tabular).

## TabPFN

Pin `tabpfn==10.3.0`, source `9ecf22a1cb397cec94a8c58c69b6412ae5779642`
(Python >=3.10, PyTorch >=2.5). An authorized operator must provide a prepared
local file named `tabpfn-v3.5-20260909.safetensors`, from HF repository
`Prior-Labs/tabpfn_3_5`, revision
`06bf2ba35c80a92a3b9abb436b99cf49e7a0365e`, SHA256
`ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3`.
The adapter checks filename, existence, and bytes before provider import.
It does not download or fabricate this file, accept license terms, set tokens,
or bypass standard provider authentication/license gates. Library gate errors
propagate. Do not treat Hugging Face's public metadata as license acceptance.
Headless account setup uses the standard PriorLabs flow and `TABPFN_TOKEN`;
that preparation belongs to the authorized account holder.
[Access procedure](https://github.com/PriorLabs/TabPFN/tree/9ecf22a1cb397cec94a8c58c69b6412ae5779642#installation--setup).

The adapter fixes `fit_mode="fit_preprocessors"`, `inference_precision=float32`,
`n_preprocessing_jobs=1`, and `ignore_pretraining_limits=False`, passes raw
features, and reads provider `classes_` for probability alignment. It does not
use tuning, finetuning, hosted inference, or automatic multi-GPU selection.
[Classifier API](https://github.com/PriorLabs/TabPFN/blob/9ecf22a1cb397cec94a8c58c69b6412ae5779642/src/tabpfn/classifier.py).

TabPFN-3.5 documents up to 1,000,000 training rows, 20,000 feature columns and
160 classes, with row/feature/memory tradeoffs. CPU defaults reject contexts
above 5,000 rows. All six tables fit declared dimensions; actual resource
coverage remains unverified. Code is Apache-2.0; weights **and outputs** are
subject to separate noncommercial/nonproduction terms. Confirm the intended
research, downstream-model correction, and publication use before execution;
commercial downstream-model improvement requires separate permission.
[Limits and licensing](https://docs.priorlabs.ai/models),
[exact model terms](https://huggingface.co/Prior-Labs/tabpfn_3_5/blob/06bf2ba35c80a92a3b9abb436b99cf49e7a0365e/LICENSE).

For every backend, record package/model revisions, dependency versions, device,
seed, ensemble size, source/split/fold hashes, job ID, and OOF end-to-end time.
`provenance_` supplies checkpoint/package identifiers but does not replace the
benchmark run manifest. No adapter contract test establishes label-error yield,
downstream loss, adjudicated real-error precision, or full dataset coverage.
