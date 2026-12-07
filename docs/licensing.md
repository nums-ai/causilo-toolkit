# Feature licensing

Keep shared license sources in the registry below. Record how a feature uses
them once, in its benchmark README or in its runnable example when it has no
benchmark. Use the same feature name as the implementation.

## Feature record

Add a short **Assets and use** paragraph to the existing feature documentation.
Reference shared registry IDs and list the exact version or revision in the
workload or example. Identify whether each asset is needed at runtime, used
only for evaluation, or included in a release. For hosted inference, identify
the endpoint and which inputs are sent. State which outputs the project plans
to publish, such as aggregate scores, per-row predictions, or generated data.

Record the applicable terms directly for a feature-specific asset, such as a
benchmark dataset, baseline dependency, or copied implementation. Move the
source into the registry when another feature needs it. When a proposed use
needs confirmation, record that use, the question, and its owner locally.
Check intended runs and publication separately, including any redistribution,
production use, or training from outputs in scope. A registry reference only
identifies the source of terms.

For example, an attribution benchmark could record the following:

> **Assets and use** — Runtime uses `tabpfn-code` and the user-provided
> `tabpfn-3.5-weights` on a local backend. Evaluation uses SHAP as a
> benchmark-only dependency (link its pinned license) and the named datasets
> in the workload (link their terms). Proposed publication includes only
> aggregate attribution errors and timing. Confirm that use before publication.

Keep provider packages and model setup in the relevant backend integration.
Use its optional installation path and explicit model selection. Ordinary CI
can use local fixtures or stubs. Review changes to a feature's recorded use when
it adds an asset, changes execution mode, or publishes an additional artifact.

## Shared registry

| ID | Scope | Source |
| --- | --- | --- |
| `causilo-code` | Python package | [Repository license](https://github.com/nums-ai/causilo/blob/main/LICENSE) |
| `causilo-1.5-weights` | Local checkpoint | [Nums AI Model License](https://huggingface.co/nums-ai/causilo-1.5/blob/main/LICENSE) |
| `kumo-code` | NVIDIA Structured Data Models runtime | [Code and model references](https://nvidia.github.io/structured-data-models/api/models.html) |
| `kumo-weights` | Local Kumo Tabular checkpoint | [OpenMDW 1.1 model terms](https://huggingface.co/nvidia/Kumo-Tabular/blob/main/LICENSE) |
| `kumo-nim` | Hosted inference | [NVIDIA endpoint](https://build.nvidia.com/nvidia/kumo-tabular/apireference) and the terms applicable to the account or deployment |
| `tabpfn-code` | Python package | [Repository license section](https://github.com/PriorLabs/TabPFN#license) |
| `tabpfn-3.5-weights` | Local checkpoint | [TabPFN 3.5 model terms](https://huggingface.co/Prior-Labs/tabpfn_3_5/blob/main/LICENSE) |
| `tabpfn-api` | Hosted inference | [Prior Labs service terms](https://priorlabs.ai/general-terms-and-conditions) and the applicable account agreement |

The toolkit's own source license is a separate project decision.
