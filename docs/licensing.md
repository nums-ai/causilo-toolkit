# Feature licensing

Keep shared license sources in the registry below. Record how a feature uses
them once, in its benchmark README or in its runnable example when it has no
benchmark. Use the same feature name as the implementation.

## Feature record

Add one **Sources and use** section to the existing feature documentation.
Give every source a role based on what the feature actually does with it.
A source can play more than one role.

| Role | Record in the feature |
| --- | --- |
| Method reference | Paper or project link, the idea it informed, and how the toolkit implementation differs. Mark an independent implementation when that describes the work. |
| Incorporated material | For copied, translated, or adapted code, pseudocode, text, figures, or fixtures, link the exact upstream revision and paths. Record the applicable terms, local paths, changes, and required notices or permissions. Keep required notices with the distributed material. |
| Runtime dependency | Package, weight, or service used by the feature. Reference the registry where available and pin the version or revision in the example or workload. For a hosted service, record the endpoint and data sent. |
| Benchmark dependency or output | Record baseline code, data, and other evaluation assets and their terms. State what will be published, such as aggregate scores, per-row predictions, or generated data. |

Treat the paper, its companion code, and its artifacts as separate sources
when checking terms. A citation credits the method. Reuse of concrete
material needs its applicable license or permission, including when a
repository is publicly visible. Confirm that permission and compatibility for
the planned distribution before incorporating the material. Keep unresolved uses
pending with the specific question and an owner.
[U.S. Copyright Office guidance on methods and their expression](https://www.copyright.gov/circs/circ33.pdf) ·
[GitHub guidance on repository licenses](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository)

An attribution feature might record the following:

- **Method reference** — [Lundberg and Lee's SHAP paper](https://arxiv.org/abs/1705.07874)
  defines the attribution target. The toolkit independently implements
  batched perturbation using the same TFM context across predictions.
- **Benchmark dependency** — Run the pinned SHAP package as an external baseline.
  Link the terms for the pinned release and benchmark datasets. Record
  aggregate attribution errors and timing as the proposed publication.
- **Runtime dependency** — Use `tabpfn-code` and user-provided
  `tabpfn-3.5-weights` through the local adapter.

Reference shared registry IDs for reusable assets. Keep a source local until
another feature needs it. Update the feature record when its sources, execution
mode, or publication scope change. Use explicit provider setup for model
downloads and hosted runs. Ordinary CI can use local fixtures or stubs.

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
