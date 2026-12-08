# Tool licensing

Keep shared license sources in the registry below. Record how a tool uses
them once in its `README.md` under `src/tfm_toolkit/tools/`.

## Tool record

Add one **Sources & license** section to the existing tool documentation.
Give every source a role based on what the tool actually does with it.
A source can play more than one role.

| Role | Record in the tool |
| --- | --- |
| Method reference | Paper or project link, the idea it informed, and how the toolkit implementation differs. Mark an independent implementation when that describes the work. |
| Incorporated material | For copied, translated, or adapted code, pseudocode, text, figures, or fixtures, link the exact upstream revision and paths. Record the applicable terms, local paths, changes, and required notices or permissions. Keep required notices with the distributed material. |
| Runtime dependency | Package, weight, or service used by the tool. Reference the registry where available and pin the version or revision in the example or workload. For a hosted service, record the endpoint and data sent. |
| Benchmark dependency or output | Record baseline code, data, and other evaluation assets and their terms. State what will be published, such as aggregate scores, per-row predictions, or generated data. |

Treat the paper, its companion code, and its artifacts as separate sources
when checking terms. A citation credits the method. Reuse of concrete
material needs its applicable license or permission, including when a
repository is publicly visible. Confirm that permission and compatibility for
the planned distribution before incorporating the material. Keep unresolved uses
pending with the specific question and an owner.
[U.S. Copyright Office guidance on methods and their expression](https://www.copyright.gov/circs/circ33.pdf) ·
[GitHub guidance on repository licenses](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository)

See the [reference tool's sources and license record](../src/tfm_toolkit/tools/context/per_query_context_selection/README.md#sources--license)
for an in-repository example.

Reference the shared registry for reusable assets. Keep a source local until
another tool needs it. Update the tool record when its sources, execution
mode, or publication scope change. Use explicit provider setup for model
downloads and hosted runs. Ordinary CI can use local fixtures or stubs.

## Shared registry

| Backend | Code | Default checkpoints |
| --- | --- | --- |
| Causilo | [Apache-2.0, `causilo==1.5.1`](https://github.com/nums-ai/causilo/blob/v1.5.1/LICENSE) | [Nums AI Model License, Causilo 1.5](https://huggingface.co/nums-ai/causilo-1.5/blob/4ca2275bae85014a19422e8c18fcf8f24c5c14e1/LICENSE). Commercial or production use of the weights or outputs requires a separate license, subject to the scholarly publication exception. |
| NVIDIA Kumo Tabular | [Apache-2.0, `structured-data-models==0.3.0`](https://github.com/NVIDIA/structured-data-models/blob/v0.3.0/LICENSE) | [OpenMDW-1.1, Kumo Tabular v1.0.1](https://huggingface.co/nvidia/Kumo-Tabular/blob/v1.0.1/LICENSE). Commercial use is permitted under the terms. Redistribution of model materials requires retaining the agreement and applicable notices. |

Both adapters use optional upstream packages and download weights separately
on first use. The toolkit wheel contains the adapter code.

The toolkit's own source license is a separate project decision.
