# TFM Toolkit agent guide

## Using a tool

- Start at the [Tools list](README.md#tools). Inspect the implemented tool's
  callable description and runtime state before choosing a route. Proposals
  are design references.
- Resolve missing eligibility, reference or backend facts before relying on
  a result. Follow the documented recovery response.
- Report what the run actually used and what the output supports. Use the
  returned scope, configuration and evidence when explaining a prediction.

## Changing a tool

- Start with [Designing tools for LLMs](docs/tool-design.md) and the
  [PR checklist](.github/pull_request_template.md). Show the existing library
  path and write acceptance cases before implementing the new interface.
- Walk through what the LLM can see at each decision. Put stable guidance
  in the callable description, changing facts in inspection or validation,
  choices in arguments and execution facts in results.
- Keep provider calls in backend adapters. Exercise the public tool call and
  existing Python path when both are exposed. Report contract, LLM and model
  evidence separately.
- Follow [Tool evaluation](docs/benchmarking.md) for model claims and the
  [licensing guide](docs/licensing.md) for upstream material.
