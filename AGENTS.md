# TFM Toolkit agent guide

Choose the path that matches the user's request.

## When using the toolkit

- Start with the [Tools list](README.md#tools) and choose the group that
  matches the user's task. Find an implemented tool in that group. Open its README and check **When to use**, **What to
  expect**, and the supported backend modes against the user's inputs.
- Use the documented public API or command. For user data, start with the
  tool's input contract and Python example. The
  [Quickstart](README.md#quickstart) illustrates usage with built-in data.
  Report the result and the backend used. Proposals are design references. If the toolkit lacks a suitable tool, state the missing
  capability and ask before taking on a repository change.

## When changing the toolkit

- Start with [CONTRIBUTING.md](CONTRIBUTING.md) and the
  [Tool checklist](.github/pull_request_template.md#tool-checklist). Place the
  tool in one primary group and use its README under
  `src/tfm_toolkit/tools/<group>/<tool>/` for design, usage, sources, and evaluation.
- Reuse the public prediction API and backend adapters. Define a tool by the
  work it adds around model inference. Keep provider-specific calls in
  `backends/`. Document supported execution modes and update the example
  when the public workflow changes.
- Run the relevant contract tests. For performance or quality claims, follow
  the [evaluation guide](docs/benchmarking.md) and preserve the dataset,
  split, and model in paired comparisons.
- For upstream material or a new asset, update **Sources & license** using
  the [tool licensing guide](docs/licensing.md).
