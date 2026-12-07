# Working on TFM Toolkit

- Read [CONTRIBUTING.md](CONTRIBUTING.md) before adding a public feature.
  Identify the TFM user decision and the concrete model behavior the feature
  depends on.
- Search for the user task in `examples/<group>/` and
  `src/tfm_toolkit/<group>/`. Use the same feature name in its example and
  benchmark. Reuse existing public entry points and backend adapters.
- Declare the model capabilities the feature needs. Keep provider-specific
  invocation in `backends/` and document the exact supported execution modes.
- For a feature claim, find the matching case in `benchmarks/<group>/`.
  Preserve the dataset, split, and model when comparing the feature with the
  existing workflow. Read [the benchmark guide](benchmarks/README.md).
- Read the feature's **Sources and use** section before adapting an upstream
  implementation. Record what the method draws on and which material, if any,
  was incorporated. See the [feature licensing guide](docs/licensing.md).
