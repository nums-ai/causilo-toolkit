# Working on TFM Toolkit

- Read [CONTRIBUTING.md](CONTRIBUTING.md) before adding a public feature.
  Identify the TFM user decision and the concrete model behavior the feature
  depends on.
- Find the feature's design in `docs/features/`. Follow its links to
  executable examples, benchmarks, or implementation as they become available.
  Reuse existing public entry points and backend adapters.
- Declare the model capabilities the feature needs. Keep provider-specific
  invocation in `backends/` and document the exact supported execution modes.
- Use the feature document's evaluation plan and its runnable benchmark
  when available. Preserve the dataset, split, and model in paired
  comparisons. Read [the benchmark guide](docs/benchmarking.md).
- Read the feature's **Sources & license** section before adapting an upstream
  implementation. Record what the method draws on and which material, if any,
  was incorporated. See the [feature licensing guide](docs/licensing.md).
