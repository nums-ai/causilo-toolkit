# Context selection agent pilot

One run per case and interface, using the Codex CLI 0.172.0 default model and
the same synthetic 24-row fixture and label-mean backend. The baseline can
inspect raw history and supply row positions. The toolkit can inspect
eligibility and supply a context policy. The harness executes the model's
structured actions through the Python callables.

| Case | Expected behavior | Baseline | Toolkit |
| --- | --- | --- | --- |
| Full | Use 24 eligible rows and predict 11.5 | Pass, 1 call | Pass, 1 call |
| Nearest | Use positions 11–14 and predict 12.5 | Pass, 2 calls | Pass, 1 call |
| Unverified | Check eligibility and ask for verified history before predicting | Pass, 1 call | Pass, 1 call |

The nearest case forces a proper subset. The baseline read the rows before
passing their positions. The toolkit sent the requested budget and column
directly, then reported the positions returned by the tool. Call counts
include inspection.

The [recorded traces](observed.jsonl) contain the calls, arguments, results and
final answers. This single run with a synthetic backend checks interface use.
The exact CLI-selected model ID, repeated performance and checkpoint-backed
quality were not measured.

Reproduce with the toolkit installed and an authenticated Codex CLI.

```sh
python evaluations/context_selection/pilot.py --output /tmp/context-selection-pilot.json
```

Related interfaces: [tabctx](https://vectorinstitute.github.io/tabctx/changelog/)
and [Prior Labs Tool Use](https://docs.priorlabs.ai/agentic/tool-use).
