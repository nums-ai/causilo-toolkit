# Time-Series Forecasting Context

Status: Proposed

## User workflow

- **When to use** — You have regularly spaced timestamped observations and
  want to supply the same forecast setup to different tabular models.
- **Why use it** — Reuse a leakage-aware conversion from history to labeled
  context and future query rows, including common work across horizons.
- **What to expect** — Labeled context rows, query rows, and a mapping from
  query rows to series and forecast timestamps. The selected backend can
  then consume those rows through the toolkit's shared prediction API.

## TFM mechanism

For each forecast origin and horizon, construct context features from lags
and calendar values available at each historical row's origin. Include a
historical row only when its horizon-specific label is observable at the
current cutoff. Build the future query from the history known at the current
origin. Reuse lag and calendar preparation across horizons that share inputs.

## Sources & license

[From Tables to Time](https://arxiv.org/abs/2501.02945) informs the tabular
reduction. Use [TabPFN-TS v1.4.0](https://github.com/PriorLabs/tabpfn-time-series/releases/tag/v1.4.0)
as an external forecast baseline ([Apache-2.0 code](https://github.com/PriorLabs/tabpfn-time-series/blob/v1.4.0/LICENSE)).
Check model terms through the [shared registry](../../../../../docs/licensing.md#shared-registry)
and confirm [GIFT-Eval dataset](https://huggingface.co/datasets/Salesforce/GiftEval)
terms before a full run or publication.

## Evaluation

Use all 97 [GIFT-Eval configurations](https://github.com/SalesforceAIResearch/gift-eval/blob/c81dada87a38be2eae3b01042944204c8f949acf/results/Seasonal_Naive/all_results.csv).
Require exact forecast keys and zero reads past the origin. On the same input
windows, compare context preparation with and without feature reuse. Target
at least 30% lower warm preparation p95, with identical context and query
tables across the two runs. Use the resulting tables to evaluate downstream
forecast quality through the shared prediction path. Target MASE within 2%
of the local TabPFN-TS v1.4.0 and TabPFN 3.5 baseline, and the same margin on
CRPS for a separately specified quantile path.
