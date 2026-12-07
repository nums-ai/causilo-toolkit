# Rolling Forecast Backtests

Status: Proposed

## User workflow

- **When to use** — Compare forecasts across several historical cutoffs or
  rerun an evaluation after changing one forecast configuration.
- **Why use it** — Fix the windows and reuse completed forecasts so a small
  change does not require repeating the full evaluation.
- **What to expect** — Per-window predictions, aggregate scores, and replay
  counts. Report which windows were reused or recomputed.

## TFM mechanism

Use the same forecasting setup and backend per run. Restrict the labeled input context at
each cutoff and persist predictions using keys that include the backend and
configuration, input snapshot, and forecast window. Resume from validated
completed results after an interruption.

## Sources & license

The [GIFT-Eval window generator](https://github.com/SalesforceAIResearch/gift-eval/blob/c81dada87a38be2eae3b01042944204c8f949acf/src/gift_eval/data.py)
is the window reference ([Apache-2.0 code](https://github.com/SalesforceAIResearch/gift-eval/blob/c81dada87a38be2eae3b01042944204c8f949acf/LICENSE.txt)).
Use [FEV v0.10.0](https://github.com/autogluon/fev/releases/tag/v0.10.0) as an
external workflow baseline ([Apache-2.0](https://github.com/autogluon/fev/blob/v0.10.0/LICENSE)).
Confirm dataset-specific terms for [GIFT-Eval](https://huggingface.co/datasets/Salesforce/GiftEval)
and the model terms for each backend before running or publishing results.

## Evaluation

Replay all 97 GIFT-Eval configurations with the same forecast outputs as the
official evaluator. Require exact window and target parity, MASE and CRPS
within an absolute tolerance of 1e-6 where defined, and zero future reads.
After a configuration change, target a rerun at least 30% faster than standard
FEV and within 10% of a per-window cached comparator on the same backend.
Require zero forecast calls for unchanged completed windows and verify that an
interrupted run resumes to the same result as a clean run.
