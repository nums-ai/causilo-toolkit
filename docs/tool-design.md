# Designing tools for LLMs

TFM Toolkit helps LLMs decide how to use a tabular foundation model, execute
that decision and explain what its result supports. A tool owns one user
decision. It can expose several calls if the LLM needs to inspect data before
making that decision.

Use the four checks below for admission. A proposal answers them as a design,
with acceptance cases. An implementation answers them with a runnable
contract and observed results. Keep the answers in the tool README, close to
the callable, and summarize the evidence in the PR.

| Check | Where it belongs | What passes |
| --- | --- | --- |
| TFM redesign | Tool README, 2–4 sentences | Name the closest library or workflow and the concrete TFM-specific decision the agent would have to assemble. Say what the tool makes controllable. |
| Call judgment | Callable description and runtime inspection | State when to call, when a default path is suitable, and what to check first. The agent can get the required facts without guessing. |
| Meaning and execution | Argument and return schemas, plus one success and one recovery example | The inputs express the decision. The result says what happened, under which scope, and what claim it supports. Outputs that another tool consumes identify the run or data needed by that tool. |
| Evidence | README acceptance table and PR | Show what the LLM could see, the expected and observed next action, and the correct reading of the result. Compare to the closest practical interface for claims of better LLM use. |

Tool descriptions own stable routing rules. A host or an inspection call owns
facts about the current data and backend. The input schema owns the agent's
choices. The result owns facts about this execution. Keep only information that
helps the agent choose, act, recover or interpret.

## Acceptance cases

Write the expected behavior before implementing the example. Include a
positive case, a nearby case for the default path, and a case with a missing
fact. Include an interpretation case when a valid result could support an
overstated claim, and a handoff case when another tool must reuse the result.

Replay cases against the public callable to verify the contract. To measure
agent behavior, give the same LLM, task, underlying data and call budget to the
existing and proposed interfaces. Record model/version, prompts, available
state, tool schemas, calls and final answer. Score route choice, argument
correctness and interpretation separately. A fixture replay exercises the
interface; an observed LLM trace measures agent behavior. Use separate model
experiments for prediction quality and execution cost.

## Review practice

Start review by running through a real user request. Ask the proposer to show
what the agent sees at the point it must make the decision. If the facts are
available but routing is ambiguous, revise the description and cases. If a fact
is unavailable, add discovery or validation. If an intended choice cannot be
expressed, revise the inputs. If the result gets overinterpreted, make its
reference conditions and supported claim explicit in the result.

Keep provider calls in backend adapters. Put tool-specific decisions with the
tool and extract shared interfaces after a second concrete caller exposes the
common requirements. Link unresolved assumptions in the proposal and keep
claims at the level of the observed evidence.

## Design examples

| Candidate | Practical comparison | Decision and result boundary | Case that probes the design |
| --- | --- | --- | --- |
| Per-query context | Nearest-neighbor search plus the existing prediction API | Use all eligible history or select it per query. Report the applied context relative to the host's history snapshot. | Missing as-of eligibility leads to inspection and recovery, while the all-history request takes the full route. |
| Conditional anomaly scoring (proposal) | Anomaly estimator or conditional regression with a threshold | Choose the reference population and conditioning variables. Return the score definition and reference scope. Report an alert only when a threshold is supplied or calibrated. | At 92°C, load is known but the reference history's normal-operation status is unknown. The agent checks the reference and reports statistical surprise separately from a fault verdict. |
| Prediction sensitivity (proposal) | Generic perturbation or feature attribution around a predictor | Choose the prediction and the feature or context change. Return the original and comparison output, plus what changed and what was held fixed. | Explain the exact prior prediction after changing selected labeled rows. The agent reports prediction sensitivity and preserves the distinction from a real-world causal effect. |

For a future prediction-to-explanation handoff, test that the second tool can
recover the exact model configuration, query and eligible context from host
state. The first implementation reports row positions in a bound snapshot.
A persistent prediction store can be designed with the first real consumer.
