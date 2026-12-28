# Sensitivity-aware LLM gateway

[![Status: research prototype](https://img.shields.io/badge/status-research%20prototype-blue)](bench/)
[![Data: synthetic only](https://img.shields.io/badge/data-synthetic%20only-lightgrey)](bench/README.md)
[![Checks](https://github.com/ggustin93/llm-sensitivity-gateway/actions/workflows/checks.yml/badge.svg)](https://github.com/ggustin93/llm-sensitivity-gateway/actions/workflows/checks.yml)
[![Code: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-green)](LICENSE)
[![Docs: CC BY 4.0](https://img.shields.io/badge/docs-CC%20BY%204.0-green)](LICENSE-docs)

*When is a local AI model enough, and when is it worth using the cloud?*

This project explores hybrid AI inference. Data sensitivity determines which models may handle a request. Task complexity guides the choice between local and hosted models.

![Proposed single-machine design. A LiteLLM proxy classifies the request, masks detected identifiers and selects a local, EU-hosted or cloud model, or refuses the request.](docs/assets/architecture.svg)

*Proposed architecture for the [first deployment](docs/spec.md#deployment-scope). The proxy and local model would run on the same personal computer.*

The goal is to use the smallest model that can do the job within privacy constraints, taking answer quality, latency, cost and energy use into account.

The [offline prototype](bench/) runs on consumer hardware. It classifies requests, masks detected identifiers and measures what sensitive text would leave the machine. It simulates routing and replies on synthetic conversations in French, Dutch and English.

[Run the offline demo](#reproducibility) · [Explore the code](bench/README.md) · [See the results](#preliminary-results)

## Local or remote?

With sensitivity fixed at OPEN, the [routing rules](bench/harness.py) select different models for two requests on the same topic.

| Request | Complexity | Simulated route |
|---|---|---|
| Rephrase this sentence in plain English. Solar panels convert sunlight into electricity. | Simple | Local |
| Compare three ways to store solar energy at home. | Complex | Cloud |

The next five examples show the prototype’s own classifications and simulated routes.

![Five example requests with the level given by the prototype, the simulated outbound text and the destination. A question on solar energy goes to a cloud model. A reply to a named customer goes to an EU-hosted model with the name and e-mail address replaced. A question on a child's epilepsy stays on the local model. A request with a password is refused. The customer request written in French is rated too high and stays local.](docs/assets/examples.svg)

In rows 2 and 5, the same request takes different routes. The prototype rates the French version too high (L3 instead of L2) and keeps it local. The figure shows five of nine trials. [View full size](docs/assets/examples.svg)

## Design

The [first version](docs/spec.md#final-routing-grid-and-v01-scope-v23) targets French plain-text chat without streaming or tools. The same routing principle could apply to an on-premises server or an edge device. Those deployments remain untested.

**Classification.** [Rules](bench/rules.py) set a minimum sensitivity level. A [logistic classifier](bench/classifier.py) using multilingual E5 embeddings can raise it. The [grid](docs/spec.md#grid) combines this level with a rule-based estimate of task complexity.

![Routing grid specified for v0.1. OPEN: local model for simple tasks, cloud model otherwise. L2: local model for simple tasks, EU-hosted model otherwise. L3: local model for every task, EU-hosted only by opt-in. Blocked: always refused.](docs/assets/routing-grid.svg)

OPEN covers text without personal data. L2 covers ordinary personal data. L3 includes health information, criminal records and Belgian national register numbers. The proposed policy keeps L3 local by default. Sending L3 to an EU-hosted model would require explicit, logged opt-in, a data processing agreement and zero retention.

**Pseudonymization.** [Presidio](https://github.com/data-privacy-stack/presidio) and additional recognizers detect identifiers. The [prototype](bench/mapping.py) replaces them with placeholders and restores them locally in simulated replies. It withholds a reply if a placeholder is unknown or damaged, or if a restored value could appear in a link. Context and missed identifiers can still reveal someone’s identity.

## Preliminary results

Blind set 4 covered 219 requests in 70 synthetic conversations. These results describe the version tested on 3 November 2026. The current prototype awaits a new blind evaluation.

The planned comparison of two masking configurations using the same classifier was inconclusive. Each configuration exposed sensitive text on one request where the other did not. The chart below gives a broader comparison for context.

![Results on blind set 4. Presidio alone: 41.1 % of eligible mentions sent out in clear, interval 31.2 to 49.6 %, all 219 requests sent out. Classifier, Presidio and final check: 2.6 %, interval 0.0 to 7.2 %, 180 requests kept local, 14 sent out, 25 refused.](docs/assets/results.svg)

The combined system selected an external route for 14 of 219 requests. Its 2.6% exposure rate reflects routing, refusals and masking together. The reference grid assigned 80 requests to external models. Of those, 61 stayed local and were rated too sensitive.

Two of 69 L3 requests took an external route. Of 24 requests containing secrets, 17 were refused and seven stayed local. Both exposure rates may be underestimated because the counter can miss name variants.

<details>
<summary>Counts, definitions and uncertainty</summary>

| Configuration | Mentions exposed / eligible | 95 % interval | Requests kept local / sent out / refused |
|---|---:|---:|---:|
| Presidio alone, optimised | 415/1,009 (41.1 %) | 31.2–49.6 % | 0 / 219 / 0 |
| Classifier, Presidio and final check | 25/947 (2.6 %) | 0.0–7.2 % | 180 / 14 / 25 |

Each annotated sensitive mention counts once across non-refused requests, including local ones. A mention counts as exposed if it is detected in clear text on any simulated external route, including in a later turn. Refusals change the denominator.

Both configurations used language-specific spaCy models and a Belgian national number recognizer. Presidio alone routed every request externally. The combined system also checked masked text for Belgian national numbers, email addresses, phone numbers and IBANs before external routing. This check did not cover names.

The 95% intervals use bootstrap resampling by conversation. The [December recount](bench/results/eval_leak_blind4_recount.md) corrected the handling of lower-case mentions. The [fix for name variants](docs/spec.md#measurement-changes-27122026) applies to future runs.

</details>

[Full-size chart](docs/assets/results.svg) · [Detailed results](docs/spec.md#blind-set-4-leaks-routing-and-classifier-v2-03112026)

A [development set of 240 conversations](bench/plan_dev2.md) informed the choice of a second classification threshold for the [next blind evaluation](bench/plan_blind5.md).

## When does the cloud help?

A local answer may be good enough even when the grid selects a remote model. A [planned study](bench/plan_blind5.md#separate-utility-study) will compare local-only and hybrid routing on the same tasks. Judges will assess answers without knowing the route. If both choose local, the comparison cannot tell us whether a remote model would help. We will report task success, exposure, latency and cost, with energy estimates where comparable.

## Limitations

A single model family generated the blind sets. The author produced the first three and briefed the agents that wrote the fourth. No human review of the model-generated labels for set 4 or the development set is recorded. One staff export accounts for 16% of the mentions counted by the set 4 validator.

The evaluation covers synthetic data and simulated replies. Answer quality and re-identification risk remain unmeasured. The design addresses accidental disclosure. A formal threat model, legal review and peer review remain open.

## Reproducibility

Run the offline demo and integrity checks with Python 3.12 or later and the standard library.

```sh
python3 bench/demo.py
python3 bench/check.py --light
```

The demo uses rules and a simple email detector. Its last example shows a health detail passing through in clear text. Follow the [bench guide](bench/README.md#run-apple-silicon-python-312-uv) to run E5 and Presidio locally. The [figure script](bench/figures.py) redraws the examples and results.

The public repository starts from a snapshot. It includes the [historical results](bench/results/) but cannot reproduce the first four scores or verify when configurations were frozen. The [set 5 protocol](bench/plan_blind5.md) calls for registering the configuration before scoring.

## Related work

[LiteLLM](https://github.com/BerriAI/litellm) supports [Presidio masking](https://docs.litellm.ai/docs/proxy/guardrails/pii_masking_v2) and [sensitive data routing](https://docs.litellm.ai/docs/proxy/guardrails/sensitive_data_routing). This prototype combines those controls with task complexity and measures how sensitivity errors affect routing.

See [Pilán et al. (2022)](https://aclanthology.org/2022.cl-4.19/) on text anonymization, [Dror et al. (2018)](https://aclanthology.org/P18-1128/) on significance testing in NLP and the [survey in French](docs/research/2026-11-03-projets-similaires.md).

## Citation and licence

[Citation](CITATION.cff) · [Report a vulnerability](SECURITY.md) · [Code under Apache 2.0](LICENSE) · [README and docs/ under CC BY 4.0](LICENSE-docs)
