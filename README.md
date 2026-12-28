# Sensitivity-aware LLM gateway

[![Status: research prototype](https://img.shields.io/badge/status-research%20prototype-blue)](bench/)
[![Data: synthetic only](https://img.shields.io/badge/data-synthetic%20only-lightgrey)](bench/README.md)
[![Checks](https://github.com/ggustin93/llm-sensitivity-gateway/actions/workflows/checks.yml/badge.svg)](https://github.com/ggustin93/llm-sensitivity-gateway/actions/workflows/checks.yml)
[![Code: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-green)](LICENSE)
[![Docs: CC BY 4.0](https://img.shields.io/badge/docs-CC%20BY%204.0-green)](LICENSE-docs)

This [research prototype](bench/) classifies LLM requests by sensitivity and masks detected identifiers. It measures how much sensitive text would reach an external model and how often the classifier keeps requests local unnecessarily.

The evaluation runs locally on synthetic conversations in French, Dutch and English. It simulates routing and model replies without sending requests to a provider.

[Run the offline demo](#reproducibility) · [Explore the code](bench/README.md) · [See the results](#preliminary-results)

## Five example requests

![Five example requests with the level given by the prototype, the simulated outbound text and the destination. A question on solar energy goes to a cloud model. A reply to a named customer goes to an EU-hosted model with the name and e-mail address replaced. A question on a child's epilepsy stays on the local model. A request with a password is refused. The customer request written in French is rated too high and stays local.](docs/assets/examples.svg)

Compare rows 2 and 5. The prototype selects an EU-hosted model for the English request. It rates the French version too high (L3 instead of L2) and keeps it local. These five examples were selected from nine trials to illustrate the routing decisions. [View full size](docs/assets/examples.svg)

## Design

The [planned LiteLLM gateway](docs/spec.md#final-routing-grid-and-v01-scope-v23) would run alongside a local model. The first release targets French plain-text chat without streaming or tools.

![Designed request flow: an application calls a LiteLLM proxy that runs with the local model on one machine. The proxy classifies, pseudonymizes and routes each request to a local model, an EU-hosted model, a cloud model, or a refusal.](docs/assets/architecture.svg)

**Classification.** [Rules](bench/rules.py) set a minimum sensitivity level. A [logistic classifier](bench/classifier.py) using multilingual E5 embeddings can raise it. The level determines which destinations are allowed.

![Routing grid specified for v0.1. OPEN: local model for simple tasks, cloud model otherwise. L2: local model for simple tasks, EU-hosted model otherwise. L3: local model for every task, EU-hosted only by opt-in. Blocked: always refused.](docs/assets/routing-grid.svg)

OPEN covers text without personal data. L2 covers ordinary personal data. L3 includes health information, criminal records and Belgian national register numbers. The proposed policy keeps L3 local by default. Sending L3 to an EU-hosted model would require explicit, logged opt-in, a data processing agreement and zero retention.

**Pseudonymization.** [Presidio](https://github.com/data-privacy-stack/presidio) and additional recognizers detect identifiers. The [prototype](bench/mapping.py) replaces them with placeholders and restores them locally in simulated replies. It withholds a reply if a placeholder is unknown or damaged, or if a restored value could appear in a link. Context and missed identifiers can still reveal someone’s identity.

## Preliminary results

Blind set 4 covered 219 requests in 70 synthetic conversations. These results describe the version tested on 3 November 2026. The current prototype awaits a new blind evaluation.

The planned comparison of two masking configurations using the same classifier was inconclusive. Each configuration exposed sensitive text on one request where the other did not. The chart below gives a broader comparison for context.

![Results on blind set 4. Presidio alone: 41.1 % of eligible mentions sent out in clear, interval 31.2 to 49.6 %, all 219 requests sent out. Classifier, Presidio and final check: 2.6 %, interval 0.0 to 7.2 %, 180 requests kept local, 14 sent out, 25 refused.](docs/assets/results.svg)

The combined system selected an external route for 14 of 219 requests. Its 2.6% exposure rate reflects routing, refusals and masking together. Of the 80 requests eligible for external processing, 61 stayed local because the classifier rated them too high.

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

## Limitations

A single model family generated the blind sets. The author produced the first three and briefed the agents that wrote the fourth. No human review of the model-generated labels for set 4 or the development set is recorded. One staff export accounts for 16% of the mentions counted by the set 4 validator.

The evaluation does not establish performance on real data, local answer quality or re-identification risk. The design addresses accidental disclosure. A formal threat model, legal review and peer review remain open.

## Reproducibility

Run the offline demo and integrity checks with Python 3.12 or later and the standard library.

```sh
python3 bench/demo.py
python3 bench/check.py --light
```

The demo uses rules and a simple email detector. Its last example shows a health detail passing through in clear text. Follow the [bench guide](bench/README.md#run-apple-silicon-python-312-uv) to run E5 and Presidio locally. The [figure script](bench/figures.py) redraws the examples and results.

The public repository starts from a snapshot. It includes the [historical results](bench/results/) but cannot reproduce the first four scores or verify when configurations were frozen. The [set 5 protocol](bench/plan_blind5.md) calls for registering the configuration before scoring.

## Related work

[LiteLLM](https://github.com/BerriAI/litellm) supports [Presidio masking](https://docs.litellm.ai/docs/proxy/guardrails/pii_masking_v2) and [sensitive data routing](https://docs.litellm.ai/docs/proxy/guardrails/sensitive_data_routing). This study combines those ideas with per-level destination rules and measures both exposure and unnecessary local routing.

See [Pilán et al. (2022)](https://aclanthology.org/2022.cl-4.19/) on text anonymization, [Dror et al. (2018)](https://aclanthology.org/P18-1128/) on significance testing in NLP and the [survey in French](docs/research/2026-11-03-projets-similaires.md).

## Citation and licence

[Citation](CITATION.cff) · [Report a vulnerability](SECURITY.md) · [Code under Apache 2.0](LICENSE) · [README and docs/ under CC BY 4.0](LICENSE-docs)
