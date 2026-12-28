# Sensitivity-aware LLM gateway

[![Status: research prototype](https://img.shields.io/badge/status-research%20prototype-blue)](docs/spec.md)
[![Data: synthetic only](https://img.shields.io/badge/data-synthetic%20only-lightgrey)](bench/README.md)
[![Checks](https://github.com/ggustin93/llm-sensitivity-gateway/actions/workflows/checks.yml/badge.svg)](https://github.com/ggustin93/llm-sensitivity-gateway/actions/workflows/checks.yml)
[![Code: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-green)](LICENSE)
[![Docs: CC BY 4.0](https://img.shields.io/badge/docs-CC%20BY%204.0-green)](LICENSE-docs)

*How much sensitive text would leave a machine if a small local classifier could keep a request on site, or refuse it?*

Applications that call hosted language models send along whatever their texts contain: names, national register numbers, health details, sometimes passwords. This project studies a gateway that would run on the organisation's own machine, estimate how sensitive each request is, replace the identifiers it detects, and choose where the request may go, or refuse it.

**Status.** The [gateway](docs/spec.md) is a design specification and has not been built. The [evaluation prototype](bench/) runs the classification and masking steps on synthetic conversations and simulates routing and model replies. No real data were used, and no evaluation request was sent to a provider.

![Designed request flow: an application calls a LiteLLM proxy that runs with the local model on one machine. The proxy classifies, pseudonymizes and routes each request to a local model, an EU-hosted model, a cloud model, or a refusal.](docs/assets/architecture.svg)

## Five example requests

![Five example requests with the level given by the prototype, the simulated outbound text and the destination. A question on solar energy goes to a cloud model. A reply to a named customer goes to an EU-hosted model with the name and e-mail address replaced. A question on a child's epilepsy stays on the local model. A request with a password is refused. The customer request written in French is rated too high and stays local.](docs/assets/examples.svg)

The last line is an error, shown on purpose: the English request would go to the EU model, while its French counterpart was rated L3 instead of L2 and would stay local. These five were chosen from nine tried, to show each outcome, and say nothing about how often the prototype is right. On blind set 4, the earlier classifier rated 44 of 55 OPEN requests too high. [View at full size](docs/assets/examples.svg)

## Design

**Routing by sensitivity.** Rules and a small embedding model (multilingual E5 with a logistic classifier) give each request a level. The model can raise the level set by the rules, never lower it. Each level has its own list of allowed destinations. If none is available, or if a step fails, the request is refused. A request rated too low can take a less restrictive route, and masking then matters most.

![Routing grid specified for v0.1. OPEN: local model for simple tasks, cloud model otherwise. L2: local model for simple tasks, EU-hosted model otherwise. L3: local model for every task, EU-hosted only by opt-in. Blocked: always refused.](docs/assets/routing-grid.svg)

L3 covers the special categories of personal data (GDPR art. 9), criminal convictions and offences (art. 10) and the national register number. OPEN is content without personal data, public or internal. External processing of personal data requires a data processing agreement. L3 stays local by default, and EU hosting for it requires a logged opt-in and zero retention. This mapping of legal categories to levels is a design choice. It is neither a standard nor legal advice.

**Pseudonymization.** At every level, [Presidio](https://github.com/data-privacy-stack/presidio) and additional recognizers replace detected identifiers with placeholders, and the gateway would restore them in the reply. A reply is withheld if a placeholder is damaged or unknown, or if a restored value could end up in a link. The mapping stays on the machine. Missed identifiers, dates, rare facts and the structure of a document remain, so the text sent is still to be treated as personal data.

The first version of the gateway is planned for French, plain-text chat, without streaming or tool calls. The prototype also covers Dutch and English. The [specification](docs/spec.md#final-routing-grid-and-v01-scope-v23) gives the full scope and the open questions.

## Preliminary results

The latest blind evaluation, scored on 3 November 2026, used 70 synthetic conversations (219 requests), mostly in French, Dutch and English. The code has changed since, and **the current version has no blind score**.

The planned comparison, between two masking configurations behind the same classifier, was inconclusive: only one request leaked exclusively in each arm. For context, the chart sets the combined configuration beside Presidio alone.

![Results on blind set 4. Presidio alone: 41.1 % of eligible mentions sent out in clear, interval 31.2 to 49.6 %, all 219 requests sent out. Classifier, Presidio and final check: 2.6 %, interval 0.0 to 7.2 %, 180 requests kept local, 14 sent out, 25 refused.](docs/assets/results.svg)

<details>
<summary>Figures and definitions</summary>

| Configuration | Mentions exposed / eligible | 95 % interval | Requests kept local / sent out / refused |
|---|---:|---:|---:|
| Presidio alone, optimised | 415/1,009 (41.1 %) | 31.2–49.6 % | 0 / 219 / 0 |
| Classifier, Presidio and final check | 25/947 (2.6 %) | 0.0–7.2 % | 180 / 14 / 25 |

"Presidio alone" has no routing: it sends every request out. Both rows use the optimised setup: one spaCy model each for French, Dutch and English, and a recognizer for the Belgian national number. The final check refuses an external request if, after masking, it still detects a Belgian national number, an e-mail address, a phone number or an IBAN. It does not look for names.

The intervals are cluster bootstraps by conversation. The counts are those of the [recount of 26 December 2026](bench/results/eval_leak_blind4_recount.md), which corrected how lower-case mentions were counted.

</details>

[View at full size](docs/assets/results.svg). Each annotated sensitive mention counts once, across the requests that were not refused, so the denominators differ. It counts as exposed if it is detected in clear on any simulated external route. Mentions that stay local throughout still count in the denominator.

- **Routing and refusals both lower the second rate, which says little about masking itself.** Of the 80 requests that could have been sent out, 61 stayed local because they were classified too high. The quality of the local answers was not measured.
- Two of the 69 L3 requests were sent out. Seven of the 24 requests containing a secret were not refused; a later diagnostic shows that they were rated L3 and stayed local.
- A second counting error, for names restored in another form, was found on 27 December and fixed for future runs. Its effect here is unknown: both exposure rates may be too low.

A [development set](bench/plan_dev2.md) of 240 other synthetic conversations was then used to select an additional classification threshold for the next evaluation. Secret detection remains a design priority. A [fifth blind evaluation](bench/plan_blind5.md) is planned, with its protocol published beforehand.

[Detailed results](docs/spec.md#blind-set-4-leaks-routing-and-classifier-v2-03112026)

## Limitations

- **Synthetic data.** Every conversation was generated with language models, a single family for the blind sets. Performance on real documents is unknown.
- **Limited independence.** The author of the code also produced the first three sets, and briefed the agents that wrote the fourth. Language models assigned the labels of the fourth set and of the development set, and no review by a person is recorded yet. The work has not been peer reviewed.
- **Small, clustered samples.** In the fourth set, one staff export accounts for 156 of the 962 mentions counted by the validator (16 %).
- **Unmeasured.** Local answer quality, latency under load, energy use, routing by task complexity, and re-identification risk. There are too few German examples to report a rate, and no separate result for French.
- **Threat model.** Not written yet. The design assumes a careless user, not a malicious one, an injected document or a compromised client. Trade secrets are not detected.
- **Legal scope.** The regulatory reading is still to be checked against the official texts. The gateway would not replace a legal basis, a data processing agreement, the rules on transfers outside the EEA, or an impact assessment, and does not assess client applications under the AI Act.

## Reproducibility

Two commands need only Python 3.12 or later and its standard library. The first is a small offline demonstration with rules and an example detector. It has no embedding model, so its last example, a health fact, goes out in clear on purpose. The second checks the integrity of the data and results:

```sh
python3 bench/demo.py
python3 bench/check.py --light
```

`python3 bench/figures.py` redraws the examples and results figures from the published results and the example requests. The [bench guide](bench/README.md) explains how to install the locked environment (Python 3.12, tested on an Apple M1) and run the local models.

Each blind set is meant to be scored once with a frozen configuration, then retired. For the first four sets this order cannot be verified here, because the repository starts from a snapshot of a private one, and their scores cannot be regenerated from the public code. From the fifth set on, the configuration will be registered here before scoring. This still cannot rule out an unreported run.

| Path | Content |
|---|---|
| [`docs/spec.md`](docs/spec.md) | Specification, detailed results, open questions |
| [`docs/research/`](docs/research/) | Research notes, partly in French |
| [`bench/`](bench/) | Prototype, synthetic sets, evaluation code and results |

## Related work

The design builds on [LiteLLM](https://github.com/BerriAI/litellm) for the proxy and [Presidio](https://github.com/data-privacy-stack/presidio) for detection. LiteLLM already offers [masking with Presidio](https://docs.litellm.ai/docs/proxy/guardrails/pii_masking_v2) and a [guardrail that can block a sensitive request or reroute it](https://docs.litellm.ai/docs/proxy/guardrails/sensitive_data_routing) to a configured model group (documentation read on 7 December 2026). This project explores several levels, each with its own list of destinations, combined with pseudonymization and refusal.

[LLM Guard](https://github.com/protectai/llm-guard) scans prompts and answers. [RouteLLM](https://github.com/lm-sys/RouteLLM) routes on cost and quality. On method, see [Pilán et al. (2022)](https://aclanthology.org/2022.cl-4.19/) for the evaluation of text anonymization and [Dror et al. (2018)](https://aclanthology.org/P18-1128/) for significance testing in NLP. A [longer survey](docs/research/2026-11-03-projets-similaires.md) is available in French.

## Citation and licence

To cite this work, use [`CITATION.cff`](CITATION.cff). To report a vulnerability, see [`SECURITY.md`](SECURITY.md). Code is under the [Apache License 2.0](LICENSE). The documents in `docs/` and this README are under [CC BY 4.0](LICENSE-docs).
