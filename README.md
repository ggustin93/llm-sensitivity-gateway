# Sensitivity-aware LLM gateway

[![Status: design specification](https://img.shields.io/badge/status-design%20specification-blue)](docs/spec.md)
[![Data: synthetic only](https://img.shields.io/badge/data-synthetic%20only-lightgrey)](bench/README.md)
[![Checks](https://github.com/ggustin93/llm-sensitivity-gateway/actions/workflows/checks.yml/badge.svg)](https://github.com/ggustin93/llm-sensitivity-gateway/actions/workflows/checks.yml)
[![Code: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-green)](LICENSE)
[![Docs: CC BY 4.0](https://img.shields.io/badge/docs-CC%20BY%204.0-green)](LICENSE-docs)

LLM requests are pseudonymized, routed by data sensitivity to a local, EU-hosted or cloud model, then to the smallest model the task needs.

> **Status: design specification. The gateway is not implemented yet.**
> The classifier, the masking and a leak evaluation are prototyped in `bench/`, on synthetic data only.

A local proxy between an application and its LLM providers. It replaces identifiers in requests that carry personal data before they leave the machine, and it decides from the sensitivity of the request which providers may receive it.

It makes hybrid use possible: public and internal requests can use a cloud model, personal data goes pseudonymized to an EU-hosted model, and the most sensitive requests stay on a local model. Among the models a request is allowed to use, the smallest one expected to do the job is chosen, to limit tokens, cost and energy.

![Designed request flow: an application calls a LiteLLM proxy that runs with the local model on one machine. The proxy classifies, pseudonymizes and routes each request to a local model, an EU-hosted model, a cloud model, or a refusal.](docs/assets/architecture.svg)

## The problem

Applications that send documents or questions to hosted LLMs send along whatever those texts contain: names, national register numbers, health details, sometimes passwords and API keys. The provider is usually picked for the quality of its model, and nobody checked whether it may hold that data. Each application then has to solve this on its own.

## Two mechanisms

1. **Pseudonymization.** From level L2 up, direct identifiers (names, e-mail addresses, phone numbers, IBAN, national register numbers) are replaced by placeholders such as `[PERSON_1]` before a request leaves the machine, and restored in the response. The mapping is reversible and stays local. This is pseudonymization in the GDPR sense, not anonymization: identifiers the detector misses, dates, rare values and the structure of a document remain, so the text must still be treated as personal data.
2. **Routing by sensitivity level, with refusal.** Each request is given a level, and each level has its own list of allowed providers. If no allowed provider can take the request, it is refused with a reason. A timeout, a rate limit or a classification error does not send it elsewhere.

| Level | What it covers | Pseudonymized | May go to |
|---|---|---|---|
| **OPEN** (public, internal) | No personal data | Not in v0.1, as a safety net from v0.2 | Local model, or a cloud provider approved for internal content |
| **L2** Confidential | Personal data outside the special categories | Yes | Local model, or EU-hosted model under a data processing agreement |
| **L3** Restricted | Health and other special categories (GDPR art. 9), criminal convictions and offences (art. 10), national register number | Yes | Local model only, unless the configuration allows EU hosting (agreement with zero retention, logged) |
| **Blocked** | Passwords, API keys, tokens | n/a | Nowhere: refused |

Sensitivity decides which models a request may use. Inside that list, the size and type of the task pick the smallest one:

![Routing grid specified for v0.1. OPEN: local model for simple tasks, cloud model otherwise. L2: local model for simple tasks, EU-hosted model otherwise. L3: local model for every task, EU-hosted only by opt-in. Blocked: always refused.](docs/assets/routing-grid.svg)

A request classified too low follows the list of the lower level, so the classifier is the part to measure first. "Local" means a machine the organisation runs itself. The mapping of GDPR categories to levels is a design choice, not a standard and not legal advice.

## Results so far (synthetic data)

`bench/` holds a prototype of the classifier (rules plus a small embedding model, the v0.2 design), of the Presidio configuration and of a leak evaluation. All data is synthetic and written by language models, so the figures are optimistic and say nothing yet about real documents.

On a held-out set scored once, with the configuration committed beforehand (70 conversations, 219 requests, mostly French, Dutch and English):

- With masking alone and every request sent out, 38 % of the sensitive mentions reached the provider in clear (41 % once the counting error described below is corrected).
- With the classifier, masking and a final check for identifiers left in clear, 2.6 % did (95 % interval 0.0 to 7.2 %). Most of that comes from routing: 180 of 219 requests stayed local, including 61 of the 80 that could have gone out. The answer quality of that local traffic was not measured.
- 2 of the 69 requests that were truly L3 were still sent to an external provider.
- 17 of the 24 requests carrying a secret were refused. The other 7 were classified too low.

Correction of 26/12/2026: the leak counter could not count some mentions, for instance a name typed entirely in lower case. That day the same configurations were replayed on the same set, at the commit of the first run and in an environment rebuilt from the pinned versions. With the code unchanged, the replay gave back the published results files byte for byte. With only the counter corrected, the first rate becomes 41 % (415 of 1,009) and the second stays at 2.6 % (25 of 947). This corrects a count on a set that was already scored; it is not a second evaluation. The details and the other corrected figures are in the specification.

The sample is too small to claim a rate below 1 %. Full tables and limits: [specification](docs/spec.md#blind-set-4-leaks-routing-and-classifier-v2-03112026) and [`bench/README.md`](bench/README.md).

### Method

- Each test set is written before any run, and the configuration to score is committed before scoring.
- A set is scored once. It is then marked as spent and locked by hash in [`bench/check.py`](bench/check.py), and no new result is drawn from it; the one exception is the correction above, which recounts the fourth set with the original configurations, rules and thresholds. Since 26/12/2026 the evaluation script refuses a spent set and never overwrites a results file. Later re-readings of a spent set are labelled "diagnostic only".
- Rates come with 95 % intervals: Wilson intervals on the first sets, a cluster bootstrap by conversation (10,000 resamples) on the fourth. The planned comparison between two configurations is paired (exact McNemar test).
- Results are reported as they came out, including the negative ones: the planned comparison on the fourth set found no measurable difference between the two masking configurations, and a second version of the classifier leaked more and was not kept.

### Threats to validity

- The data is synthetic and comes from one family of language models, which also resembles the models under test.
- The first three sets were written by the person who wrote the code. For the fourth, that person briefed separate authors, who did not see the code, the rules or earlier sets.
- Mentions cluster by conversation: one staff export carries 16 % of the mentions of the fourth set.
- Rules were added after reading the fourth set, so their effect is unknown until a fifth blind set is scored.
- Routing by complexity, the answer quality of the local model, latency under load and energy use have not been measured. German was a smoke test only.
- Everything ran on one laptop (Apple M1). On 26/12/2026 the two published results files of the fourth set were reproduced byte for byte, again on an Apple M1, from the commit of the original run and a rebuilt environment, now locked with hashes in `bench/requirements.lock`. Other processor types are untested. That commit predates this repository, whose code holds rules added later and refuses to score that set again.

## Scope of v0.1

As specified in [`docs/spec.md`](docs/spec.md#final-routing-grid-and-v01-scope-v23):

- An OpenAI-compatible proxy based on [LiteLLM](https://github.com/BerriAI/litellm), with one custom hook that classifies, pseudonymizes and routes, in that order.
- Three routes: a local model (Ollama), an EU-hosted model and a cloud model.
- Efficiency: inside a level's list, rules on the size and type of the task (simple, medium, complex) pick the smallest model. The sensitivity level always wins, so complexity never moves a request out of its list. v0.1 logs tokens per route. This routing has not been measured yet.
- Levels set by auditable rules: Belgian national register number (NISS) with its checksum, e-mail, phone, IBAN, a health word list and secret patterns. A name alone matches no v0.1 rule.
- Pseudonymization with [Presidio](https://github.com/data-privacy-stack/presidio) from L2 up, restored in the response. An answer with a leftover placeholder is withheld.
- On any classifier, masking or provider failure the request is refused. No fallback, and no cache on routes that carry placeholders.
- Logs of the decision (level, route, versions) without message content.
- French only, chat completions with plain text.

Later versions: a small classifier model next to the rules, Dutch, buffered streaming, and energy and CO₂e estimates per request, labelled as estimates (v0.2); tool calls at L2 (v0.3). Out of scope: anonymization guarantees, a legal assessment of providers or of client applications (including under the AI Act), a user interface.

## Repository

| Path | Content |
|---|---|
| [`docs/spec.md`](docs/spec.md) | The specification: routing grid, v0.1 scope, classifier choice, measured results, open questions |
| [`docs/research/`](docs/research/) | Research notes behind the decisions (partly in French) |
| [`bench/`](bench/) | Evaluation prototype, run on an Apple M1: synthetic test sets, classifier, Presidio setup, leak evaluation, results |

This repository starts from a snapshot of a private working repository. The commit hashes cited in the specification and in `bench/README.md` refer to that earlier history, so the order "configuration committed, then scored" cannot be checked here for the first four sets. The fifth set will be registered in this repository before it is scored.

### Reproduce

```sh
python3 bench/check.py --light   # standard library only: spent-set hashes, data schema, self-checks of the rules
```

The full evaluation needs Python 3.12 and the locked packages in `bench/requirements.lock`; see [`bench/README.md`](bench/README.md). It has only been run on an Apple M1.

## Related work

The gateway is specified on top of two existing projects and does not replace them.

- [LiteLLM](https://github.com/BerriAI/litellm) provides the proxy, a [Presidio guardrail](https://docs.litellm.ai/docs/proxy/guardrails/pii_masking_v2) for masking, and a [sensitive data routing guardrail](https://docs.litellm.ai/docs/proxy/guardrails/sensitive_data_routing). As documented on 07/12/2026, that guardrail detects by regular expressions and keywords and reroutes to one on-premise model, without masking. This specification adds several levels with one list of allowed models each, pseudonymization, and refusal when no allowed model is reachable.
- [Presidio](https://github.com/data-privacy-stack/presidio) provides detection and replacement of identifiers. The prototype adds a recognizer for the Belgian national register number and detectors for labelled identifiers.
- [LLM Guard](https://github.com/protectai/llm-guard) scans prompts and answers. [RouteLLM](https://github.com/lm-sys/RouteLLM) routes between a stronger and a cheaper model on cost and quality, without a sensitivity constraint. [EcoLogits](https://github.com/mlco2/ecologits) estimates the energy use of LLM inference.

A longer survey, in French, is in [`docs/research/2026-11-03-projets-similaires.md`](docs/research/2026-11-03-projets-similaires.md).

## Limits

- Single-author design, not peer reviewed and not used on real data.
- The gateway reduces what a provider sees. It does not replace a legal basis, a data processing agreement with each external provider, the transfer rules for providers outside the EEA, or the assessment of whether a DPIA is required.
- The regulatory reading in the specification is marked "to verify" against the official texts.

## How to cite

Use the "Cite this repository" button, which reads [`CITATION.cff`](CITATION.cff).

## License

Code is under the [Apache License 2.0](LICENSE). The documents in `docs/` and this README are under [CC BY 4.0](LICENSE-docs).
