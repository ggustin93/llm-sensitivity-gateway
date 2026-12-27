# Sensitivity-aware LLM gateway

[![Status: design specification](https://img.shields.io/badge/status-design%20specification-blue)](docs/spec.md)
[![Data: synthetic only](https://img.shields.io/badge/data-synthetic%20only-lightgrey)](bench/README.md)
[![Checks](https://github.com/ggustin93/llm-sensitivity-gateway/actions/workflows/checks.yml/badge.svg)](https://github.com/ggustin93/llm-sensitivity-gateway/actions/workflows/checks.yml)
[![Code: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-green)](LICENSE)
[![Docs: CC BY 4.0](https://img.shields.io/badge/docs-CC%20BY%204.0-green)](LICENSE-docs)

**Research prototype · synthetic data only.** How much sensitive text would leave a machine if a local classifier could keep requests on-device or refuse them?

The [evaluation code](bench/) combines multilingual E5 embeddings, a logistic classifier, rules and Presidio. It simulates routing and model replies. The [gateway](docs/spec.md) itself is a design specification. No deployed proxy or real provider traffic was evaluated.

Run `python3 bench/demo.py` for a deterministic, offline walkthrough using rules and a small example detector. [Use the real local models](bench/README.md#run-apple-silicon-python-312-uv) to compare the prototype with Presidio on the same three examples.

![Designed request flow: an application calls a LiteLLM proxy that runs with the local model on one machine. The proxy classifies, pseudonymizes and routes each request to a local model, an EU-hosted model, a cloud model, or a refusal.](docs/assets/architecture.svg)

## The problem

Applications that send documents or questions to hosted LLMs send along whatever those texts contain: names, national register numbers, health details, sometimes passwords and API keys. A team choosing a provider for model quality still needs to decide which data that provider may receive.

## Proposed gateway design

1. **Pseudonymization.** At every level, direct identifiers (names, e-mail addresses, phone numbers, IBAN, national register numbers) are replaced by placeholders such as `[PERSON_1_…]`, with a random suffix for each conversation, before a request leaves the machine, and restored in the response. The mapping is reversible and stays local. This is pseudonymization in the GDPR sense, not anonymization: identifiers the detector misses, dates, rare values and the structure of a document remain, so the text must still be treated as personal data.
2. **Routing by sensitivity level, with refusal.** Each request is given a level, and each level has its own list of allowed providers. If no allowed provider can take the request, it is refused with a reason. A timeout, a rate limit or a classification error does not send it elsewhere.

| Level | What it covers | Pseudonymized | May go to |
|---|---|---|---|
| **OPEN** (public, internal) | No personal data | Yes, as a safety net if the level is wrong | Local model, or a cloud provider approved for internal content |
| **L2** Confidential | Personal data outside the special categories | Yes | Local model, or EU-hosted model under a data processing agreement |
| **L3** Restricted | Health and other special categories (GDPR art. 9), criminal convictions and offences (art. 10), national register number | Yes | Local model only, unless the configuration allows EU hosting (agreement with zero retention, logged) |
| **Blocked** | Passwords, API keys, tokens | n/a | Nowhere: refused |

Sensitivity decides which models a request may use. Inside that list, the size and type of the task pick the smallest one:

![Routing grid specified for v0.1. OPEN: local model for simple tasks, cloud model otherwise. L2: local model for simple tasks, EU-hosted model otherwise. L3: local model for every task, EU-hosted only by opt-in. Blocked: always refused.](docs/assets/routing-grid.svg)

A request classified too low follows the list of the lower level, so the classifier is the part to measure first. "Local" means a machine the organisation runs itself. The mapping of GDPR categories to levels is a design choice, not a standard and not legal advice.

## Results so far (synthetic data)

The fourth held-out set contains **70 synthetic conversations and 219 requests**, mostly in French, Dutch and English. The historical combined configuration used rules and embeddings for classification and applied masking at every tier. On 27 December 2026 this combination was chosen for v0.1. The code has changed since that run, and the current version has no blind score yet.

| Historical configuration | Mentions detected in clear on external routes / eligible mentions | Local | External | Refused |
|---|---:|---:|---:|---:|
| Optimised Presidio alone | 415/1,009 (41.1%) | 0 | 219 | 0 |
| Classifier, optimised Presidio and final rules check | 25/947 (2.6%, 95% interval 0.0–7.2%) | 180 | 14 | 25 |

The denominator counts each annotated sensitive mention once across non-refused requests, **including local routes**. A mention counts as exposed if the counter detects it in clear on any simulated external route. The 2.6% figure cannot tell us how well masking worked on the 14 external requests alone. Both routing and refusals affect the comparison.

- Of 80 requests eligible for an external route under the reference grid, 61 stayed local because the classifier rated them too high. Local answer quality was unmeasured.
- Two of 69 true L3 requests took a simulated external route. The classifier refused 17 of 24 requests containing secrets and rated the other seven too low.
- The planned comparison between two **classifier-based** masking configurations was inconclusive. Only one request leaked exclusively in each arm. The paired 95% interval for the difference in mention rates was −4.8 to +0.4 percentage points.

**Measurement history.** The [26 December recount](bench/results/eval_leak_blind4_recount.md) corrected a token filter that missed some lower-case mentions. Presidio alone changed from 387 to 415 of 1,009. The main count stayed at 25/947. This was a correction on the same set. A separate synthetic regression test showed how the counter could miss a name restored in a different form. The current evaluator tracks that form. The effect on historical counts is unknown. No historical set was rescored for this change.

[Full results and limits](docs/spec.md#blind-set-4-leaks-routing-and-classifier-v2-03112026) · [Next evaluation protocol](bench/plan_blind5.md)

### Method

- The intended protocol freezes the configuration before scoring and retires each held-out set afterwards. The first four picks predate the public history. Published results and spent files are guarded by [hash checks](bench/check.py).
- For future official runs, `eval_leak.py` requires an annotated pick tag, checks for reused data and creates output files exclusively. Diagnostics and legacy experiments have separate output paths. These measures cannot prove that a private run never happened.
- The fourth set uses a 95% cluster bootstrap by conversation (10,000 resamples). Historical request-level McNemar p-values are nominal because turns share context. The new evaluator also pairs conversations on whether any turn had the outcome.

### Threats to validity

- One family of language models generated the synthetic conversations. Performance on real documents is unknown.
- The first three sets were written by the person who wrote the code. For the fourth, that person briefed five author agents, who did not see the code, the rules or earlier sets.
- Mentions cluster by conversation: one staff export carries 16 % of the mentions of the fourth set.
- Rules were added after reading the fourth set, so their effect is unknown until a fifth blind set is scored.
- Routing by complexity, the answer quality of the local model, latency under load and energy use have not been measured. German was a smoke test only.
- Everything ran on one laptop (Apple M1). On 26/12/2026 the two published results files of the fourth set were reproduced byte for byte, again on an Apple M1, from the commit of the original run and a rebuilt environment, now locked with hashes in `bench/requirements.lock`. Other processor types are untested. That commit predates this repository, whose code holds rules added later and refuses to score that set again.

## Scope of v0.1

As specified in [`docs/spec.md`](docs/spec.md#final-routing-grid-and-v01-scope-v23):

- An OpenAI-compatible proxy based on [LiteLLM](https://github.com/BerriAI/litellm), with one custom hook that classifies, pseudonymizes and routes, in that order.
- Three routes: a local model (Ollama), an EU-hosted model and a cloud model.
- Efficiency: inside a level's list, rules on the size and type of the task (simple, medium, complex) pick the smallest model. The sensitivity level always wins, so complexity never moves a request out of its list. v0.1 logs tokens per route. This routing has not been measured yet.
- Levels set by auditable rules, then by a small embedding model that can only raise the level. The rules cover the Belgian national register number (NISS) with its checksum, e-mail, phone, IBAN, a health word list and secret patterns. A name alone matches no rule.
- Pseudonymization with [Presidio](https://github.com/data-privacy-stack/presidio) at every level, restored in the response. An answer is withheld when a placeholder is unknown or damaged, or when a restored value could end up in a link.
- On any classifier, masking or provider failure the request is refused. No fallback, and no cache on routes that carry placeholders.
- Logs of the decision (level, route, versions) without message content.
- French only, chat completions with plain text. No streaming and no tool calls: an answer must be complete before it is checked and restored.

Later versions: Dutch, buffered streaming, and energy and CO₂e estimates per request, labelled as estimates (v0.2); tool calls at L2 (v0.3). Out of scope: anonymization guarantees, a legal assessment of providers or of client applications (including under the AI Act), a user interface.

## Repository

| Path | Content |
|---|---|
| [`docs/spec.md`](docs/spec.md) | The specification: routing grid, v0.1 scope, classifier choice, measured results, open questions |
| [`docs/research/`](docs/research/) | Research notes behind the decisions (partly in French) |
| [`bench/`](bench/) | Evaluation prototype, run on an Apple M1: synthetic test sets, classifier, Presidio setup, leak evaluation, results |

This repository starts from a snapshot of a private working repository. The commit hashes cited in the specification and in `bench/README.md` refer to that earlier history, so the order "configuration committed, then scored" cannot be checked here for the first four sets. The fifth set will be registered in this repository before it is scored.

### Run the demo and check integrity

```sh
python3 bench/demo.py
python3 bench/check.py --light
```

Both commands use the standard library. The [full environment](bench/README.md) needs Python 3.12. The public clone supports new experiments and integrity checks. Reproducing the historical fourth-set score requires the earlier private code revision.

## Related work

The gateway is specified on top of two existing projects and does not replace them.

- [LiteLLM](https://github.com/BerriAI/litellm) provides the proxy, a [Presidio guardrail](https://docs.litellm.ai/docs/proxy/guardrails/pii_masking_v2) for masking, and a [sensitive data routing guardrail](https://docs.litellm.ai/docs/proxy/guardrails/sensitive_data_routing). As documented on 07/12/2026, that guardrail detects by regular expressions and keywords and reroutes to one on-premise model, without masking. This specification adds several levels with one list of allowed models each, pseudonymization, and refusal when no allowed model is reachable.
- [Presidio](https://github.com/data-privacy-stack/presidio) provides detection and replacement of identifiers. The prototype adds a recognizer for the Belgian national register number and detectors for labelled identifiers.
- [LLM Guard](https://github.com/protectai/llm-guard) scans prompts and answers. [RouteLLM](https://github.com/lm-sys/RouteLLM) routes between a stronger and a cheaper model on cost and quality, without a sensitivity constraint. [EcoLogits](https://github.com/mlco2/ecologits) estimates the energy use of LLM inference.

For evaluation methodology, see [Pilán et al. (2022)](https://aclanthology.org/2022.cl-4.19/) on measuring both privacy and utility, and [Dror et al. (2018)](https://aclanthology.org/P18-1128/) on significance tests in NLP. This project measures annotated text exposure. It does not evaluate re-identification risk.

A longer survey, in French, is in [`docs/research/2026-11-03-projets-similaires.md`](docs/research/2026-11-03-projets-similaires.md).

## Limits

- Single-author design, not peer reviewed and not used on real data.
- The proposed gateway aims to reduce what a provider sees. It does not replace a legal basis, a data processing agreement with each external provider, the transfer rules for providers outside the EEA, or the assessment of whether a DPIA is required.
- The regulatory reading in the specification is marked "to verify" against the official texts.

## How to cite

Use the "Cite this repository" button, which reads [`CITATION.cff`](CITATION.cff).

## License

Code is under the [Apache License 2.0](LICENSE). The documents in `docs/` and this README are under [CC BY 4.0](LICENSE-docs).
