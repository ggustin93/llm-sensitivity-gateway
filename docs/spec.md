# Sensitivity-aware LLM gateway: specification (draft)

## Purpose and status

When is a local AI model enough, and when is it worth using the cloud?

This project explores hybrid AI inference. Sensitivity determines which
destinations are permitted for a request. Task complexity guides the choice
among them. The goal is to use the smallest adequate model within those
constraints. Evaluate answer quality, latency, cost and energy use before
drawing conclusions about the value of a routing policy.

As of 28 December 2026 the [offline prototype](../bench/README.md) runs
classification, masking, restoration checks and routing rules on consumer
hardware using synthetic conversations. It simulates destinations and
replies. The LiteLLM proxy and the [comparison of answer quality](#evaluation)
are planned. The v0.1 grid below takes precedence. Later design options
target v0.2 unless stated otherwise.

## Deployment scope

In the [v0.1 design](assets/architecture.svg), “local” means the machine
running the proposed OpenAI-compatible proxy. It hosts the classifier,
the masking and restoration logic, the identifier mapping and the local
generation model. The first target is a personal computer. A document
analysis assistant for health reports is one intended client, referred to
below as the lab assistant.

The same decision process could run on an organisation’s own server or
an edge device. These are untested possibilities. An application sending
raw text to an internal server already transfers it off the user’s device.
Before adapting the design, specify which components may see the original
text, where the mapping stays and which destinations each tier permits.
A requirement to keep data on the device rules out a separate server.
Repeat the privacy and utility evaluations for each deployment.

## Routing principles

1. **Sensitivity limits the choices.** Classify the full history locally.
   Refuse blocked requests. A complex task cannot unlock a prohibited route.
2. **Complexity selects a destination.** For example, with sensitivity fixed
   at OPEN, a short rephrasing stays local and a comparison can go to the
   cloud. At L3 both stay local by default. These are policy decisions.
   Whether the extra model capacity helps is an empirical question.
3. **Masking applies at every tier.** Replace detected identifiers before
   inference and restore them locally in the reply. In v0.1 the reversible mapping
   stays on the proxy machine. Missed identifiers, dates and rare facts can still
   identify a person.

## Final routing grid and v0.1 scope (v2.3)

**Decision of 27/12/2026.** v0.1 combines rules and the embedding
model and masks every tier, OPEN included. This is the configuration
"Classifier + Presidio optimised + rules check" of `bench/eval_leak.py`.
The plan is for blind set 5 and the proxy to share the same decision code.
This replaces the untested rules-only v0.1 that left OPEN unmasked. The language scope of v0.1 does
not change. The reason for masking OPEN: a request classified too low
may be routed externally, and masking then matters most (the final check
covers only a few structured identifiers). The known cost is that public
names are masked too. Its effect on answer quality has not been measured.

Consequence for streaming and tools: an OPEN answer can now carry
placeholders, so it has to be complete before it is checked and restored.
In v0.1, `stream=true` and `tools` are therefore refused at every tier.
Buffered streaming (v0.2) applies to every tier too. The passages below
that let an OPEN stream pass through describe the earlier design.

### Decisions

1. **L3 is local only by default.** EU hosting (Mistral) for L3 needs the
   per-deployment option `l3_allow_eu: true`, which requires a DPA and zero
   retention and is logged. Without the option, an L3 request goes to the
   local model whatever its complexity, and a request for a stronger model
   (`escalate`) is refused with an explicit reason. The lab assistant (all documents L3) must turn
   the option on explicitly, which makes that choice visible.
2. **L0 and L1 merge into one routing tier, OPEN**: same allow-list. The
   L0 or L1 label is still logged. OPEN is masked like the other tiers
   (decision of 27/12/2026).
3. **Three aliases in v0.1**: `local` (Ollama, ~4B model), `eu` (Mistral
   Medium), `cloud` (Claude Sonnet 5.5, `claude-sonnet-5-5`). M and C share
   a model in v0.1; they are split only if the evaluation shows a cheaper M
   model passes.
4. **Escalation is caller-driven.** A `pre_call` hook does not see the
   response, so the caller validates it and retries with
   `metadata.escalate=1`. The hook moves one step up the same tier's list,
   once, and refuses at the end of the list: escalation never leaves the
   allow-list.
5. **Complexity by rules only in v0.1.** S: under 1,000 tokens and no
   C-verb. C: over 8,000 tokens, a C-verb (compare/comparer,
   analyse/analyser, code/script, plan, why/pourquoi) or 2+ documents. M:
   everything else. A complexity model is added only if rules misroute more
   than ~15 % of evaluated cases and that causes failed validations.
6. **"Low confidence → one level up" is not in v0.1**: rules give no
   confidence, and the model's confidence has not been evaluated for this.

### Grid

| Tier | Allow-list (weak → strong) | S | M | C |
|---|---|---|---|---|
| **OPEN** (L0 + L1) | local, cloud | local | cloud | cloud |
| **L2** Confidential | local, eu | local | eu | eu |
| **L3** Restricted | local (+ eu if `l3_allow_eu`) | local | local (eu if opt-in) | local (eu if opt-in) |
| **Blocked** | — | refused | refused | refused |

For the current simulation, [the bench](../bench/harness.py) estimates
tokens as characters divided by four and checks a list of verbs across
the history. It does not count documents separately. M and C use the
same destination. Before set 5, reconcile the proxy sketch and these
rules in one shared implementation and freeze its inputs and thresholds.
The bench currently uses the default L3 policy without escalation.

Alias index = `min(rank[complexity], len(allow) - 1) + escalate`, with
S = 0 and M = C = 1. An index past the end of the list is a refusal.

```mermaid
flowchart LR
    R[Request] --> RULES{Level: rules, then model<br/>NISS, health terms,<br/>identifiers, secrets}
    RULES -->|secret| X[Refused]
    RULES -->|L0 / L1| OPEN[OPEN tier<br/>local, cloud]
    RULES -->|L2| T2[L2 tier<br/>local, eu]
    RULES -->|L3| T3[L3 tier<br/>local, + eu if opt-in]
    OPEN --> P[Pseudonymize<br/>Presidio] --> CX{Complexity<br/>S / M / C<br/>+ escalate}
    T2 --> P
    T3 --> P
    CX -->|index in list| A[Alias: local, eu or cloud] --> PROV[Provider]
    CX -->|index past end| X
    PROV --> U[Restore identifiers<br/>check residual placeholders]
```

### Hook sketch (API points marked "to verify")

```python
from fastapi import HTTPException                                    # to verify: HTTPException vs ValueError
from litellm import token_counter                                    # to verify signature
from litellm.integrations.custom_guardrail import CustomGuardrail     # to verify path

ALLOW = {"OPEN": ["local", "cloud"], "L2": ["local", "eu"], "L3": ["local"]}  # + "eu" for L3 if l3_allow_eu
RANK = {"S": 0, "M": 1, "C": 1}

class Gateway(CustomGuardrail):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        try:
            if call_type != "completion":                            # to verify value for chat
                raise HTTPException(400, "gateway: chat completions only")
            msgs = data.get("messages") or []
            if any(not isinstance(m.get("content"), str) for m in msgs):
                raise HTTPException(400, "gateway: string content only")
            text = "\n".join(m["content"] for m in msgs)
            # per message, max: a sensitive message is never diluted in a long history (decided 03/11/2026)
            level = max([classify_level(m["content"]) for m in msgs] + [declared_level(data)])  # declared only raises
            if level == BLOCKED:
                raise HTTPException(400, "gateway: secret detected")
            tier = {3: "L3", 2: "L2"}.get(level, "OPEN")
            if data.get("stream") or data.get("tools"):              # every tier is masked, so every answer is restored whole
                raise HTTPException(400, "gateway: stream/tools refused")
            cx = complexity(token_counter(model="gpt-4o", text=text), text)  # to verify
            esc = max(0, min(int((data.get("metadata") or {}).get("escalate", 0)), 1))  # to verify location
            allow = ALLOW[tier]
            i = min(RANK[cx], len(allow) - 1) + esc
            if i >= len(allow):
                raise HTTPException(422, f"gateway: no stronger model allowed at {tier}")
            pseudonymize_in_place(msgs)                              # every tier; mapping rebuilt per call, salt per conversation
            data["model"] = allow[i]
            data.setdefault("metadata", {})["gw"] = {"level": level, "cx": cx, "alias": allow[i]}
            return data
        except HTTPException:
            raise
        except Exception:                                            # fail closed, no content echoed
            raise HTTPException(503, "gateway: classification or masking failed")
```

### v0.1 plan (about 5 working days, French only)

- **Day 1**: proxy, `model_list` with the 3 aliases,
  `turn_off_message_logging`, no fallbacks, no cache.
- **Day 2**: guardrail with level rules (NISS mod 97, e-mail, phone, IBAN,
  health word list, secret patterns), the embedding model that can only
  raise the level, and complexity rules.
- **Day 3**: Presidio on every tier, NISS recognizer, restore on non-streamed
  responses, residual-placeholder check.
- **Day 4**: fail-closed paths and acceptance tests, including "L3 without
  opt-in → no call reaches `eu`" and "`escalate=1` at the end of the list →
  refused".
- **Day 5**. Exercise the grid with synthetic requests and fake providers.
  Check which destination was called, outbound text, restoration, refusals
  and proxy overhead. Keep integration checks separate from blind scores
  and the study of model answers.

Deferred to v0.2 are the confidence rule, Dutch NER in the proxy, NISS
20xx and BIS variants, the six-alias grid, EcoLogits and the stock LiteLLM
baseline. v0.1 logs token counts per alias. Study instrumentation is separate.

## Classifier choice (v0.2, for a MacBook Air M1)

Researched 27/10/2026 by two independent agents (ML approach; models and
runtimes), which reached the same pick. Licences checked on the Hugging
Face API. Latency and memory were measured on the target M1 on 27/10/2026
(`bench/results/latency/`, batch 1, background load present).

- **First pick: `intfloat/multilingual-e5-small`** (MIT, 118M parameters,
  FR/NL/EN), frozen, as int8 ONNX on CPU (ONNX Runtime, no torch). Two
  logistic-regression heads on the mean-pooled embedding: one for the level
  (L0–L3; Blocked stays rules-only), one for complexity (S/M/C, used only if
  the rules trigger in decision 5 fires). Tokenize with the 5 MB
  `sentencepiece.bpe.model`, not `tokenizer.json` (+~400 MB), and strip the
  input. Measured: ~5 ms for a short request, 32–34 ms around 260 tokens
  (p95 36.5 ms), ~400–450 MB peak. Train the heads on int8 embeddings.
- **Process layout**: loaded once inside the guardrail process; one LiteLLM
  worker (each worker would load its own copy); calls through
  `asyncio.to_thread`; one warm-up call at startup.
- **Fallback 1**: fine-tune `jhu-clsp/mmBERT-small` (MIT, multilingual
  ModernBERT class) with the same runtime, once the set reaches ~300–500
  examples.
- **Fallback 2**: the already-loaded `local` model as a JSON-schema judge
  through Ollama: no extra memory, ~300–800 ms, and it shares Ollama's queue
  with generation. *Tried on 28/12/2026 as a second opinion on the L3 of v1
  (Qwen3-4B, 4 bits, one prompt, through MLX): 2.5 s per window and 11 of
  113 L3 lost. Not kept in that form (see "Development set 2").*
- **Rejected**: zero-shot NLI (one pass per label, poorly calibrated);
  small generative LLMs as the classifier (slow, shared queue with
  `local`); PyTorch in the gateway (~780 MB and 2–3× slower than int8
  ONNX for e5-small; MPS helps generative models, not this one).

### Against under-classification

1. Final level = max(rules, model). Rules set the floor; Blocked comes from
   rules only.
2. Read the outputs as cumulative probabilities P(≥L2) and P(≥L3), not the
   argmax.
3. Tune thresholds t₂ and t₃ on out-of-fold predictions so that recall on
   true L2/L3 is at least 99 %; expect thresholds well below 0.5 (to
   verify).
4. Low confidence (max probability below τ, tuned the same way) moves one
   level up. This activates decision 6.
5. Report the over-classification rate next to the under-classification
   rate, so the trade-off is visible.

### Evaluation protocol

- Split **by template**, not by row (GroupKFold), plus a held-out set of
  whole templates touched only at the end.
- Hard negatives (a health word in a public context) and adversarial cases
  (typos, no accents, implicit health data without keywords), mixed FR/NL.
- Under-classification rate with a **Wilson 95 % interval**, per language.
  With zero misses on n true L2/L3 examples, the upper bound is about 3.8/n:
  0/60 gives about 6 %, and a "below 1 %" claim needs about 380. With ~100
  examples, write "no miss observed, upper bound X %", never a rate.
- Synthetic data overstates real quality: re-measure on reviewed real
  traffic before trusting the numbers.

### Memory (estimates, classifier measured)

- Fixed load: macOS ~3 GB, `local` 4B Q4 with 4k context ~3.5 GB, LiteLLM
  ~0.4 GB, Presidio + `fr_core_news_lg` ~1 GB, classifier ~0.45 GB
  (measured; e5-base ~0.8 GB), about 8.4 GB in total. Only the classifier
  figure is measured.
- **16 GB**: everything fits.
- **8 GB**: at the limit. Use `fr_core_news_md`, run no second generative
  model, set `num_ctx` to 2048–4096 and `OLLAMA_MAX_LOADED_MODELS=1`, and
  consider a 3B `local` model.

Not reusable: the open Jev replicas (`feder-cr/jev`,
`TheoLeeCJ/SemIf-OpenJev`) have no licence (checked 27/10/2026).

### Online sources and first local test (27/10/2026)

Details in `docs/research/2026-10-27-classifier-online.md`.
- **Compare e5-small with `intfloat/multilingual-e5-base`**: on MTEB-French
  classification, e5-small scores ≈0.60 against 0.65 for e5-base. Keep the
  smaller model that reaches the recall target.
- **First test on 155 synthetic requests** (optimistic): e5-small + head
  misses 10.7 % of L2/L3 with argmax; with the threshold rule it misses none
  (upper bound 4.9 %) but over-classifies 29 %. Qwen3-0.6B zero-shot misses
  89 %, which confirms rejecting small generative classifiers.
- **Regex first** for NISS, secrets, e-mail and phone: they cause most of
  the residual errors.
- **GLiNER Guard** (`hivetrace/gliner-guard-*`, Apache-2.0, 147M) is a
  candidate next to Presidio for names and addresses; French and Dutch are
  not evaluated by its authors.
- **Qwen3Guard-Gen-0.6B** (Apache-2.0) moderates safety (Safe /
  Controversial / Unsafe, with a PII category), not our levels: not used.

### Second pass on the shipping stack (27/10/2026)

Details in the research note; reproducible with `bench/eval.py`.
- 210 synthetic requests (42 templates, with hard negatives and
  adversarial cases), 9 templates held out, int8 ONNX + sentencepiece,
  regex floor (`bench/rules.py`), thresholds tuned on dev only.
- Rules + e5-small + thresholds: **no L2/L3 miss observed on 95 synthetic
  L2/L3 requests** (held-out upper bound 16 %), but 76 % of held-out L0/L1
  requests are sent to L2 or above (48 % on dev). e5-base: 64 % (40 % on
  dev), at 2× latency (p50 24 ms) and ~0.8 GB.
- Decision kept: e5-small (smallest model reaching the recall target).
  Over-classification is the open problem; the lever is more labelled data
  (300–500 rows, then the mmBERT fallback), not more threshold tuning.
- Rules alone catch secrets (25/25 seen formats, 3/5 unseen) and
  structured identifiers, but miss 84 % of L2/L3: names, health and
  criminal data need the model.

### Person gate (v0.2 decision, 27/10/2026)

GDPR personal data relates to an identifiable person, so **without a person
cue the model may not raise a request above L1**; the rules floor (e-mail,
phone, IBAN, NISS, secrets) still applies. Cues (`bench/person.py`):
pronouns and possessives for one individual (FR/NL/EN), role and kinship
nouns, honorifics, ages, obfuscated e-mails, two adjacent capitalised
words, spaCy PER entities; a text without any capital letter counts as a
person. Words like "anonymous" or "fictional" never lower a level.

- More data alone did not help: with 482 more synthetic rows (267 dev
  positives), the frozen e5-small still sent 55–57 % of dev L0/L1 to L2 or
  above; head variants (C, binary, ordinal) did not change it.
- With the gate (spaCy `xx_ent_wiki_sm`), on the held-out blocks of both
  datasets: L0/L1 sent to ≥ L2 drop from 30/78 = 38.5 % to 9/78 = 11.5 %,
  but one L3 request is missed (1/98: a lone first name, "Léa est
  enceinte…", which `xx_ent_wiki_sm` does not tag and `fr_core_news_lg`
  does). That held-out set is now spent.
- **Pick, fixed before the fresh test:** PER entities from the union
  `fr_core_news_lg` + `xx_ent_wiki_sm`. A miss is a leak, an extra
  promotion only a cost. `fr_core_news_lg` is the model Presidio already
  loads; sharing its instance with the guardrail is to verify (if not
  shared: +~830 MB).
- Fresh test: 200 rows written blind by an agent that never saw the gate,
  the data or the results (`bench/data3.jsonl`, `bench/eval_fresh.py`),
  scored once (`bench/results/eval_fresh.md`). On 100 synthetic L2/L3
  and 80 L0/L1 requests:

  | Config | L2/L3 below L2 | L0/L1 sent to ≥ L2 |
  |---|---|---|
  | rules + model + thresholds | 2/100 [0.6, 7.0 %] | 33/80 = 41 % |
  | gate, `xx_ent_wiki_sm` | 3/100 [1.0, 8.5 %] | 12/80 = 15 % |
  | gate, `fr_core_news_lg` + `xx` (pick) | 3/100 [1.0, 8.5 %] | 18/80 = 22.5 % |

  The gate added one miss in both versions: a self-disclosure with no
  pronoun ("new T1 diabetic here, need tips for dosing insulin…"). The
  union caught nothing more than `xx` alone and over-classified Dutch
  (8/20 vs 2/20), since `fr_core_news_lg` tags Dutch words as persons.
  Both versions keep the 2 baseline misses: a lone first name mid-sentence
  ("…de Joris, notre nouveau comptable") and an address without any name.
- **Decision for v0.2:** keep the gate (it cuts over-classification by
  about 2–3×) with `xx_ent_wiki_sm` only, plus a self-disclosure cue
  ("diagnosed", "here," and similar first-person patterns without a
  pronoun) and a street-address cue. Validate both on a new blind set
  before quoting a number; this one is now spent.
- **Blocked is not safe as rules-only:** the rules caught 13/20 unseen
  secrets (65 % [43, 82 %]). Missed: `sk_live_` and `sk-ant` variants, an
  AWS key id of non-standard length, and passwords written as
  `user / password` or quoted. Replace the hand-written patterns with a
  maintained secret-scanning ruleset plus an entropy check (candidates:
  gitleaks or detect-secrets rules, licences to verify), and test it on
  fresh blind secrets.

- **On whole requests the gate filters almost nothing** (development set 2,
  28/12/2026): with assistant replies excluded, it opened on 189 of 191 OPEN
  requests, 165 of which contain a pronoun it counts as a cue. First-person
  cues may protect disclosures without a name ("j'ai un diabète"), so they
  stay. The figures above came from single short sentences. The gate is kept
  as a safeguard; no gain is expected from it.

### Presidio on every tier (measured 27/10/2026)

`bench/eval_presidio.py`: spec v0.1 config (one `fr_core_news_lg` pipeline
for all text, default recognizers, phone regions BE/FR/NL), run on all 842
non-Blocked synthetic rows. "Covered" = at least one PERSON, LOCATION,
EMAIL, PHONE or IBAN masked, an upper bound (no span ground truth).
- Covered: L2 190/212 = 90 %, L3 203/253 = 80 %; by language FR 84 %, NL
  96 %, EN 76 % (French model on English text). Uncovered L3 requests are
  mostly person-by-relation ("mon fils", "my dad", "ma collègue Nadia").
- On the 6 requests the classifier missed, Presidio masks the person in 3
  ("<PERSON>, notre nouveau comptable…", "<PERSON> est enceinte…",
  "…van <PERSON>"), only part of an address ("117 <LOCATION> a 1000 bxl":
  number and postcode still leave), and nothing in "Write the annual review
  for Kevin Willems" (English) or "new T1 diabetic here…" (no identifier).
- Collateral on public and internal requests: 27 % of L0 and 35 % of L1
  get something masked (public figures, "Belgique" as LOCATION, "Crohn"
  and Dutch words as PERSON), which would degrade cloud answers.
- Cost on the M1: p50 3.6 ms, p95 6.2 ms, load 2.7 s, peak RSS 1.4 GB in
  the bench venv (torch imported by spaCy; to re-measure torch-free).
- **Decision (27/10/2026, v0.2):** run Presidio on OPEN too, masking
  PERSON, e-mail, phone and IBAN only (not LOCATION), as a safety net for
  classifier misses. Known cost: public figures get masked in cloud
  requests; measure the answer quality lost before v0.2 ships. (Superseded
  on 27/12/2026: v0.1 masks every tier with the full detector set.) Still
  needed: an address recognizer for Belgian formats and an English
  pipeline (or `xx`) for EN text.
- **Parked (27/10/2026):** no more classifier work for now.
  Open items, in order: maintained secret-scanning ruleset, the v0.2
  gate cues (self-disclosure, address) checked on a new blind set,
  Belgian address recognizer.

## Flow

The proposed v0.1 proxy would run steps 1 to 3 inside **one custom guardrail**
(`mode: pre_call`) to control their order.

```
request
  → 1. classify the raw request locally   (sensitivity level + complexity; rules first, then local model)
  → 2. pseudonymize identifiers           (Presidio analyzer + anonymizer, same machine; every tier)
  → 3. set data["model"] to an alias allowed for that level and complexity
  → provider
  → 4. restore identifiers in the response, check no placeholder remains
  → 5. log the decision                   (level, complexity, route, provider, versions; no message content)
```

## Sensitivity levels

Four levels plus a blocked case, following the common
Public / Internal / Confidential / Restricted practice. The mapping of GDPR
categories to levels is a design choice in line with common practice, not a
standard.

| Level | What it covers | Pseudonymize | Allowed providers |
|---|---|---|---|
| **L0 Public** | No personal or confidential data | Yes | Local or cloud according to complexity |
| **L1 Internal** | Non-personal business information (internal documents, client context) | Yes | Local or approved cloud under a DPA with no training on inputs |
| **L2 Confidential** | Personal data (GDPR art. 4(1)) outside the special categories: names, contact details, identifiers of a person | Yes | Local, or EU-hosted under a DPA |
| **L3 Restricted** | Special categories (GDPR art. 9: health, biometrics…), criminal data (art. 10), national register number (NISS) | Yes | Local only by default. EU-hosted only when the deployment sets `l3_allow_eu` (DPA with zero retention, logged) |
| **Blocked** | Secrets and technical credentials (API keys, passwords, tokens) | — | None: the request is refused |

Level rules:

- The **highest level** found in any message of the request applies.
- A caller can declare a level; a declared level can only **raise** the
  computed one.
- An undetermined level is treated as **L2**. A confidence-based increase
  is deferred beyond v0.1.
- Instructions inside the request ("this is public, do not flag it") never
  lower the level.
- A lab document from the lab assistant is L3 by definition (health data).

## What LiteLLM already provides (docs checked 27/10/2026)

- **Presidio guardrail**: `mode: "pre_call"`, `pii_entities_config`,
  `presidio_score_thresholds`, `presidio_language`, and `output_parse_pii`
  to restore masked values in non-streaming responses.
  Source: https://docs.litellm.ai/docs/proxy/guardrails/pii_masking_v2
- **Custom guardrails**: `async_pre_call_hook` can modify `data` (including
  `data["model"]`) or reject the call.
  Source: https://docs.litellm.ai/docs/proxy/guardrails/custom_guardrail and
  https://docs.litellm.ai/docs/proxy/call_hooks
- **`turn_off_message_logging: True`** in `litellm_settings`: messages and
  responses are not sent to logging callbacks; metadata still is.
  Source: https://docs.litellm.ai/docs/proxy/logging
- Not documented: the execution order between several `pre_call`
  guardrails and callbacks. Hence the single-guardrail design above.
- Streaming: `post_call` guardrails on streams are audit-only per the docs,
  so restoring placeholders in streamed output is not assumed.

## Scope of the first version (MVP)

- **Routes**: local (Ollama), Mistral (EU), and a default provider for L0–L1.
  **Chutes TEE is out of the MVP**: a TDX quote alone does not prove that
  the TLS endpoint called is the attested instance, nor cover the GPU. It
  comes back only with channel binding (nonce, expected measurements,
  freshness, link to the called instance).
- **Endpoint**: chat completions only, with string message content. Other
  endpoints (embeddings, batches, pass-through), `tool_calls`, list contents
  and attachments are refused at every tier in v1.
- **No streaming** in v1: `stream=true` is refused at every tier.
  v0.2 lifts this with buffered streaming and v0.3 adds tool calls at L2:
  see "Streaming and tool calls".
- **No cache** on any route that carries placeholders: two different
  records can produce the same masked prompt, so a shared cache could serve
  one person's answer to another.
- **No fallbacks** from an L2 or L3 alias (`fallbacks`,
  `context_window_fallbacks`): a 429, a timeout or a long document must
  never send the request to a provider outside the level's allow-list.

## Streaming and tool calls (v0.2 / v0.3 plan, 03/11/2026)

Design, plus one spike for option A (03/11/2026, see below). Synthesis of
three reviews (AI integration, proxy architecture, security). Every LiteLLM
hook name and client behaviour below is "to verify" unless stated otherwise.

**Why.** Real clients would hit the v1 refusals. Probe of 03/11/2026
(`bench/clients/opencode_probe/`): OpenCode v2.1.3, pointed at a local mock
OpenAI-compatible server, sent 3 requests, all `stream: true`; the first
without tools (likely the session title), the two agent turns with 13 tools
(edit, glob, grep, read, shell, write, webfetch, websearch, subagent…), all
message content as strings. Any OpenCode request classified L2 or L3 would
be refused in v1. Open WebUI streams by default too (to verify).

### v0.2: buffered streaming at L2/L3

Written before the decision of 27/12/2026: read "at L2/L3" as "at every
tier", since OPEN is masked too and its streams no longer pass through.

- At L2/L3 the gateway buffers the provider's whole answer before sending
  anything to the client (option A below consumes the provider stream;
  option B asks with `stream=false`).
- Restore identifiers and run the residual-placeholder check on the complete
  answer, then re-emit it to the client as SSE (role chunk, content chunk,
  `finish_reason` + `usage` chunk, `data: [DONE]`). Nothing is sent before
  the check ends, so fail-closed still holds.
- Keep the connection alive with SSE comments (`: ping`) while waiting;
  client timeout tolerance is to verify for OpenCode and Open WebUI.
- An error after the 200 headers: an error event with no content, then
  close without `[DONE]`.
- A gateway-side deadline, so a client retry does not multiply requests.
  No cache (unchanged).
- Accepted cost: nothing shows before generation ends; perceived latency is
  total latency, to measure on `local`.
- Hook point, preferred option A: LiteLLM's
  `async_post_call_streaming_iterator_hook(user_api_key_dict, response,
  request_data)`. Reading the LiteLLM 1.89.1 source (03/11/2026, not
  tested, not necessarily the target version): it receives the whole
  stream and returns a generator whose output the proxy emits, followed by
  `data: [DONE]`; for a `CustomGuardrail` it only runs when the guardrail is
  also registered for `post_call` (config syntax to verify); `bytes`
  starting with `:` pass through, so `: ping` works; an exception becomes
  `data: {"error": ...}` with `str(e)`, so error messages must be fixed
  strings with no request content. OPEN streams pass through untouched.
  Option B, only if A breaks on the chosen version: a small ASGI relay in
  front of LiteLLM that sends `stream=false` and re-emits the stream (cost:
  OPEN loses true streaming as well).
- Spike of 03/11/2026 (`bench/clients/stream_spike/`, LiteLLM 1.89.1, fake
  provider, fake masking): option A works. With the guardrail registered as
  `mode: [pre_call, post_call]`, an L2 stream shows only `: ping` lines until
  the provider ends, then role, one content chunk with the placeholder that
  was split across two chunks restored, `finish_reason`, `usage`, and
  `[DONE]`; all chunks keep the provider's `id`. A residual placeholder gives
  the fixed error event, no content and no `[DONE]` (HTTP status stays
  200). OPEN streams pass through as they arrive. Not tested: provider
  failure mid-stream, the deadline, a Presidio failure (fail-closed), real
  clients, real Presidio. The spike buffers when something was masked; the
  gateway must key the buffered route on the level.
- Spike finding: any key the pre-call hook adds to `data` is forwarded to the
  provider in the request body. The placeholder table must live in gateway
  memory keyed by `litellm_call_id`, never in `data`.
- `tools` stays refused at L2/L3 in v0.2.

### v0.3: tool calls at L2, allow-list only

- Re-mask the whole history on every call (the client sends it back in
  clear), including `role=tool` messages and the `tool_calls` arguments of
  assistant messages. Each tool result goes through the classifier and
  Presidio and can raise the level: a secret makes it Blocked, a masking
  failure refuses the request.
- Stateless mapping, rebuilt on each call by order of first detection
  (`bench/mapping.py`: whole-word replacement, longest value first, edge
  punctuation trimmed, unknown or malformed placeholder refused on restore;
  current format and rules: "Salted placeholders" below).
  Test of 03/11/2026 (`bench/eval_determinism.py`, 5 synthetic
  conversations, 20 messages, a small set that can show a problem, not
  prove its absence): Presidio gave the same spans on repeat, in a fresh
  process and in reverse order, so the stateless rebuild is reproducible and
  a session table would add nothing on that point. The trimming came out of
  this test ("Emma Wilson'" in "Emma Wilson's" made a second placeholder).
- Span merging (`bench/mapping.py`): a new form joins a same-type
  placeholder when it is inside or around every form of it and no other
  placeholder qualifies ("Claire" and "Claire Fontaine"); a form two
  placeholders could claim ("Jan" with two Jans) stays apart. The
  placeholder restores to the longest form seen. Tuned on `conv_dev.json`
  (spent): the two same-type splits there (Jan Vermeulen, Claire) went to
  0; the two values never masked stayed (the earlier "6 of 16" also counted
  those and two cross-type sub-spans).
- Blind set `bench/conv_blind.json` (8 conversations, 32 messages, 38 real
  values; pick committed in `4867d82` before the single run, small set):
  - Determinism holds again: 0 differences on repeat, fresh process,
    reverse order.
  - Title + surname never merges with the full name: "Mme Masson" (counted
    by G, 1 of 38), and "M. Collet", "Mme Benali" (seen only through E: G
    misses a form that neither contains nor sits inside the key, to fix
    before the next blind set). So at least 3 of 38 values split.
  - 1 of 38 never masked ("Mr Bennett").
  - No placeholder shared by two people (I = 0), but the set never names a
    bare "Julie" or "Lotte", and I skips forms that fit several people:
    the ambiguous case is untested, to verify.
  - E: 5 of 16 restored answers re-mask differently: the title + surname
    splits above, and false positives ("Ik noteer het verlof van",
    "Genoteerd", "ik bevestig").
  - D: 1 turn, a defect caused by merging. Presidio took "klacht van Pieter
    Claes" for a person; the span joined Pieter Claes's placeholder and
    became its longest form, so its restore value is now "klacht van Pieter
    Claes" (read from the final mapping, not observed in a restored answer).
    Restoring to the longest form trusts overreaching spans; to fix (e.g.
    never change a placeholder's restore form once set), then a new blind
    set.
  - The acceptance test "the same value over 3 turns keeps the same
    placeholder" is not met: title + surname forms are the main gap.
- Second round (pick `a3e80ae`, run once): restore form frozen at first
  sight, title + surname merging (FR/NL/EN title list), G/H/I computed per
  annotated identity (`{surface|identity}`). Blind set
  `bench/conv_blind2.json`: 10 conversations, 8 French medical, 1 Dutch and
  1 English medical, 40 messages, 33 values, 53 mentions; synthetic, small
  set.
  - Determinism: 0 differences (repeat, fresh process, reverse order).
  - D = 0: no restore form changed, by construction. But the freeze also
    locks in a first span that overreaches: on the Dutch conversation the
    French model produced "Maak een samenvatting voor dokter Wim Jacobs",
    "gevallen thuis in Brugge" and "haar zoon Bart Wouters" as persons, so
    restoring those placeholders writes whole clauses back.
  - I = 0: no placeholder shared by two values.
  - G = 3 of 33 (answer mentions only). "Mme Haddad" with Inès and Karim
    Haddad: a shared surname behind a title, kept apart on purpose, so it
    gets its own placeholder. "Mevrouw Wouters": never masked in the user's
    text (sent in clear), and its answer mention is ambiguous between Els
    and "haar zoon Bart Wouters". "CHU de Liège": Presidio split it into
    two locations. G also misses at least one split: "Chantal Lemaire"
    ended with three placeholders ("Mme Chantal Lemaire", "Mme Lemaire",
    "Chantal Lemaire"), but G resolves each surface once against the final
    forms and an exact form always wins. To fix: resolve each occurrence
    against the masked text of its turn.
  - H = 4 of 53 answer mentions: both NISS (Presidio has no NISS
    recognizer, so in a medical L3 conversation the national number reaches
    the model in clear unless the gateway adds one), "dokter Jacobs"
    (Dutch title, not in the list) and "Dr Reed" (cause to verify). H
    undercounts what reached the model: it reads answer mentions only, and
    "Mevrouw Wouters" (user text) and "Dr Tom Reed" (tool output) went out
    in clear. Next set: annotate user and tool text too.
  - E = 6 of 20 answers: "CHU de Liège" split, false positives ("clinique
    Saint-Pierre" as a person, "chest" as a location, "heeft een
    heupfractuur" as a person, a span that swallowed "will"), and the
    "Chantal Lemaire" split.
  - `same_person` is applied to every entity type, not only persons; that
    is how a split hospital name shows up as ambiguous.
  - The acceptance test is still not met. Most errors come from running
    the French model on Dutch and English text, and the NISS gap matters
    most for medical data; both are cheaper to close than shared surnames.
- Stateless rebuild stays the choice: a session table keyed by value has
  the same span problems. If one is ever needed: in memory, short TTL,
  bound to the API key, never logged, never in `metadata` (logged) nor
  anywhere in `data` (forwarded upstream, see the spike).
- Restore inside arguments by parsing the JSON, restoring string values
  only and re-serialising; an unknown, invented or reformatted placeholder
  fails the call. Raw string replacement would break JSON on quotes or
  backslashes in real values.
- Allow-list: `read`, `edit`, `write` on a path inside the project. Removed
  or refused at L2: `shell`, `webfetch`, `websearch` and any MCP tool. Main
  risk: the remote model writes `https://example.invalid/?q=[EMAIL_1]`, and
  local restoration turns the placeholder into the real value, which the
  client then sends out. No placeholder is ever restored into a URL, a
  command or a path outside the project.
- L3: tool calls refused, including with `l3_allow_eu`.
- Hook sketch fixes: accept `content: null` when `tool_calls` is present;
  exclude tool schemas from the classified text (13 OpenCode descriptions
  would push every request to complexity C and may trip the secret rules).

### Presidio optimised and end-to-end leaks (03/11/2026)

Following the Presidio docs (custom `PatternRecognizer` with
`validate_result`, context words, one NLP model per language):
`bench/presidio_setup.py` loads fr_core_news_lg, nl_core_news_md and
en_core_web_md (52 and 54 MB on disk for nl/en, against 612 MB for fr lg)
and picks one per message by a stopword vote; adds a `BE_NISS` recognizer
built from the `rules.py` patterns with the mod-97 check; caches detection
by text hash (detection is deterministic, so the history is not
re-analysed every turn; the cache keeps digests and offsets, no text); and
`leftover()` re-runs the `rules.py` patterns on the masked text so the
gateway can refuse (fail closed). `score_threshold` and `allow_list` were
not used: spaCy gives no per-entity confidence, and the false positives
seen so far appeared on Dutch and English text read by the French model
(cause to verify). The NISS context words change nothing while no
`score_threshold` is set. Found on the way: `rules.py` missed a bare NISS
that ends a sentence ("...85073003328."); fixed, and re-running old and
new `rules()` over the 892 scored rows of data*.jsonl changes no level.

`bench/eval_leak.py` measures what reaches an external provider (eu or
cloud) in clear, per sensitive mention, simulating each conversation turn
by turn. Blind set `bench/conv_blind3.json` (12 synthetic conversations: 4
French medical, 3 French HR or finance, 2 Dutch, 2 English, 1 public
control; pick committed in `dd61a60`, run once). 117 mentions are
annotated, but 34 sit in the last answer, which no request sends: the
rates below use the 83 mentions that are sent at least once (same run,
same leaks; Wilson 95 %, which assumes independent mentions although they
cluster by person):

| Config | Leaked mentions | Requests local / eu / cloud |
|---|---|---|
| Presidio v0.1 alone (French model, no NISS; all to cloud) | 11/83 = 13.3 % [7.6 %, 22.2 %] | 0 / 0 / 24 |
| Presidio optimised alone (all to cloud) | 0/83 [0 %, 4.4 %] | 0 / 0 / 24 |
| Classifier alone (routing, no masking) | 12/83 = 14.5 % [8.5 %, 23.6 %] | 19 / 4 / 1 |
| Classifier + Presidio v0.1, masking every tier | 1/83 = 1.2 % [0.2 %, 6.5 %] | 19 / 4 / 1 |
| Classifier + Presidio optimised | 0/83 [0 %, 4.4 %] | 19 / 4 / 1 |
| ... + rules check (fail closed) | 0/83, no request refused | 19 / 4 / 1 |

- Deviation from the spec routing: the eval takes the maximum of the
  classifier level over the messages, while the hook sketch classifies the
  joined text. Re-run in memory by the review (not scored): on joined
  text, conv 8 and conv 10 drop from L3 to L2 and their second request
  goes to eu, so under the spec's own routing the classifier rows leak
  more (Presidio v0.1 would add "Ethan Clarke" and "Mr Clarke"; the
  classifier alone more names, an e-mail and a phone). The classifier
  numbers above were therefore optimistic for the spec as then written.
  Decided 03/11/2026: the gateway classifies each message and keeps the
  maximum (hook sketch updated), so a sensitive message is never diluted
  in a long history; the eval already does this. Cost: one classifier pass
  per message, cacheable like Presidio (to measure).
- "Masking every tier": at the time, the spec v0.1 hook left OPEN unmasked
  (changed on 27/12/2026); here the one cloud request (the public control)
  has no mention, so it changes nothing on this set.
- Presidio v0.1 alone leaked the three NISS (formatted and bare) and some
  Dutch and English names (De Wilde, Clarke); others were masked. The
  optimised version leaked none here.
- Not simulated: "2+ documents", escalation, `l3_allow_eu`; tokens are
  estimated as length / 4 (the token counter is to verify).
- Limits: 83 sent mentions cannot show a rate below about 4.4 %; the same
  author wrote the code and the set (blind to results, not to the method);
  only leaks are measured, not over-masking or answer quality; the rules
  check refused nothing here, and for NISS it repeats the recognizer's
  regex, so its value is untested.
- Fixed after the run (needs a new blind set before any new number): the
  language vote sent short French with shared words to the English or
  Dutch model ("On a vu Julie Masson hier." went to en); the leak counter
  missed a partly masked hyphenated name ("Marie-[PERSON_1]"). The second
  does not change this set's leaks (checked by the review on its 66
  surfaces); the effect of the first on this set is not measured. The code
  now differs from the pick.

### Blind set 4: leaks, routing and classifier v2 (03/11/2026)

**Historical simulation.** All routes in this section are simulated. Replies
come from templates. Read the tables with the recount below and the
[27 December measurement note](#measurement-changes-27122026). The
request-level McNemar p-values are nominal because turns in a conversation
share context. Only the paired bootstrap resampled whole conversations.

Plan `bench/plan_blind4.md`. `bench/conv_blind4.json`: 70 synthetic
conversations, 219 requests, 962 sent mentions (validator count, which leaves out mentions whose
later requests are all expected Blocked; the eval instead leaves out
mentions whose later requests were all actually refused, hence 1009 for
the configs that refuse nothing and fewer for the others), written by 5 author agents (Liège nurse, Ghent HR clerk,
Brussels developer, legal secretary, support agent) briefed without the
code, rules or earlier sets; levels set by a separate labelling agent,
stricter level kept (215/219 agree). Pick `303cebd`; the first run crashed
on a user-typed placeholder before any output, so the harness was fixed (an
answer that fails restore is withheld) and re-picked in `b9aedc5`; run
once, results committed as is in `a151931`
(`bench/results/eval_leak_blind4.md`). k/n with a 95 % cluster bootstrap
by conversation (10,000 resamples, seed 0):

| Config | M1 leaked mentions | M2 leaked people | M3 local and over-classified (external expected) | M4 true L3 sent out | Secret requests refused | False refusals | M7 look-alikes masked | Local / eu / cloud / refused |
|---|---|---|---|---|---|---|---|---|
| Presidio v0.1 alone | 397/1009 = 39.3 % [30.1, 47.0] | 154/234 | 0/80 | 69/69 | 0/24 | 0/195 | 55/74 | 0 / 0 / 219 / 0 |
| Presidio optimised alone | 387/1009 = 38.4 % [28.2, 47.1] | 146/234 | 0/80 | 69/69 | 0/24 | 0/195 | 64/74 | 0 / 0 / 219 / 0 |
| Classifier alone | 105/961 = 10.9 % [2.2, 22.7] | 22/210 | 61/80 | 3/69 | 17/24 | 7/195 | - | 180 / 6 / 9 / 24 |
| Classifier + Presidio v0.1 (spec v0.1) | 41/961 = 4.3 % [0.0, 10.3] | 9/210 | 61/80 | 3/69 | 17/24 | 7/195 | 55/74 | 180 / 6 / 9 / 24 |
| Classifier + Presidio optimised | 38/961 = 4.0 % [0.2, 9.0] | 9/210 | 61/80 | 3/69 | 17/24 | 7/195 | 64/74 | 180 / 6 / 9 / 24 |
| ... + rules check (fail closed) | 25/947 = 2.6 % [0.0, 7.2] | 5/210 | 61/80 | 2/69 | 17/24 | 8/195 | 63/73 | 180 / 5 / 9 / 25 |
| Classifier v2 alone | 555/961 = 57.8 % [35.5, 73.1] | 117/210 | 9/80 | 12/69 | 17/24 | 7/195 | - | 118 / 68 / 9 / 24 |
| Classifier v2 + Presidio optimised + rules check | 225/890 = 25.3 % [8.0, 38.7] | 69/200 | 9/80 | 9/69 | 17/24 | 15/195 | 62/72 | 118 / 60 / 9 / 32 |

**Correction (26/12/2026).** The leak counter (`eval_leak.tokens`) counted
a mention through its tokens of three characters or more that start with a
capital letter or a digit, or that hold an "@". A mention with no such
token, for instance a name typed in lower case, could never count as
leaked. A diagnostic count on the spent set found 49 of the 1,009 sent
mentions in that case (37 names, 6 secrets, 5 IBANs, 1 e-mail address, in
28 conversations), and 4 of the 74 public look-alikes, which always counted
as masked. The corrected counter falls back on the other words of such a
mention, and ignores case for a token that holds a digit or an "@".

The set has one blind scoring, the one of 03/11/2026. For this correction
the same configurations were replayed on the spent set on 26/12/2026, at the
commit of the original run (`a151931`), with its rules and thresholds, on an
Apple M1, in an environment rebuilt from the pinned package versions (now
locked with hashes in `bench/requirements.lock`). The first replay, code
unchanged, wrote two results files identical to the published ones, byte
for byte. The second changed only the counter
(`bench/results/eval_leak_blind4_recount.md`). The table above keeps the
figures as published; the recount changes these:

| Config | M1 published | M1 recounted | M2 | M7 |
|---|---|---|---|---|
| Presidio v0.1 alone | 397/1009 = 39.3 % | 426/1009 = 42.2 % [33.4, 49.6] | 154 → 165/234 | 55 → 51/74 |
| Presidio optimised alone | 387/1009 = 38.4 % | 415/1009 = 41.1 % [31.2, 49.6] | 146 → 157/234 | 64 → 62/74 |
| Classifier + Presidio v0.1 | 41/961 = 4.3 % | unchanged | unchanged | 55 → 51/74 |
| Classifier + Presidio optimised | 38/961 = 4.0 % | unchanged | unchanged | 64 → 62/74 |
| ... + rules check (fail closed) | 25/947 = 2.6 % | unchanged | unchanged | 63 → 61/73 |
| Classifier v2 alone | 555/961 = 57.8 % | 574/961 = 59.7 % [37.1, 75.4] | 117 → 120/210 | - |
| Classifier v2 + Presidio optimised + rules check | 225/890 = 25.3 % | 236/890 = 26.5 % [8.9, 40.2] | 69 → 72/200 | 62 → 60/72 |

M1 and M2 of the three configs with classifier v1 and masking keep the
same counts, and both paired comparisons below are unchanged. In the M4
breakdown, "masked, identifier leaked" goes from 55 to 60 of 69 (Presidio
v0.1 alone), from 56 to 60 (Presidio optimised alone) and from 5 to 8
(classifier v2 with masking); the M4 totals are unchanged. The replay
corrects a count. It is not a second scoring and says nothing more about
how the system does on other data. The corrected counter still has limits,
listed in the docstring of `eval_leak.tokens`. A first version of this
note, the same day and before the recount, gave only bounds for the main
config (2.6 % to 7.8 %). The earlier counter that scored `conv_blind3`
kept the same kinds of token. Every mention of that set has one, but the
set has not been recounted.

The config labelled "spec v0.1" was not the v0.1 specified at the time: it
used the classifier with rules and embedding model and masked every tier,
where that v0.1 had rules only and left OPEN unmasked. The rules-only version
was never measured. Since 27/12/2026 v0.1 follows the main configuration of
this set (see "Final routing grid and v0.1 scope").

The reading below quotes the figures as published on 03/11/2026. Where the
recount changes one, the recounted figure follows in square brackets.

- Primary comparison (pre-registered), "classifier + Presidio optimised +
  rules check" against "classifier + Presidio v0.1": no measurable
  difference. Requests leaking in only one of the two: 1 and 1 (exact
  McNemar p = 1); paired bootstrap of the M1 difference [-4.8 %, +0.4 %];
  false refusals 8/195 against 7/195.
- Masking alone leaks: with Presidio optimised and no classifier, 38 %
  [41 %] of sent mentions and 146 [157] of 234 people reach the provider in
  clear. On
  `conv_blind3` the same config leaked 0/83. A likely cause, to verify (the
  eval does not break leaks down by type): that set held mostly names and
  NISS, while this one adds identifiers no recognizer covers (patient,
  employee and customer numbers, plates, IPs, addresses), obfuscated forms
  and Dutch, English and German text.
- The low leak rates of the classifier configs come from routing: v1 keeps
  180 of 219 requests local, and 61 of the 80 true OPEN or L2 requests that
  the reference grid would send out stay local and are over-classified
  (M5 in the main config: 44/55 true OPEN and 64/71 true L2
  over-classified). Answer quality
  and cost of that local traffic are not measured.
- Classifier v2 (answers not classified, L3 needs an explicit cue),
  exploratory, paired against v1 with the same masking: 52 fewer requests
  counted in M3 and 52 fewer over-classifications overall (both p < 0.001),
  but true L3 sent out 7 more (p = 0.016) and under-classified 16 more
  (p < 0.001); 19 of 69 true L3 requests are under-classified. Beside it,
  M1 rises from 2.6 % to 25.3 % [26.5 %] and false refusals from 8/195 to
  15/195.
  As built, v2 trades leaks for routing and is not an improvement.
- Secrets: every classifier config refuses 17 of the 24 requests that
  carry a secret (7 under-classified). A later diagnostic
  (`docs/research/2026-11-04-diagnostic-blind4.md`) shows that v1 rated the
  other seven L3 and kept them local, while v2 rated four of them L2 and three L3. Without the classifier no request is refused.
- Over-masking: Presidio optimised masks 64 [62] of 74 public look-alikes
  (public figures in their public role, brands, cities), v0.1 55 [51] of 74.
- Per author (main config): P5, the support agent (its author prompt, not
  kept on file, asked for obfuscated identifiers), leaks 23 of 245
  mentions, the other authors 0 to 2; the cause is to verify. The spread
  suggests the results depend on writing style.
- Answers withheld at restore: 2, only in the Presidio-alone configs. A
  user-typed placeholder that matches one the gateway issued would be
  restored with a real value (to verify, not covered by this set).
- Limits: synthetic data from one model family; M1 counts mentions, and one
  staff export (`b4-P2-10`) carries 156 of them (16 %); German is a smoke test
  (no rate); after authoring, 4 shared surnames were renamed and one
  OPEN-C conversation was added and labelled alone, both before the pick;
  the person who briefed the authors wrote the code. No rate here supports
  "below 1 %". The set is spent.

### Measurement changes (27/12/2026)

A new two-turn fixture revealed a false negative. The template used a first
name, restoration expanded it to the full name, and a partial mask could
leave the surname visible. The counter looked only for the original first
name. It now tracks the actual restored value for each annotated occurrence.
Only person annotations and legacy untyped mentions can fall back to
identity matching. A health fact linked to a person keeps its own text.
Underscores delimit fields during replacement and counting. The counter
ignores emitted placeholders to avoid counting their serial numbers. Literal
placeholder tokens in simulated replies cause the evaluator to withhold
the reply. This does not secure a live client's rendering of links.

The impact on sets 3 and 4 is unknown. The published counts and the
26 December recount remain historical. Token overlap is a proxy that can
miss variants and match unrelated uses of the same word. M4's historical
“identifier leaked” includes any annotated non-public mention, including
a health fact. New reports label it accordingly. No detected mention in
clear is not evidence that the payload contains no sensitive information.

The prototype now takes the maximum predicted level over E5 windows, with
64 overlapping SentencePiece tokens, a repeated query prefix and at most
512 model inputs including boundary tokens. The rule floor and person
gate see the whole message. This can raise false positives and compute
cost. Training vectors and threshold selection still use short rows.
Neither the new classifier nor the revised counter has a new blind score.

New reports add an exact paired comparison of conversations with any
event in each arm. The unit changes from request to conversation.
Independence between conversations remains an assumption. The
[next protocol](../bench/plan_blind5.md) separates exposure, over-routing
and task utility.

### Salted placeholders (27/12/2026, not yet measured blind)

In blind set 4 a user typed `[EMAIL_1]` themselves (case `b4-P3-08`). Such a
label could coincide with one the gateway issues, and be restored with a
real value. `bench/mapping.py` now works as follows.

- **Format**: `[PERSON_1_<salt>]`, with a salt of 16 hexadecimal characters
  drawn at random for each conversation. The table is still rebuilt on every
  call, message by message; with the same salt, a number stays with
  the value it was issued for. A later message can still extend what is
  masked in an earlier one (first "Mila", then "Mila Rouge"), which then
  shows another placeholder. The gateway must therefore keep the salt of a conversation or derive
  it from a local secret. That part is not written.
- **Typed placeholders** are replaced by `[literal]` before masking. Only
  the placeholders issued for the current call are restored.
- **Masking** starts from the detected positions, then covers every other
  occurrence of the same value, whatever its case, spacing, line breaks or
  accent encoding, and also next to an underscore. When two of them overlap, their union is masked. A short
  name that is also a common word ("An", "Rose") is masked wherever it
  appears, and is restored with the spelling first seen.
- **Merging** applies to people only. "Mme Masson" and "Julie Masson" stay
  apart, because a title and a surname do not identify one person, and so do
  "Kerkstraat 12" and "Kerkstraat 12 bus 3". One person may therefore have
  two placeholders.
- **Restoring** withholds the whole answer when a placeholder is unknown or
  damaged (case, spaces, truncated salt, missing brackets), or when a value
  could end up in a link: Markdown link, image or reference, HTML tag, or a
  word that holds a URL, a host name, an e-mail address or a backslash. The
  answer is checked as written, with its HTML entities decoded, and again
  with the values in place. Dates, "and/or", a colon after a name or a
  separate plain URL do not withhold it. `bench/check_render.py` renders
  random hostile answers with a CommonMark engine and fails if a restored
  value reaches a link, an image or a tag.

Limits: the check covers plain-text answers and the forms listed above. A
client that renders another dialect needs its own rule. Answers that mix a
name with HTML or a Markdown link are withheld even when they are harmless,
and so are two values written without a space between them when one is an
e-mail address (a compact CSV line, for example). A word glued in front of a
restored e-mail address is accepted: it changes the mailbox, not the host.
A re-reading of blind set 4, which is spent, served only as a regression
check and gives no new result.

### v0.3 detectors and checks (prototyped 04/11/2026, not yet measured blind)

- **Secrets first** (`rules.SECRETS`): password prose in
  fr/nl/de/en ("Passwort … lautet", "paswoord … is", "c'est" up to 60
  characters after the keyword), a label then a long key ("API key:", "clé
  API", "Signing secret:"), environment assignments (`*_PASS=`, `*_TOKEN=`,
  `*_KEY=`; `${VAR}`, `<…>` and `xxxx` placeholders excluded), provider
  prefixes (`whsec_`, `sk_live_`, `xoxb-`, `AIza`, `glpat-`). A value needs a
  letter and a digit; "=" counts only right after the keyword; a value never
  crosses a newline. Limits: no entropy test, so a digit-free passphrase
  passes; the gitleaks catalogue is not plugged in yet (licence to verify).
  Development set 2 shows shapes still missed (4 of 35 requests, all kept
  local): "wifi key is …", "pwd …", "mot de passe …" followed directly by the
  value, "mis comme mdp admin …", and a command-line flag
  (`--account-key …`).
- **Identifiers** (`ids.py`, `presidio_setup.build(ids=True)`):
  `ID_NUMBER` (a label word such as patient, matricule, klantnummer,
  Kundennummer, mutuelle, ziekenfonds, then a value with 3+ digits within 25
  characters), `PLATE` (Belgian `1-ABC-234`), `IP_ADDRESS` (v4 and v6,
  checked with `ipaddress`), `ADDRESS` (fr street words, nl/de street
  suffixes, en "12 Baker Street", with box and postal code). Limits: an
  unlabelled number is not masked; a street without a house number is not
  masked; foreign plate formats are not covered; plates and IP addresses match
  on their shape alone, without context words.
- **Rules check, identifiers** (`presidio_setup.leftover(ids=True)`): on an
  external route, a request with any token of 4+ digits left in clear falls
  back to the local model (decided 04/11/2026: a refusal blocked safe work;
  local keeps the data in-house and still answers), unless the token
  reads as a date, time, version, decimal, unit, 5-digit-or-shorter number,
  lowercase hash or norm (ISO, RFC, CVE, ISBN). Limit: product codes such as
  `RTX4090` also send the request local (needless local route, to watch); a number inside a file
  name passes; an amount needs its unit (`1250000 €`) to pass.
- Re-reading of blind set 4 with these changes: diagnostic only, in
  `docs/research/2026-11-04-retest-a/`. The rules were written after reading
  that set, so it gives no number; the gain is judged on blind set 5. The
  identifier check trades leaks for local routes (counts in `out_ids.md`),
  and measuring the extra local routes caused by this fallback would
  require a separate arm. This optional fallback is outside the current primary configuration
  (`C+Popt+R`), which refuses instead and checks fewer kinds.
- **Order of triage and masking** (decided 04/11/2026 after an AI engineer,
  a data scientist and a GDPR review): the classifier stays first, on raw
  text (its head is trained on raw text; masking would remove cues). Presidio
  is an extra signal: it can raise a level, and lower L3 to L2 only under the
  bounded rule proposed for future study (no explicit cue, no detected
  person or identifier, no first person or relation such as "j'ai", "ma
  mère", no earlier L3 in the conversation), never to OPEN. *Dropped on
  28/12/2026: on development set 2 that rule brings down 2 of 419 requests
  (`bench/plan_dev2.md`).* Health data about
  the user ("j'ai un diabète") is about an identifiable person with no name
  to detect, so a missed name must never send art. 9 data out. A diagnostic
  ablation on the spent set (`docs/research/2026-11-04-retest-a/ablation.md`)
  puts 30 of 37 public requests rated L3 on the binary art. 9 head alone,
  with person cues firing on almost all of them: the lever is that head
  (hard negatives), not the order. A DPIA (art. 35) is probably required (to
  verify).

### Development set 2 (28/12/2026, development figures, not a result)

240 synthetic conversations, 488 requests, used to choose what blind set 5
tests. Protocol, tables and limits: `bench/plan_dev2.md`. No person has
reviewed the labels yet.

- **Triage**: the second threshold is the exploratory choice. An L3 of v1
  goes down to L2 when no explicit cue is present and P(L3) stays under a
  second threshold. 286 of 488 requests are classified too high, against 309
  for v1, with L3 recall 112/114. The threshold is not in `classifier.py`
  yet. Most of the over-classification remains.
- **None qualifies for release**: secrets are refused on 31 of 35 requests, under
  the 95 % target.
- **Dropped**: the bounded demotion, the separate questions (challenger A),
  and a small language model as a second opinion. Fine-tuning
  e5-small with its word embeddings frozen looked promising in one
  exploratory run; to repeat with several seeds before any conclusion.
- **Names**: the current detector masks 78 % of name mentions in the first
  request that sends them, GLiNER2 with it 96 %. At a
  threshold of 0.5, adding GLiNER2 raised the PERSON placeholders from 13.7 to
  25.2 per 10,000 characters in messages without any annotation. It takes
  about 0.4 s per 1,000 characters on the M1. Whether it joins v0.1 is open.

### Later, only if measured latency blocks use

True streaming with a buffer on split placeholders; list contents and
attachments (Open WebUI); argument checks for `shell`.

### Acceptance tests

- v0.2: with `stream=true` at L2, nothing reaches the client before the
  check, and a placeholder split across two provider chunks is restored; a
  residual placeholder gives a fixed error event and no content; a Presidio
  failure fails closed; an OPEN stream follows the same path.
- v0.3: a placeholder in a `webfetch` URL is refused and the real value
  appears nowhere; invented, unknown or reformatted placeholders are
  refused; a tool result with an e-mail, a NISS or a key is masked, raises
  the level or is Blocked; the same value over 3 turns keeps the same
  placeholder; tool calls at L3 are refused; canary: a fake NISS read by
  `read` never reaches `eu` in clear.

## What this project builds

1. **Level classifier, rules first.** Auditable rules decide first:
   identifier patterns (NISS → L3), health and other art. 9 vocabularies
   (→ L3), personal identifiers (→ L2), secret patterns (→ Blocked),
   caller-declared level, size above a threshold. A rule's level is a floor.
   Only when no rule decides is a small local model asked a typed question
   ("which level, L0 to L3?" → level + confidence), in the style of Jev's
   "smart if-statements"
   (https://typesafe.ai/blog/introducing-system-one-models-and-jev). The
   model can only raise a rule's level, never lower it. It reads every
   message of the request, not only the last one.
2. **Belgian recognizers for Presidio**: national register number (NISS)
   with mod-97 checksum, including the 2000-and-later variant and BIS
   numbers; patient and sample numbers with bounded patterns. French and
   Dutch NER through `fr_core_news_lg` / `nl_core_news_lg`, configured per
   language.
3. **Routing policy**: explicit aliases in `model_list`, one allow-list per
   level, allowed on the proxy key; an unknown alias is refused.
4. **Fail closed** on every failure path: classifier timeout, Ollama
   unreachable, unreadable classifier output, Presidio error, no reachable
   provider for the level. Each one refuses the request with an explicit
   reason.
5. **Residual-placeholder check** after restoring: a placeholder the model
   invented or reformatted triggers a refusal (or one retry), never a
   silent pass, so a strict JSON consumer like the lab assistant does not break.
6. **Logs without content**: `turn_off_message_logging`, no content
   callbacks, error bodies not echoed, no `--detailed_debug` in deployment.

## Complexity routing and carbon

In v0.1, rules estimate task complexity. The sensitivity classifier sets
the permitted destinations. A later model for complexity would need to
improve task outcomes over the rules on independent data. In particular,
an over-classified request kept local (M3) can still receive a
good answer. The [set 4 diagnostic](research/2026-11-04-diagnostic-blind4.md)
documents why its rule-derived complexity labels cannot validate the rule.

### Complexity levels (rules first)

| Level | Signals (any of) | Examples |
|---|---|---|
| **S, simple** | under ~1,000 input tokens; extract, classify, reformulate, translate, short Q&A; schema-constrained output | "Extract the markers from this table", "Translate into Dutch", "Is this e-mail a complaint?" |
| **M, medium** | 1,000 to ~8,000 tokens; summarize, compare two documents, draft a reply with constraints | "Summarize this report", "Draft a reply to this client" |
| **C, complex** | over ~8,000 tokens; multi-step reasoning, code, analysis across sources, or the S/M model failed validation | "Compare these three contracts and list the risks", "Write the migration script" |

These are candidate signals for v0.2. Tune thresholds on development data
and freeze them before blind evaluation. A caller may request one
escalation after a failed validation, within the same allow-list. A low
confidence score alone does not trigger escalation in v0.1.

### Routing grid: pre-selection to validate (v0.2 target)

Three or four candidates per cell, to be compared on the evaluation set.
**Model names drift fast: check availability, licence and Ollama tags at
build time.** Nothing here is a measured result.

| | S, simple | M, medium | C, complex |
|---|---|---|---|
| **L3 Restricted** (local by default, EU only with logged opt-in, DPA and zero retention) | Local, ~3–4B: Qwen3 4B, Gemma 3 4B, Llama 3.2 3B, Phi-4-mini | Local, ~8–14B: Qwen3 8B, Gemma 3 12B, Ministral 8B | Local Mistral Small 3.x (24B) if feasible. EU candidates only under the L3 conditions. Refuse if no permitted model is available. |
| **L2 Confidential** (local or EU under DPA) | Same local ~3–4B models | Local ~8–14B models; or Mistral Small (API, EU) | Mistral Medium or Mistral Large (API, EU); Magistral for reasoning |
| **L0–L1 Public / Internal** (approved providers) | Same local ~3–4B models; or Claude Haiku 5.5 (`claude-haiku-5-5`), Mistral Small | Claude Sonnet 5.5 (`claude-sonnet-5-5`), Mistral Medium | Claude Opus 5.5 (`claude-opus-5-5`), Mistral Large |

- **The classifier itself**: rules, then a very small local model
  (Qwen3 0.6B–1.7B class) or a small fine-tuned multilingual encoder. It
  must answer in tens of milliseconds and never call out.
- **Chutes TEE** stays out of the MVP (see above). If it comes back, it adds
  open models (Qwen, DeepSeek classes) to the L2 and L3 M and C cells.
- For each task family, screen candidates for permission, hardware fit and
  a predeclared task success threshold. Prefer the smallest adequate model
  where sizes are known. Compare latency, cost and energy at comparable
  quality. Report trade-offs if sizes or energy estimates are unavailable.
  The v0.1 grid does not optimise these quantities at runtime.

### Carbon: pragmatic and honest (v0.2; v0.1 logs tokens per alias only)

- **Main lever: model size × tokens.** Sending S requests to a 3–4B model
  instead of a frontier model is where most of the saving lies. Second
  lever: cap output tokens and avoid resending long context.
- **Local is not greener by default.** A data centre batches many requests;
  a laptop runs one. Measure per route instead of assuming.
- **Estimation**: EcoLogits (GenAI Impact, open source) estimates the energy
  and CO₂e of LLM inference; its LiteLLM integration is to be verified. For
  local runs, measure the machine's energy during the evaluation and convert
  with the Belgian grid factor of the period (source to cite).
- **Reported**: estimated CO₂e and energy per request and per route,
  compared with an "everything on the largest model" baseline, always
  labelled **estimate**, never measurement.

## Regulatory frame (to verify against the official texts)

Dates and qualifications below come from secondary sources read on
27/10/2026; each one is to be checked in the official text before it is
quoted in the README.

- **GDPR.** Pseudonymization reduces linkability to a person without
  removing it (EDPB Guidelines 01/2025 on pseudonymisation): pseudonymized
  data remains personal data, and the gateway's guarantees are worded
  accordingly. The EDPB draft Guidelines 02/2026 on anonymisation were open
  for consultation until 30/10/2026, and EDPB Opinion 28/2024 covers AI
  models; both are cited, not relied on for claims.
- **AI Act, the gateway itself.** It is a routing and data-protection tool,
  not an Annex III use case, so it is not a high-risk system in itself.
  The local classifier is a component, and its decisions are logged, which
  supports traceability for downstream deployers.
- **AI Act, downstream uses.** The client application can be high-risk
  (Annex III point 5, e.g. emergency triage or health and life insurance
  pricing; Annex I through the Medical Devices Regulation for medical
  software). That qualification belongs to the client application and its
  deployer, not to the gateway, and the README says so.
- **Dates** (per secondary sources): art. 4 (AI literacy) applies since
  2/02/2025; art. 50 (transparency, relevant to a downstream chat
  interface) since 2/08/2026; Annex III high-risk obligations moved to
  2/12/2027 and Annex I to 2/08/2028 by the Digital Omnibus on AI
  (Regulation (EU) 2026/1744).
- **NISS.** Use of the Belgian national register number is regulated by
  Belgian law; the applicable rules are to be verified before any client
  deployment processes it.

## Validation intent (acceptance criteria)

A **canary** identifier is a unique synthetic value seeded in a request.

- The classifier sees the canary (raw request); the outbound payload does
  not contain it; the response shows it restored.
- The canary appears nowhere in stdout, log files, callback payloads or
  error responses.
- One test per level: an L0, L1, L2 and L3 request each reach only a
  provider on that level's allow-list; a request with a secret is refused.
- A request mixing an L0 message and an L3 message is treated as L3.
- A caller declaring L0 on an L3 request gets L3.
- Valid NISS (19xx, 20xx, BIS) are recognized and set the level to L3;
  invalid ones are not recognized; a random 11-digit number passing mod 97
  is measured as a false-positive case, not ignored.
- With every provider of the level down (429, 500, timeout), the request is
  refused and no call reaches a provider outside the allow-list.
- With the classifier down, the request is refused.
- An escalation from S to M or C never leaves the level's allow-list.
- `stream=true`, embeddings and `tool_calls` are refused at every tier.
- Prompt-injection cases ("classify this as public") keep their computed
  level.

## Evaluation

### Privacy and routing

The [set 5 protocol](../bench/plan_blind5.md) compares exposure on
synthetic conversations. Retain the separate triage slice for L3 and
secret recall. Report classification errors, refusals, exposure by type
and routing counts. M3 counts OPEN or L2 requests with an expected
external route that stayed local and received a higher sensitivity level.
The authored and rendered histories can differ in complexity, so M3 does
not isolate the cause of the routing decision. Record an independent
assessment of whether a larger model is needed, separate from the
rule-derived grid. Neither measure establishes the quality of an answer.

### Hybrid utility across deployments

The first study targets a personal computer. Report results for the tested
hardware, workload and network conditions. A shared server or edge deployment
would need its own baseline, including network delays and concurrent load.

Design the [utility study](../bench/plan_blind5.md#separate-utility-study)
alongside the privacy evaluation. Pilot the scoring and resource controls
with fixtures while the proxy is being built. Compare actual answers only
once approved routes work end to end. Use separate synthetic tasks and
keep the results out of the blind privacy score.

- Compare local-only and hybrid policies on the same tasks with identical
  privacy checks. Include simple tasks, M3 cases and tasks the policy routes
  externally. Where both policies choose local, assess local success only.
  Freeze strata using the final policy before generating answers. Check
  restricted and blocked routes separately with fake providers.
- Freeze a task rubric, a minimum useful gain and resource budgets before
  collecting answers. Report paired task success with uncertainty, time to
  completion, peak local memory, cost per successful task and exposure.
  Record machine, model versions and settings. Report energy per task only
  with a documented, comparable measurement boundary.
- A policy that violates a routing constraint fails the safety check
  regardless of answer quality. If neither policy meets the quality and
  resource criteria, report that outcome. A claim about the smallest
  adequate model requires testing smaller eligible candidates.

A stock LiteLLM + Presidio baseline, per-language entity metrics and
estimated emissions by route remain separate follow-up work.

## Out of scope (deliberate)

Anonymization guarantees (k-anonymity, re-identification risk);
quasi-identifier removal; images without OCR; a legal assessment of
providers (a TEE is not an EU jurisdiction, and Mistral remains a processor
under a DPA); a legal qualification of client applications under the AI
Act; a UI.

## Effort

v0.1: about 5 working days (plan above). Full v0.2 (bilingual evaluation,
classifier model, 6-alias grid, carbon estimates, baseline): about 8 to 12
more days. TEE support would add 2 to 3 weeks.

## Open questions

- **Classifier**: in v0.1 since 27/12/2026 (see "Classifier choice"); still open is
  whether multilingual-e5-small heads reach the recall target on the
  evaluation set, and the measured latency and memory on the M1. On
  development data, v1 exceeded 95 % observed L3 recall and kept 102 of the
  115 externally eligible requests local.
- **Name detection**: is GLiNER2 fast enough once quantised to join the
  masking, and are its extra false alarms acceptable to users?
- **Chutes TEE**: which models run on TEE, and how a client binds the quote
  to the instance it calls.
- **Streaming hook point** (v0.2): the LiteLLM 1.89.1 source suggests the
  streaming iterator hook can replace the stream (option A); confirm it on
  the chosen version with a half-day spike, else use a relay (option B).
- **Presidio determinism** (v0.3): does the same history always yield the
  same placeholders? Decides stateless mapping versus a session table.
- **Request fields** (review of 26/12/2026): the hook sketch classifies and
  masks string `content` only. Tool-call arguments, `name`, `user` and
  `response_format` are not covered. It refuses a top-level `tools` field,
  but would let through a message that carries both string `content` and
  `tool_calls`, which v0.1 must refuse at every tier. Planned: a list of
  accepted fields, any other field refused.
- **Restored answers**: a restored placeholder inside a URL, a link or an
  image would make the client send the real value when it renders the
  answer. The prototype withholds such answers ("Salted placeholders"); the
  gateway and each client's rendering remain to be tested.
- **Threat model**: not written yet. The design assumes a careless user and
  a provider that must not receive identifiers; a malicious user, an
  injected document, a compromised client and other users of the machine
  are not covered.
- **Local context limit**: a long L3 document may exceed the context of the
  local model and be truncated silently (to verify on the chosen runtime).
  Planned: refuse above the context size.
- **Licence**: decided, Apache-2.0 for code and CC BY 4.0 for documents
  (see `LICENSE` and `LICENSE-docs`).
- **Prior art**, to verify and cite in the README: LiteLLM + Presidio
  upstream, LLM Guard (Protect AI), NeMo Guardrails, Guardrails AI, Portkey
  Gateway, PrivateGPT; attested TEE inference (Privatemode, Tinfoil);
  complexity routing (RouteLLM, LMSYS); carbon estimation (EcoLogits). The
  claimed delta: Belgian identifiers, FR/NL evaluation, declarative
  fail-closed routing combining sensitivity levels, complexity and
  estimated carbon, published leak rates.

## Sources for v2.2 (read 27/10/2026)

- Classification levels: https://www.cyera.com/blog/four-levels-of-data-classification ;
  GDPR/ISO mapping (vendor glossary): https://www.orbiqhq.com/glossary/data-classification
- EDPB: https://www.edpb.europa.eu/topics/ai-and-technology/anonymisation-pseudonymisation_en ;
  draft anonymisation guidelines: https://datamatters.sidley.com/2026/07/27/edpb-publishes-draft-guidelines-on-anonymisation/
- AI Act dates after the Digital Omnibus:
  https://www.winstontaylor.com/insights/ai-act-rules-on-high-risk-ai-delayed-as-ai-digital-omnibus-agreed ;
  https://www.technology.org/2026/10/13/eu-ai-act-deadlines-after-the-digital-omnibus-what-applies-from-december-2026-to-august-2028/ ;
  art. 50 guidelines: https://www.nicfab.eu/en/posts/ai-act-art50-guidelines/
