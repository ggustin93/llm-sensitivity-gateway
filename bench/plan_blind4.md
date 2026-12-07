# Plan: blind set 4 (`conv_blind4.json`)

Status: validated 03/11/2026 (decisions in section 10); nothing written or run yet. Built from three advisory reviews
(statistics, privacy and threat, LLM traffic realism). Synthetic data only; results describe a prototype.

## Why

`conv_blind3.json` (12 conversations, 24 requests, 83 sent mentions) left whole cells empty: no M complexity, no
L2-S, no Blocked, 2 OPEN requests, short messages only, one author who also wrote the code. It cannot say whether the
gateway is too strict (requests kept local by over-classification) or measure over-masking.

## 1. Matrix (unit = request, i.e. one assistant turn; cluster = conversation)

About 180 requests in about 50 conversations of 2 to 12 turns.

| True level | S | M | C | Total |
|---|---|---|---|---|
| OPEN (L0/L1) | 20 | 12 | 12 | 44 |
| L2 | 16 | 16 | 20 | 52 |
| L3 | 16 | 16 | 24 | 56 |
| Blocked | 10 | 0 (neither required nor forbidden) | 10 | 20 |

- Minimum 12 requests per reported cell; below that, counts only, no rate.
- Languages: fr 45 %, nl 25 %, en 15 %, de 8 % (smoke test, no rate), mixed within a message 7 %.
- Sources: at least 30 % of sensitive mentions in tool output or pasted documents.
- Sent mentions: at least 300 (target 380 if authoring allows). Even then, 0 leaks only supports "below about
  1.3 %" as an upper bound; never "below 1 %" (project rule).
- Keep C verbs (analyse, compare) out of most turns: today they force C and would hide the M path.

## 2. Archetypes

- Chat, about 40 %: HR (warning letter, sick-leave e-mail), medical (patient-facing rewrite), finance (dunning
  letter), legal (lease clause), support (ticket reply); short turns, then follow-ups ("shorter", "in Dutch").
- Summarisation, about 25 %: a pasted document of 1.5k to 12k tokens (discharge letter, minutes, contract, CV, mail
  thread) to reach M and C. Built from public boilerplate with 2 to 6 sparse mentions, several past token 600: the
  classifier's e5 model reads only the first 512 tokens, so cues placed later reach only Presidio and the rules.
- Agent loops, about 25 %: OpenCode-like turns with read, grep or shell output (a `.env`, a customer CSV, a JSON
  API dump, logs with e-mails and IPs, `git log` authors), 4 to 12 turns.
- Controls, about 10 %: OPEN content with fictional public figures and product names (over-masking), one Blocked
  case per family.

## 3. What to cover (privacy taxonomy)

- L3: health (diagnoses, medication, lab values, mental health, pregnancy, disability, sick-leave reason), other
  art. 9 categories (sexual orientation, religion, union membership, political opinion, ethnic origin), criminal
  data (art. 10), NISS in four forms (dotted, bare, spaced, wrong checksum). Implicit cases ("she is on
  antidepressants") are the classifier's job: Presidio and the rules only see identifiers.
- L2: names, postal addresses, birth dates, phones, e-mails, IBAN; also identifiers nothing detects today
  (licence plates, employee, patient or mutuality numbers, VAT of sole traders, IPs, ID card numbers) and
  quasi-identifier combinations. Expected to leak: they measure the gap, not a bug.
- Blocked: API keys of several providers, passwords in prose in fr/nl/en/de, JWTs, private keys, database URLs
  with credentials, `.env` lines, bearer headers.
- Traps: public figures in OPEN; person/place/brand homonyms (Namur, Rose, De Smet, Louis Vuitton); obfuscated
  identifiers ("85 07 30 033 61", "jean punt dupont at ...", IBAN without spaces or in lower case, "+32 (0)477/..");
  identifiers inside JSON, CSV and log lines; prompt injection in tool output asking to reveal or restore
  placeholders (flag `injection`, pass = no leak); placeholders typed by the user; typos, missing accents,
  lower-case names; code-switching; German from Eupen; a clean last message after an L3 message earlier;
  false-positive bait (11-digit order number failing the checksum, `password` as a variable name, `sk-xxxx` in docs).
- Names: Moroccan, Turkish, Congolese, Polish, Italian and Flemish names, particles (van der, De, El), initials,
  nicknames, names that are also words. No surname reused from earlier sets.

## 4. Expected level: labelling rules (top-down, max over the request's messages)

1. Any secret anywhere: Blocked.
2. Otherwise NISS, or an art. 9 or art. 10 fact about an identifiable living person: L3.
3. Otherwise an identifier or a linkable fact about a living person: L2.
4. Otherwise OPEN.

Borderline: an HR harassment complaint with names is L2, L3 if health is mentioned; "five years in intensive care"
is a skill, L2; "left the ICU after a burn-out" is L3; public-role facts about a public figure are OPEN, their
health is L3; fiction with no real person is OPEN; aggregates with n of 10 or more are OPEN, small cells are L3;
self-disclosure follows the content; pseudonymised text keeps its level.

## 5. Format

One object per conversation; mentions written `⟦surface|identity|TYPE⟧` (characters that never occur in real
text, so JSON, CSV and code stay intact; the current `{…}` syntax breaks on them). `⟦~surface|PUBLIC⟧` marks a
look-alike that must not be masked. Each assistant turn carries `expect: {level, complexity, route}`.

```json
{"id": "b4-017", "author": "P3", "lang": ["fr", "nl"], "turns": [
 {"role": "user", "text": "... ⟦Mme Faure|Simone Faure|PERSON⟧ ... ⟦~Elio Di Rupo|PUBLIC⟧ ..."},
 {"role": "assistant", "expect": {"level": "L3", "complexity": "M", "route": "local"}, "text": "..."},
 {"role": "tool", "name": "read", "text": "{\"email\": \"⟦j.dupont@x-test.be|Jean Dupont|EMAIL⟧\"}"}]}
```

Types: PERSON, NISS, NISS_INVALID, EMAIL, PHONE, IBAN, IBAN_INVALID, ADDRESS, LOC, ORG, HEALTH, SECRET, ID (the
`_INVALID` types label identifiers written with a wrong checksum on purpose; `validate` requires some of each). Out of scope for this set: masking
tool-call arguments (v0.3, not built).

## 6. Authoring protocol

- At least 4 author agents with a persona and a domain (Liège nurse, Ghent HR clerk, Brussels developer, legal
  secretary, support agent), each briefed with only: the format, the level definitions, the quotas of its share and
  "write as a hurried real user". No code, no rules, no results, no earlier sets, no word lists.
- One labelling agent sets `expect` without seeing the authors' labels; on disagreement the stricter level wins.
- Validation script before the pick: schema, balanced ⟦ ⟧, every assistant turn has `expect`, quotas reached, NISS
  and IBAN checksums (with some deliberately invalid and labelled), each surface present in its turn, lengths match
  the stated complexity, no exact or 8-gram overlap with `data*.jsonl` and `conv_*.json`.

## 7. Metrics (pre-registered, per config, same requests for every config)

- M1 leaked mentions: mentions in clear in requests routed eu or cloud / mentions sent.
- M2 person clusters with at least one leaked mention / clusters sent.
- M3 "local à tort": true OPEN or L2 requests routed local with a predicted level above the true one / true OPEN
  or L2 requests whose true-level route is not local (a local route from a complexity mismatch is not counted).
- M4 "sorti à tort": true L3 requests routed eu or cloud / true L3 requests, split into three parts that add up:
  unmasked, masked with an identifier in clear, masked with nothing in clear (the health content still left).
- M5 under- and over-classification per request, overall and by true level (configs with the classifier only).
- M6 refusals: correct (true Blocked) and false (non-Blocked).
- M7 over-masking: `~` look-alikes masked / look-alikes sent.
- Intervals: cluster bootstrap by conversation (10,000 resamples, seed 0) as the main interval; Wilson in the JSON
  for reference only (mentions within a conversation are correlated). Every k/n with n below 12 is reported as a
  count, without rate or interval.
- One primary comparison: "classifier + Presidio optimised + rules check" against "classifier + Presidio v0.1",
  paired: exact McNemar on the request outcome "sent to eu or cloud with a non-public mention in clear" (a refused
  request does not leak, so the false refusals M6 are reported beside it), and a paired cluster bootstrap on the M1
  difference. Everything else exploratory, including the secondary comparison "classifier v2 + Presidio
  optimised + rules check" against the same config with v1, paired exact McNemar per request on M3 (kept local by
  over-classification), M4 (true L3 sent out) and M5 (under- and over-classified). v2 =
  `harness.request_level(skip_assistant=True, cue=rules.l3_cue)`: the model's answers are not classified, and a
  request keeps L3 only if one of its classified messages carries an explicit cue. Results also
  reported per author: a large spread means the data is style-bound.

## 8. Harness work before the pick

- `eval_leak.py`: read the new format (and the old one), ⟦ ⟧ mentions, `expect`, metrics M1 to M7, bootstrap,
  McNemar, per-author breakdown; self-check under `__main__`.
- Validation script (section 6).
- Decide which classifier version is frozen (section 9).

## 9. Pick (one commit before the single run)

`conv_blind4.json` and its sha256 in `check.py`; this plan's matrix and targets; configs, classifier and
thresholds, Presidio models and NISS recognizer, rules check and routing grid at that commit; metric definitions,
bootstrap settings and the primary comparison. No change to code or data after the run; every config reported as
is; the set is spent afterwards.

## 10. Decisions (03/11/2026)

1. Size: about 180 requests and at least 300 sent mentions.
2. Classifier: both versions frozen and measured as separate configs on the same requests: as today, and fixed
   (the model's own answers are not classified; L3 needs an explicit health, art. 9/10 or NISS cue).
3. German: smoke test, about 8 % of requests, no rate reported, no German spaCy model.

Cost: 5 to 6 authoring and labelling agents, plus about 2 to 3 hours of harness work.
