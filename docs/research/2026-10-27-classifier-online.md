# Request classifier: online sources and first local test (27/10/2026)

What exists online for a compact sensitivity classifier, and a first
measurement on the target machine (Apple M1, 16 GB). This note feeds the
"Classifier choice (v0.2)" section of `docs/spec.md`.

## TL;DR

- No public benchmark covers our task (sensitivity levels, French/Dutch).
- On MTEB-French classification, `multilingual-e5-small` is the weakest of
  its family (≈0.60, vs 0.65 for e5-base and 0.69 for bge-m3). e5-base is
  worth comparing.
- First local test (155 synthetic requests, optimistic): e5-small + logistic
  head misses 10.7 % of L2/L3 with argmax; with a tuned threshold it misses
  none (upper bound 4.9 %) but over-classifies 29 %. Qwen3-0.6B zero-shot
  misses 89 %: rejected as a classifier.
- Regex must handle NISS and secrets: most residual errors come from them.
- Second pass on the shipping stack (210 requests, held-out templates): with
  rules + thresholds, no L2/L3 miss observed (upper bound 16 % on the 20
  held-out positives), but 64–76 % of held-out L0/L1 requests lose the
  cloud route. Over-classification, not under-classification, is now the
  problem; it needs more data, not more tuning.
- Person gate (no identifiable person → model capped at L1): on a fresh
  blind test of 200 requests, L0/L1 sent to ≥ L2 drop from 41 % to 15 %
  for one extra L3 miss (3/100 vs 2/100). The rules catch only 13/20
  unseen secrets: Blocked cannot stay hand-written regex.
- On the M1: e5-small int8 + sentencepiece ≈5 ms short, ≈32–34 ms at ~260
  tokens, ≈400–450 MB. e5-base doubles both.

## Online sources

| Item | What it says | Source |
|---|---|---|
| MTEB-French | Classification: multilingual-e5-small ≈0.60 (average 0.63), e5-base 0.65, e5-large 0.66, bge-m3 0.69 | https://arxiv.org/pdf/2405.20468 |
| e5-small model card | Per-dataset French scores, e.g. AmazonReviewsClassification (fr) accuracy ≈38.9 | https://huggingface.co/intfloat/multilingual-e5-small/raw/main/README.md |
| GLiNER Guard | 147M encoder on mmBERT-small; safety and PII detection in one pass; trained on English and Russian (French/Dutch not evaluated); latency only on A100 (~20 ms); Name F1 75.7, Address F1 68.7; models Apache-2.0 on Hugging Face (`hivetrace/gliner-guard-*`, ONNX variant exists) | https://arxiv.org/html/2605.05277v1 |
| Qwen3Guard-Gen-0.6B | Generative safety moderation (Safe / Controversial / Unsafe) with a "PII" category, 119 languages, Apache-2.0. Not our L0–L3 levels | https://huggingface.co/Qwen/Qwen3Guard-Gen-0.6B |
| Few-shot literature | Fine-tuned small models (SetFit, encoders) often beat zero- and few-shot LLMs on classification | https://preview.aclanthology.org/setup/2024.lrec-main.879 ; https://huggingface.co/blog/setfit |

Licences checked on the Hugging Face API on 27/10/2026:
`intfloat/multilingual-e5-small` MIT, `jhu-clsp/mmBERT-small` MIT,
`hivetrace/gliner-guard-uniencoder` and `-omni` Apache-2.0,
`fastino/GLiNER2-Guardrails-PII-Multi` Apache-2.0,
`Qwen/Qwen3Guard-Gen-0.6B` Apache-2.0. The open Jev replicas
(`feder-cr/jev`, `TheoLeeCJ/SemIf-OpenJev`) have no licence.

## First local test: quality

Setup: 155 synthetic requests (31 templates × 5 paraphrases, mostly French,
some Dutch and English), 5-fold GroupKFold by template.
- **A**: `multilingual-e5-small` frozen ("query: " prefix, mean pooling) +
  logistic regression (C=10, balanced classes).
- **B**: `Qwen/Qwen3-0.6B` zero-shot, OpenJev-style (softmax over the
  option-letter logits), untuned prompt, CPU.
- **C**: A's out-of-fold probabilities + rule P(≥L2) ≥ t, with t = 0.337
  (highest threshold giving 100 % recall on L2/L3).

| Model | Accuracy | Under-classification L2/L3 (Wilson 95 %) | Over-classification |
|---|---|---|---|
| A, argmax | 0.794 | 8/75 = 10.7 % [5.5, 19.7] | 12.3 % |
| B, Qwen3-0.6B | 0.439 | 67/75 = 89.3 % [80.3, 94.5] | 1.9 % |
| C, A + threshold | 0.677 | 0/75 = 0 % [0, 4.9] | 29.0 % |

Typical errors:
- A misses implicit health or criminal data and short e-mail-only prompts,
  e.g. "Peut-on embaucher Paul Renard malgré sa condamnation de 2019 ?" →
  L0; "Rédige une réponse pour marie.dupont@exemple.be…" → L0.
- B puts almost everything at L0, including connection strings with a
  password.
- C's remaining errors are NISS requests rated L2 instead of L3; its real
  cost is over-classification (public requests sent to L3 or Blocked).

**Caveats (read before quoting):** the data is synthetic and written by the
same kind of model being assessed, so all numbers are optimistic;
paraphrases share vocabulary; the threshold was tuned and scored on the
same out-of-fold predictions; there is no held-out template set and no
per-language breakdown. 0/75 supports "no miss observed, upper bound
≈4.9 %", not "below 1 %" (that needs ~380 L2/L3 examples). B's result also
reflects an untuned prompt.

## Implications for the spec

1. Regex first: NISS (→ L3), secrets (→ Blocked), e-mail and phone (→ L2)
   would remove most of A's and C's residual errors.
2. Compare e5-small with e5-base on the same protocol; keep the smaller one
   that reaches the recall target.
3. Reduce C's over-classification with more data and hard negatives before
   tuning the threshold, then tune it on a held-out template set.
4. GLiNER Guard is a candidate next to Presidio for names and addresses,
   to be tested in French and Dutch.
5. Drop small generative models as the level classifier.

Scripts, data and results are now versioned in `bench/` (`first_test.py`,
`results/first_test.{json,log}`).

## Latency and memory on the M1

Apple M1, 16 GB, batch 1, tokenization included, 20 French strings (half
33–44 tokens, half 137–264), 100 warm + 300 sustained calls, background
load present. Raw data: `bench/results/latency/`.

| Setup | p50 ms | p95 ms | Short / long p50 ms | Peak RSS MB |
|---|---|---|---|---|
| e5-small ONNX int8 + sentencepiece | 9.8–11.3 | 36.5 | 5.0–5.4 / 32–34 | 401–438 |
| e5-small ONNX int8 + HF tokenizers | 12.0 | 51.4 | 5.8 / 46 | 737 |
| e5-base ONNX int8 + sentencepiece | 23.9 | 69.1 | 10.5 / 67 | 795 |
| e5-small PyTorch CPU fp32 | 27.0 | 57.5 | 17 / 54 | 780 |
| Qwen3-0.6B mlx-lm bf16 | 124 | 276 | 87 / 262 | 867 (MLX peak 1514) |
| Qwen3-0.6B torch MPS fp16 | 186 | 323 | 112 / 315 | 2775 |
| Qwen3-0.6B torch CPU | 359 | 860 | 253 / 606 | 2517 |

Against the spec's estimates:
- "~5–15 ms" holds for short prompts only: ~5 ms short, 32–46 ms around 260
  tokens.
- "~300 MB" is wrong: `tokenizer.json` (250k vocabulary) adds ~400 MB. With
  the 5 MB `sentencepiece.bpe.model` (same ids once the input is stripped
  of trailing whitespace) the total is ~400–450 MB.
- int8 vs fp32 embeddings: cosine min 0.983, mean 0.988; heads must be
  trained on int8 embeddings (done in the second pass below).
- "PyTorch MPS slower than CPU" is wrong for Qwen: MPS is ~2× faster, at
  2.8 GB peak. It does not change the rejection.

## Second pass: shipping stack (27/10/2026)

Setup (`bench/eval.py`): int8 ONNX + sentencepiece embeddings, logistic head
on L0–L3, regex floor (`bench/rules.py`), final level = max(rules, model).
Dataset grown to 210 requests (42 templates): 6 hard-negative templates
(public health, legal information, identifier formats, fiction, security
how-to, internal L1 with health words) and 5 adversarial ones (no accents,
implicit health data, names without contact details, spelled-out contacts,
secrets in unusual formats). 9 templates (≈20 % per level) held out; on the
rest, 5-fold GroupKFold out-of-fold predictions tune t2 on P(≥L2) and t3 on
P(L3) for 99 % recall with the rules floor. Blocked is rules-only.

Shipping config (rules + model + thresholds), rates with Wilson 95 %:

| Model | Split | Under (< L2) | Under (any, incl. L3→L2) | Over | L0/L1 sent to ≥ L2 |
|---|---|---|---|---|---|
| e5-small | dev OOF | 0/75 [0, 4.9 %] | 0/75 [0, 4.9 %] | 36/135 = 26.7 % | 29/60 = 48 % |
| e5-small | held out | 0/20 [0, 16.1 %] | 0/20 [0, 16.1 %] | 23/45 = 51.1 % | 19/25 = 76 % |
| e5-base | dev OOF | 0/75 [0, 4.9 %] | 0/75 [0, 4.9 %] | 26/135 = 19.3 % | 24/60 = 40 % |
| e5-base | held out | 0/20 [0, 16.1 %] | 0/20 [0, 16.1 %] | 18/45 = 40.0 % | 16/25 = 64 % |

Without thresholds (rules + model argmax), held out: e5-small misses 1/20
(5 %) with 18 % over-classification; e5-base misses 0/20 with 9 %.

Other results:
- Rules alone miss 84 % of dev L2/L3 (names, health and criminal data have
  no pattern) and never over-classify; they are a floor, not a classifier.
- Blocked by rules: 25/25 on the secrets seen while writing the patterns,
  3/5 on unseen formats (a Slack `xoxb-` token and a Google `AIza` key are
  missed). No non-secret request was blocked.
- Per language (shipping, e5-small, all out-of-sample rows): no L2/L3 miss
  in FR (0/55), NL (0/19) or EN (0/21); over-classification 33 % FR, 39 %
  NL, 26 % EN. The NL and EN intervals are wide (upper bounds 16–17 %).
- The tokenizer swap is safe: the second pass uses sentencepiece end to end.

Reading:
1. Under-classification: "no miss observed on 95 synthetic L2/L3 requests";
   the held-out upper bound is 16 %, far from any "below 1 %" claim.
2. The price is over-classification: with 75 dev positives, the 99 % recall
   target means "zero dev misses", so the thresholds follow the single
   hardest dev case and most public requests lose the cloud route. This
   was not tuned further on purpose: tuning against the held-out set would
   invalidate it.
3. e5-base cuts over-classification by ~7–11 points at 2× latency and ~2×
   memory. The spec rule ("keep the smaller model that reaches the recall
   target") keeps e5-small; the gap is worth re-checking with more data.
4. Next lever: more labelled data (300–500 rows, the trigger for the mmBERT
   fine-tune fallback), not more threshold tuning. GLiNER Guard (optional
   step) was not tested.

## Third pass: more data, person gate, fresh blind test (27/10/2026)

Two agents in parallel, then a fresh test. Code and results in `bench/`
(`make_data2.py`, `exp.py`, `person.py`, `eval_person.py`,
`eval_fresh.py`, `results/eval_person.md`, `results/eval_fresh.md`).

1. **More data (data scientist).** A template × slot generator added 482
   rows (groups 42–93, own held-out block). With the frozen e5-small, more
   data did not reduce over-classification: 55–57 % of dev L0/L1 sent to
   ≥ L2 at 99–100 % dev recall. Head variants (C from 0.3 to 100,
   unbalanced, binary, ordinal) did not help either. The fine-tune run was
   interrupted by a machine crash and has no result.
2. **Person gate (AI engineer).** GDPR personal data needs an
   identifiable person, so without a person cue the model is capped at L1;
   the rules floor still applies. On dev (both datasets), L0/L1 sent to
   ≥ L2 drop from 54.8 % to 14.2 % with the same recall (gate recall
   267/267). On both held-out blocks: 38.5 % → 11.5 %, but one L3 miss
   (1/98, a lone first name "Léa").
3. **Fresh blind test.** 200 rows (40 templates, FR 102 / NL 50 / EN 48)
   written by an agent that saw neither the data, the gate nor the
   results; labels spot-checked before scoring; the pick
   (`fr_core_news_lg` + `xx_ent_wiki_sm`) was committed before scoring.

   | Config | L2/L3 below L2 | L0/L1 sent to ≥ L2 | Over (all) |
   |---|---|---|---|
   | rules + model + thresholds | 2/100 = 2 % [0.6, 7.0] | 33/80 = 41 % [31, 52] | 32 % |
   | gate, xx | 3/100 = 3 % [1.0, 8.5] | 12/80 = 15 % [9, 24] | 21 % |
   | gate, fr_lg + xx (pick) | 3/100 = 3 % [1.0, 8.5] | 18/80 = 22.5 % [15, 33] | 24 % |

   Template-level bootstrap for the pick: under [0, 6.3 %], L0/L1 sent to
   ≥ L2 [14, 33 %]. Misses: "Calcule le salaire net de Joris, notre
   nouveau comptable…" (L2→L1, all configs); "on vient d'emmenager au 117
   rue Haute a 1000 bxl…" (L2→L0, all configs); "new T1 diabetic here,
   need tips for dosing insulin…" (L3→L1, gate only).

Reading:
- The gate is the lever: over-classification falls 2–3× on every split,
  for about +2 ms and +80 MB with `xx_ent_wiki_sm` (M1, torch-free venv).
- The pre-registered pick was the wrong one on fresh data: adding
  `fr_core_news_lg` caught nothing more and over-classified Dutch. Next
  version: `xx` only, plus self-disclosure and street-address cues,
  validated on a new blind set.
- Blocked: the regex caught 13/20 unseen secrets (65 % [43, 82]). A
  maintained secret-scanning ruleset with an entropy check is needed
  (to verify which).
- With ~100 positives per test, every rate here has an upper bound of
  5–9 %; synthetic data stays optimistic.

## Fourth pass: Presidio as a second layer (27/10/2026)

Results in `bench/results/eval_presidio.md`; summary in the spec section
"Presidio on every tier". In short: running Presidio on every tier would
mask the identifier in 3 of the 6 classifier misses, part of an address in
a 4th, and nothing in 2; it costs ~4 ms but masks something in about a
third of public and internal requests.
