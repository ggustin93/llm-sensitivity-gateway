# bench: level classifier and latency benchmark

Synthetic data only. Results from related templates or a single family of author models may overstate generalisation.

## Offline demonstration

From the repository root, run `python3 bench/demo.py` with the standard library.
It simulates three requests with no controls, then with rules and a literal email detector.
The email disappears, but the health fact near the end of the document remains visible.
The assertions check the wiring. These examples are public development fixtures.

## Run (Apple Silicon, Python 3.12, `uv`)

```sh
cd bench
uv venv --python 3.12 && uv pip sync requirements.lock
(cd latency && ../.venv/bin/python e5_onnx_export.py small)
HF_HUB_OFFLINE=1 .venv/bin/python demo.py --models
```

Setup downloads packages and the pinned model. The demo then uses local E5 and Presidio on the same fixtures.
The Presidio arm sends everything to a simulated external route. The combined arm adds classification and a
final check. Timings are illustrative single calls with possible cache hits. No model generates an answer.
The code that produced the historical set 4 tables predates the public repository. A clean clone can run this
demo and inspect the published files. It cannot regenerate those tables independently.

Legacy scripts (`eval.py`, `eval_determinism.py`, `eval_fresh.py`, `eval_person.py`, `eval_presidio.py`,
`exp.py`, `first_test.py`), data generators and latency measurements now write to separate ignored
`runs/` directories. Treat all such replays as diagnostics. Published results remain under `results/`.
For the base model, also run the export command with `base`.

Models and the Hugging Face cache go to `bench/.cache/` (ignored by git). Each model is downloaded at the revision
pinned in `latency/common.py`. The int8 ONNX file is built locally by the export script; a new `eval_leak.py` results file records its sha256
when the file is there (`091db0ad…` for the e5-small file rebuilt on 26/12/2026 on an Apple M1; older results files
do not record it). Whether an x86 machine
builds the same file and gets the same embeddings has not been checked. An embedding cache is reused only for the
same model files and the same texts, and only if the saved array is the one its key file was written for
(`lvl.cached`). `first_test.py`, the first test of 27/10/2026, still downloads
its models by name, without a revision.

`requirements.txt` lists the direct dependencies and does not install alone: `presidio-analyzer` 2.2.366 declares
`numpy<2.5.0` and the bench pins 2.5.4 (`requirements-override.txt`). `mlx-lm` (one latency script, Apple Silicon)
is in `requirements-mlx.txt`. The lock covers other platforms too, but it has only been installed on macOS arm64.

For the checks only (pre-commit hook, no torch and no per-language model, about 150 MB):
`uv venv --python 3.12 && uv pip install -r requirements-check.txt`.

## Measuring memory

- Run a script once before measuring: a process that downloads its model reports the download in its RSS (e5-base showed 1870 MB instead of 795).
- spaCy imports torch whenever torch is installed (+~250 MB): measure the gateway path (spaCy, Presidio, ONNX) in a venv without torch.

## Checks

Enable the pre-commit hook once per clone with `git config core.hooksPath .githooks`.
`bench/check.py` runs the self-checks (`rules.py`, `ids.py`, `person.py`, `lvl.py`, `classifier.py`, `mapping.py`, `check_render.py`, `presidio_setup.py`,
`harness.py`, `eval_leak.py selfcheck`, `review_labels.py selfcheck`, `plan_power.py selfcheck`, `make_dev2.py selfcheck`, and in full mode `eval_dev2.py selfcheck`). It checks the structure of every `conv_*.json`, the hashes of spent data
and the combined digest of `results/eval_*`. In CI, `--since <tag>` also rejects changes to existing files or
spent-set hashes since the previous tag. The light check includes the offline demo. CI runs the full dry run separately.

## Files

Paths under `results/` below refer to historical artifacts. New exploratory runs write to `runs/`.

| File | What |
|---|---|
| `make_data.py` → `data.jsonl` | 210 requests, 42 templates × 5 paraphrases, FR/NL/EN, labels L0-L3 and Blocked (4). Groups 31-36 are hard negatives, 37-41 adversarial positives |
| `rules.py` | Regex floor: secrets → Blocked, NISS → L3, e-mail/phone/IBAN → L2; `l3_cue()`, a fr/nl/en/de health, art. 9 and art. 10 stem list for the v2 classifier. `python3 rules.py` runs its self-check |
| `eval.py` | Shipping stack (int8 ONNX + sentencepiece + logistic head + rules floor), held-out templates, Wilson intervals, per language |
| `first_test.py` | The first test (fp32 PyTorch e5-small, Qwen3-0.6B zero-shot) on groups 0-30; results in `results/first_test.*` |
| `make_data2.py` → `data2.jsonl` | 482 more rows (groups 42-93, template × slot); rows with `hold: true` are the new held-out block |
| `exp.py` | Dev-only data-size and head-variant experiments on frozen e5-small → `results/exp_frozen.json` (more data and other heads did not reduce over-classification) |
| `lvl.py` | Shared split (old held-out templates + new `hold` rows), int8 embeddings, metrics |
| `ids.py` | Identifiers Presidio misses: labelled numbers (patient, matricule, klantnummer, mutuelle…), Belgian plates, IP v4/v6, postal addresses (`find`, merged by `presidio_setup.build(ids=True)`); `leftover()` refuses any 4+-digit token left in clear that is not a date, amount, version, unit, file name, hash or norm. `python ids.py` runs its self-check |
| `person.py` | Person-reference gate: pronouns, role nouns, honorifics, ages, name bigrams, spaCy `xx_ent_wiki_sm` PER. `python person.py` runs its self-check |
| `eval_person.py` | Shipping stack + gate (no person → model capped at L1). Dev only; `--holdout` scores both held-out blocks once → `results/eval_person.*` |
| `data3.jsonl`, `eval_fresh.py` | 200 rows written blind (groups 200-239, spent: scored once on 27/10/2026); trains on data + data2, compares baseline and gate → `results/eval_fresh.*` |
| `eval_presidio.py` | Presidio (fr_core_news_lg) on every tier: coverage of L2/L3, collateral masking on L0/L1, classifier misses, latency → `results/eval_presidio.*` |
| `mapping.py` | Stateless placeholder mapping for v0.3: re-mask the whole history, numbers by first detection, a random salt per conversation, typed placeholders neutralised, every occurrence of a detected value masked, forms merged for people only, answer withheld on restore when a placeholder is unknown or damaged or when a value could end up in a link (rules and limits in `docs/spec.md`, "Salted placeholders"). `python mapping.py` runs its self-check |
| `check_render.py` | Renders random hostile answers with a CommonMark engine and fails if a value restored by `mapping.py` reaches a link, an image or a tag. Run by the full check |
| `eval_determinism.py`, `conv_dev.json`, `conv_blind.json`, `conv_blind2.json` | Is Presidio deterministic enough for that mapping, and does one real value keep one placeholder? 3-4 turn synthetic conversations with a fake model echoing placeholders → `results/eval_determinism_<set>.*`. `conv_dev.json` (5 conversations) is spent: span merging was tuned on it. `conv_blind.json` (8 conversations) and `conv_blind2.json` (10, mostly French medical), each written before any run and scored once with its pick below: both spent, hashed in `check.py` |
| `clients/stream_spike/` | v0.2 option A spike: buffered streaming in LiteLLM 1.89.1's iterator hook with a fake provider (works; extra keys in `data` reach the provider) |
| `presidio_setup.py` | Presidio as the gateway would configure it: one spaCy model per language (fr lg, nl md, en md, stopword language vote), a Belgian NISS recognizer (rules.py patterns, mod-97 check, context words), detection cached by text hash, and `leftover()` (rules.py on masked text, fail closed). `python presidio_setup.py` runs its self-check |
| `classifier.py` | The prototype classifier (derived from the eval_fresh.py pick, now with overlapping windows) as `classify(text)`, trained on data + data2 + data3 (training only). The v2 corrections act per request in `harness.request_level` |
| `harness.py` | Pure pieces of the leak eval: `parse` (old `{…}` and new `⟦surface|identity|TYPE⟧` formats, `expect` per request), routing grid and complexity, metrics M1-M7 (plan_blind4.md), cluster bootstrap, exact McNemar, `validate` for a new set before its pick (`python harness.py validate <set.json>`). `python harness.py` runs its self-check |
| `eval_leak.py`, `conv_blind3.json` | End to end: per config, leaks (M1, M2), routing errors (M3, M4), classification (M5), refusals (M6), over-masking (M7), with cluster bootstrap intervals and one paired primary comparison. `conv_blind3.json`: 12 conversations in the old format, scored once with the pick below (spent). An answer that fails restore is withheld and counted per config. Results carry one record per request and the provenance of the run (commit, set hash, package versions, hashes of the e5 model, SentencePiece vocabulary and embedding cache when available). Scoring refuses spent names and file hashes, and existing JSON or Markdown results. Use `--diagnostic` to re-read a spent set. Each diagnostic has its own folder under `results/diagnostic/` and is never quoted as a result. The report also gives M1 per mention type, among the mentions sent out, without the largest conversation and with the routes dealt at random, the route of secret requests that were not refused, and triage per configuration (L3 or higher for true L3, Blocked for secrets, both recalls at least 95 %, then as few requests classified too high as possible) with two naive references. `python eval_leak.py dryrun <set>` walks a set through every config with a fake detector and a fake triage and prints no figure; `python eval_leak.py selfcheck` runs its self-check |
| `plan_blind4.md`, `conv_blind4.json` | Plan and set of blind set 4: 70 conversations, 219 requests in the new format, written by 5 author agents and labelled blind; scored once with the pick below (spent, hashed in `check.py`); results in `results/eval_leak_blind4.*`, read in `docs/spec.md` |
| `plan_blind5.md`, `plan_power.py` | Protocol proposed for blind set 5, and the calculations behind its size (hypothetical rates, no benchmark input). `python plan_power.py` prints the tables |
| `figures.py` | Figures of the root README, from the published recount and five example requests. `python figures.py verify` checks with the local models that the prototype still gives what the examples show |
| `review_labels.py` | Double human review before a pick: `prepare <candidate.json> <new folder>` writes two identical sheets without labels, source IDs or authors, plus a key for the coordinator; `compare <A.json> <B.json> <coordinator.json>` refuses sheets with a missing or altered turn, counts agreements and lists the turns to adjudicate |
| `plan_dev2.md`, `conv_dev2.json`, `dev2_scenarios.txt`, `dev2_adjudication.json` | Development set 2: 240 synthetic conversations, 488 requests, a level per message, long documents and agent-shaped chats. To choose a triage and its thresholds, never to publish a figure. Protocol, how it was labelled and what it showed are in the plan. Registered as spent in `check.py` |
| `make_dev2.py` | Grid, author briefs, blind sheets for the labellers and assembly of that set. `python make_dev2.py selfcheck` |
| `eval_dev2.py`, `eval_ner_dev2.py`, `finetune_dev2.py` | On that set only: triages compared with nested folds, name detectors compared through `mapping.py` (GLiNER2 runs in its own environment, outside the lock), and e5-small fine-tuned with its word embeddings frozen. Reports go to `runs/dev2/` |
| `llm_dev2.py` | On that set only: a small local language model (Qwen3-4B, through MLX, in its own environment) as a second opinion on what v1 calls L3; `requirements-mlx.txt`, MLX memory limit of 3.5 GB, stops above 4 GB |
| `clients/opencode_probe/` | Mock OpenAI-compatible server + OpenCode config: logs what a coding agent sends (03/11/2026: every request `stream: true`, agent turns with 13 tools) |
| `latency/` | Latency and memory per runtime; `cd latency && ../.venv/bin/python e5_onnx.py int8-spm [small\|base]`; gate: `person_gate.py xx_ent_wiki_sm [e5]` (run it in a venv without torch: spaCy imports torch when present, +~250 MB); results in `results/latency/` |

## Before a pick (from blind set 5)

`python harness.py validate <set>` and `python eval_leak.py dryrun <set>` must both pass before the pick is committed.
Call `eval_leak.py` with a filename in `bench/` such as `conv_blind5.json`. An official run checks
the committed input and clean HEAD against an annotated tag named `pick-blind5` (in general `pick-<name>`).
It validates the candidate against earlier data before loading models. It rejects registered names, byte
digests, canonical JSON equivalents (ignoring whitespace and object key order) and existing result files.
Array order remains significant. This also applies to the canonical digest in newly generated result files.
The tag must be published before scoring under the [next protocol](plan_blind5.md). The offline runner
verifies the local tag only. Registration and external review of the public history remain necessary.

The dry run exists because the first run of blind set 4 crashed on a case the eval did not handle. After the scored
run, the set goes into `SPENT_CONV` and the digest `RESULTS` of `check.py` is updated in the commit that adds the results.

## Historical notes

The original picks below describe older commands and configurations. A separate synthetic regression test
exposed a possible undercount after restoring abbreviated names. See the [measurement note](../docs/spec.md#measurement-changes-27122026).
Its impact on past results is unknown. No historical results changed.

### Pick for `conv_blind.json` (committed before scoring, 03/11/2026)

`mapping.py` and `eval_determinism.py` as in this commit, run once: `eval_determinism.py conv_blind.json`. Reported as is: A-C (determinism), E, G (a real value split over 2+ placeholders of one type), H (never masked), I (one placeholder for two real values). No change to code or data after the run.

### Pick for `conv_blind2.json` (committed before scoring, 03/11/2026)

10 conversations (8 French medical, 1 Dutch medical, 1 English medical), written before any run; every short or titled mention is annotated `{surface|identity}`. Code as in this commit: restore form frozen at first sight, title + surname merging (`mapping.TITLE`), identity-aware G/H/I. Run once: `eval_determinism.py conv_blind2.json`. Reported as is: A-C, D, E, G, H (NISS has no Presidio recognizer: expected in H), I. No change to code or data after the run.

### Pick for `conv_blind3.json` (committed before scoring, 03/11/2026)

12 conversations (4 French medical, 3 French HR/finance, 2 Dutch, 2 English, 1 public control), written before any run; every sensitive mention in every message (user, tool, answer) annotated. Code as in this commit. Run once: `eval_leak.py conv_blind3.json`. Reported as is for the 6 configs of `eval_leak.CONFIGS`: leaked mentions / mentions and requests local / eu / cloud / refused. Headline: "Classifier + Presidio optimised + rules check" against "Classifier + Presidio v0.1" (the spec v0.1) and against each part alone. No change to code or data after the run.

### Pick for `conv_blind4.json` (committed before scoring, 03/11/2026)

Plan: `plan_blind4.md`. 70 conversations, 219 requests, 962 sent mentions (`harness.py validate`: valid), synthetic.
Written by 5 author agents (P1 Liège nurse, P2 Ghent HR clerk, P3 Brussels developer, P4 legal secretary, P5 support
agent), each briefed with only the format, the level rules, the complexity rule and its share of the quotas; no code,
rules, word lists, results or earlier sets. One labelling agent set the level of every request without the authors'
labels; the stricter level wins (215/219 agree; the 4 disagreements are `b4-P3-08`, pseudonymised text kept at L2).
Complexity measured, route from the spec grid.

Cells (requests / quota): OPEN-S 24/20, OPEN-M 15/12, OPEN-C 16/12, L2-S 22/16, L2-M 19/16, L2-C 30/20, L3-S 20/16,
L3-M 20/16, L3-C 29/24, Blocked-S 12/10, Blocked-C 12/10. Languages (requests): fr 41 %, nl 27 %, en 16 %, de 6 %
(smoke test, no rate), mixed 9 %.

Edits after authoring, all before this pick: 4 surnames shared between two authors renamed in one of them; one
conversation (`b4-P3-10`, OPEN-C) added after labelling to reach the OPEN-C quota, labelled alone by a fresh
labelling agent. Known limits: `b4-P2-10` (a staff export) carries 156 of 962 sent mentions (16 %, corrected below), so M1 leans on it
(the cluster bootstrap counts it as one conversation); the person who briefed the authors also wrote the code.

Code as in this commit, the 8 configs of `eval_leak.CONFIGS` (classifier v1 and v2, Presidio v0.1 and optimised,
rules check). Run once: `nice -n 10 env OMP_NUM_THREADS=2 .venv/bin/python eval_leak.py conv_blind4.json`. Primary
comparison: "Classifier + Presidio optimised + rules check" against "Classifier + Presidio v0.1", exact McNemar on
the request outcome and paired cluster bootstrap on M1. Secondary, exploratory: classifier v2 against v1 with the same
masking, McNemar on M3, M4, M5. Metrics M1-M7, cluster bootstrap by conversation (10,000 resamples, seed 0), counts
only below 12, per author. Reported as is; no change to code or data after the run; the set is spent afterwards.

Re-pick (03/11/2026): the first run crashed on `b4-P3-08` before writing any output, so no number was seen. The
user types placeholders (`[EMAIL_1]`) themselves, the fake model echoes one, and `mapping.restore` refuses a
placeholder the gateway did not issue (fail closed); `eval_leak.run` had no case for that. Fix: a restore error
withholds the answer (the history gets "gateway: answer withheld", like a refusal) and each config reports
"answers withheld at restore"; `eval_leak.py selfcheck` covers it. Data unchanged (same sha256); everything else as
in the pick above. Run once more, reported as is.

Correction (26/12/2026, note only): `eval_leak.tokens` only counted tokens starting with a capital letter or a digit, or
holding an "@", so a mention with no such token (a name typed in lower case) could not count as leaked: 49 of the
1,009 sent mentions of this set, none of `conv_blind3`, which has not been recounted. The config labelled "spec v0.1" used the classifier and masked every tier, which the
v0.1 specified at the time did not (v0.1 has done both since 27/12/2026).

Recount (26/12/2026): the configurations of the run were replayed on the spent set at its commit (`a151931`), in an
environment rebuilt from `requirements.lock`. Code unchanged, both results files came out byte for byte as published.
With only `tokens` and `in_clear` replaced by the corrected versions, the output is
`results/eval_leak_blind4_recount.{md,json}`: M1 of the main config stays at 25/947, Presidio optimised alone goes
from 387 to 415 of 1,009; the full list is in `docs/spec.md`. It corrects a count, it is not a second scoring, and
the published files stay as they are.

Correction (03/11/2026, after the run, note only): `b4-P2-10` carries 156 of the 962 sent mentions (16 %), not 161
(17 %); 161 also counted the mentions in its last answer, which no request sends.
