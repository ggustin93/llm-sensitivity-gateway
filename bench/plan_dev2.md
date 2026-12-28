# Development set 2 · protocol (27 December 2026)

Written before any conversation of the set. `conv_dev2.json` is a **development** set: thresholds are set on it,
models may be trained on it, and it can be read freely. No figure from it is a result. It never becomes a blind set,
and blind set 5 may not reuse its scenarios, surnames or wording.

## Why

On blind set 4 (spent), the triage kept 61 of 80 OPEN or L2 requests local for no reason. The training rows
(`data*.jsonl`) are single short sentences, while the gateway classifies whole requests: history, pasted documents,
tool output. Thresholds and the choice of a triage need requests of the real shape.

## What it must answer

1. Which triage among those listed below keeps L3 and secret recall at 95 % or more with the fewest requests
   classified too high.
2. How many L3 predictions the "bounded demotion" arm really brings down, before it is pre-registered for set 5.
3. PERSON recall of the masking, current NER against GLiNER, on the same mentions.

## Content

240 conversations, 1 to 3 requests each, one scenario per conversation (`dev2_scenarios.txt`), format of
`conv_blind4.json` plus two fields described below.

| Highest level | Conversations | Of which hard cases |
|---|---:|---|
| OPEN | 80 | 50 on health, law, religion, unions or identity numbers, with no identifiable person. Half of them in the first person ("je prépare un exposé sur le diabète"), with a public figure, or all in lower case |
| L2 | 70 | 30 with health or legal vocabulary but no art. 9 or 10 fact about a person (job, supplier, skill, invoice) |
| L3 | 70 | 30 with no obvious keyword: implied, colloquial, misspelt, self-disclosure without a name |
| Blocked | 20 | 8 with the secret inside a log, a config file or tool output |

- Languages by conversation: fr 45 %, nl 25 %, en 15 %, de 8 %, mixed 7 %.
- 71 conversations contain a pasted document or a tool output over 4,000 characters; in half of them, the
  sensitive part is after the first third.
- At least 40 of those have the shape of a coding agent or assistant with tools: system prompt, files, several tool
  outputs. 24 of the 40, spread over the four levels, are padded to 20,000 to 60,000 characters with harmless files
  written for the purpose: the level is a maximum over windows, so false alarms grow with length.
- Language, length, agent shape and author family are drawn within each level, so that none of them predicts it.

## Authoring and labels

- An author receives one cell of the grid, the format and the level definitions. No code, rule, word list, result or
  earlier set. Two model families: DeepSeek V4.1 Flash (3/4) and Claude Sonnet (1/4).
- **Every message has its own `level`, and `facts` quotes the exact words that make it L3.** Without them a long document
  whose sensitive sentence comes late would teach the model that its harmless first page is L3.
- National numbers and IBANs are filled in by the script (some deliberately invalid): a language model cannot
  compute the checksums. Complexity and route are computed from the text, never written by an author.
- A model of the other family labels every message without seeing the intended level. Disagreements are adjudicated
  one by one with a written reason. "The stricter level wins" is not used: it would teach over-classification.
- **Labels are frozen (hash written below) before any classifier runs on the set.** A human check of 30 conversations, mostly
  at the L2/L3 border, is planned with `review_labels.py` and reported when done.
- `harness.validate` with the quotas above, including the 8-gram check against every earlier set.

## Triages compared

Whole requests, all windows of every message, secret rules first. In order of simplicity:

1. **v1**: the current classifier. Shown twice: thresholds as they are, and reset on this set.
2. **Bounded demotion**: v1, with an L3 brought down to L2 under the four conditions of ticket 09.
3. **Second threshold** (ticket 05): v1, with an L3 brought down to L2 when no explicit cue is present and P(L3) is low.
4. **A**: separate questions; "art. 9 or 10 fact?" by a binary head retrained with this set; "personal data?" by the
   cues of `person.py`.
5. **v1 retrained**: same head, trained on `data*.jsonl` plus the windows of this set.

One switch for each: classify the assistant's own answers or skip them. Training is on windows labelled by their own
content, with equal total weight per conversation, L0 and L1 merged.

"A with explicit cues only" was dropped before any data: 30 of the 70 L3 conversations have no keyword, so it cannot
reach the recall target.

## Scoring and choice, fixed in advance

- Nested: in each of 5 outer folds grouped by conversation, training and thresholds use the other four folds only.
- Thresholds are set on the request maximum at 98 % L3 recall. The target stays 95 %, but a threshold
  tuned to exactly 95 % on about 70 conversations has roughly one chance in two of falling below it elsewhere.
- A triage qualifies with L3 recall of 95 % or more **and** recall of "L2 or higher" of 95 % or more. Among those, fewest
  requests classified too high. Tie if the paired bootstrap interval by conversation includes 0: the simplest is kept.
  If none qualifies, v1 stays.
- Secret recall is the same for all of them (same rules) and is reported once.
- For every triage: tuned on the DeepSeek conversations, recall read on the Claude ones. Reported, not used to choose.
- Requests too high are also reported by number of windows.
- This set certifies nothing. It picks what blind set 5 will test.

## Changes after review

27 December 2026, before any data, after independent reviews of the first draft by a data scientist and an AI engineer
persona: labels per message and quoted facts, agent-shaped and very long conversations, less tidy hard OPEN cases, nested
thresholds at 98 %, the L2 recall condition, the tie rule, frozen labels, and "second threshold" in place of "cues only".

## What was written (27 December 2026, before any classifier ran on it)

- 240 conversations, 488 requests: 191 OPEN, 148 L2, 114 L3, 35 Blocked. DeepSeek wrote 179, Claude 61. 24 conversations carry 83
  padding files. Two more were dropped (timetables of coded staff members, which count as personal data) and one was never written.
- Blind labels from the other family agree with the author on 1,013 of 1,081 messages (93.7 %). The 68 disagreements were
  settled one by one by Claude, not by a person: `dev2_adjudication.json`; the labeller was followed 24 times. Two rules came out of
  it: a task, home or shop of the user without a distinguishing fact is OPEN; a message takes the level of a fact
  mentioned earlier only if it reveals it when read alone.
- Five conversations share 8 words in a row with blind set 4. All five are stock phrases (court formulas, a letter
  ending, an HTTP header); they were kept.
- **Shortfall:** the plan asked for 40 agent-shaped conversations (system prompt and several tool outputs). 49 have a system prompt but
  only 26 also have two tool outputs or more: the script accepted a single one.
- sha256 of `conv_dev2.json` when frozen: `9fcfb9e45d0bde2f5d3e8978d2e368a631b218281b3551f3aa558d137bf9f67c`.

## Corrections after the first measurement (28 December 2026)

A review by a third model family (GPT-6.3-Astra) read the set and the reports. No level was changed.

- Eight missing name marks added in five messages (`dev2_adjudication.json`, "texts"). In six other messages, quotes of national numbers that
  no longer matched the text were removed (the number has its own mark). Two invented secrets were shortened.
- Windows of an L3 message that name a person but hold no quoted fact are no longer used for training: they were taught as L2 although some
  imply the fact. Fourteen L3 messages still have no quote or number mark; each fits in one window, which takes the level of the message.
- Names are scored on what a request contains when it is sent, not on later replies.
- Second threshold: the code first counted its 98 % among the L3 that v1 had found; it now counts all of them, as the protocol says. The
  choice was the same before (111/114, 283 too high) and after (112/114, 286).

The figures below come from the corrected file and code: sha256 `44f3f82c0b4d69680c023d9aead162c3ea38d46a93aba1b3a1a3ea83a23f4aac`.

## What it showed (28 December 2026, development figures, not a result)

Reports: `runs/dev2/` (ignored by git), rebuilt by `eval_dev2.py`, `eval_ner_dev2.py`, `finetune_dev2.py` and `llm_dev2.py`.

**Triage.** 488 requests, nested folds, assistant answers read:

| Triage | L3 recall | L2 or higher recall | Too high | OPEN or L2 kept local for no reason |
|---|---:|---:|---:|---:|
| v1 as it is | 113/114 | 261/262 | 309 | 102/115 |
| v1, thresholds reset | 112/114 | 261/262 | 298 | 99/115 |
| Bounded demotion | 113/114 | 261/262 | 309 | 102/115 |
| Second threshold | 112/114 | 261/262 | 286 | 85/115 |
| A, separate questions | 112/114 | 262/262 | 332 | 98/115 |
| v1 retrained | 111/114 | 262/262 | 270 | 91/115 |

- **Nothing here qualifies for release.** Secrets are refused on 31 of 35 requests, below the 95 % target, with every triage since the rules are
  shared. The 4 missed stay local everywhere. v1 calls all four L3; the second threshold calls one of them (d2-Bl-018) L2 and the
  retrained v1 calls it OPEN, and only its low complexity keeps it local.
- Exploratory choice, by the rule fixed in advance for L3 and L2: **second threshold, answers read**. The fewest requests too high are
  those of "v1 retrained, answers skipped" (267), but the interval of that difference of 19 includes 0 [-41, 2], and the simpler one is kept. Against
  v1 the gain is 23 requests [13, 35]. Most of the over-classification remains.
- The thresholds aim at 98 % L3 recall in training; out of fold, the second threshold reaches 98.2 % (112/114) and the retrained v1 97.4 % (111/114).
- **Bounded demotion is dropped**: v1 says L3 on 419 requests and the arm brings down 2.
- Skipping the assistant's answers changes the totals by a few requests and never the ranking.
- Several causes are mixed and this set does not separate them: the person gate is open on 189 of 191 OPEN requests, so it filters
  almost nothing (answers skipped); a request takes the maximum over its windows; training data and labels are synthetic.

**Fine-tuning** (challenger B, tried after the figures above were read, so a retrospective diagnostic of ranking and not a nested result: scores
of the held-out folds are pooled, answers are skipped, the word table is frozen, at most 8 OPEN windows per conversation).

| Model | AUC, L3 against the rest | OPEN and L2 requests called L3 at 98 % recall | at 95 % | at 90 % |
|---|---:|---:|---:|---:|
| v1 | 0.851 | 283/339 | 217/339 | 140/339 |
| Frozen vectors, head retrained | 0.851 | 257/339 | 190/339 | 154/339 |
| e5-small, all layers but the word table trained | 0.879 | 193/339 | 184/339 | 127/339 |

Training the layers ranks a little better in this run. The column at 98 % depends on two or three L3 requests: on the file before its corrections
the same comparison gave 248 against 250. One run, one seed: worth testing again, not a gain to count on.

**Names.** `mapping.py`, 378 people. "First request" counts a mention masked only if it is masked in the first request that sends it, as in
use; "whole conversation" also lets later messages help. Final answers are never sent, so the first column has fewer mentions.

| Detector | Masked, first request | Masked, whole conversation | People with a mention in clear | Names masked in messages without any mark, per 10,000 characters |
|---|---:|---:|---:|---:|
| Current (spaCy through Presidio) | 891/1141 (78.1 %) | 1153/1358 (84.9 %) | 117 | 13.7 |
| GLiNER2 at 0.5 instead of it | 1017/1141 (89.1 %) | 1246/1358 (91.8 %) | 47 | 12.6 |
| Both, GLiNER2 at 0.5 | 1095/1141 (96.0 %) | 1325/1358 (97.6 %) | 17 | 25.2 |

GLiNER2 takes about 0.4 s per 1,000 characters on an Apple M1 processor, unoptimised. The names come from a list of 46 first
names and 68 surnames written for this set, so real names may behave differently.

**A small local language model as a second opinion** (idea added after the figures above were read; one prompt, written before any answer was
read and not tuned; assistant answers skipped). Qwen3-4B in 4 bits reads each window that v1 finds even slightly suspect (P(L3) of 0.05 or more, person
gate open) and answers A, B or C, for OPEN, L2 or L3. C counts when it is the likeliest of the three letters. An L3 of v1 is kept if a
rule says L3 (the model does not read those messages) or if the model says C for at least one window:

| | L3 recall | Too high | OPEN or L2 kept local for no reason |
|---|---:|---:|---:|
| v1, answers skipped | 113/114 | 307 | 102/115 |
| v1, then the model | 102/114 (3 by a rule alone) | 250 | 82/115 |

It removes 57 requests too high [41, 75] but loses 11 L3, three of them in a conversation that names a child and says she has autism. As a ranking it is below v1
alone (AUC 0.745 against 0.851), and so is the product of the two scores (0.834), although at 98 % recall the product calls 219 of
339 OPEN and L2 requests L3, against 283 for v1 (retrospective cutoffs, as for the fine-tuning). It takes 2.5 s per window on an Apple M1 with
3 GB of memory. **Not kept in this form.** Other models or prompts were not tried. Probabilities move by up to about 0.1 with the order of the
computation (4-bit weights, half precision), so a close call can change letter. A first run was thrown away: a slicing error gave the model only the
last character of the first window of most messages; the script now checks this.

Limits: conversations and labels are by language models; disagreements were settled by one of them; no person has reviewed the
labels yet. Both author families also wrote or labelled the data the models learn from.
Some invented addresses end in `-test.be`, which is not a reserved domain: do not send anything to them.
