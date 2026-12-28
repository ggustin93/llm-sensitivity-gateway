# Blind set 5 · proposed protocol (27 December 2026)

**Draft before authoring.** No new blind observations, human judgments or provider measurements are reported here.
Freeze the final protocol, sample size, author instructions and runnable configurations in public before
writing the test set. Any later change needs a dated explanation.

## Configuration under test

Decided on 27 December 2026: v0.1 is `C+Popt+R`, rules plus embedding model, optimised Presidio
on every tier including OPEN, then the final rules check. The other configurations are references.

Added on 28 December 2026, after development set 2 (`plan_dev2.md`): one exploratory triage arm, v1 with a **second threshold**.
It is not in `eval_leak.CONFIGS` yet. Before authoring, the threshold will be frozen in code, set on development set 2 only, with assistant replies included. The bounded demotion is dropped. Set 5 may not reuse the
scenarios, names or wording of that set.

## Questions and units

1. Primary comparison between `C+Popt+R` and `C+P01` in `eval_leak.CONFIGS`. For each conversation,
   did any request on a simulated external route contain an annotated sensitive mention detectable in clear?
   Compare discordant conversations with a two-sided exact McNemar test at 0.05. Include conversations
   with no external route in both arms. Report both counts, including the number with no exposure in either arm.
   Conversations are assumed independent. Report author-level results to expose style effects.
2. Report M1 overall and conditional on external routing, per-type counts, M2–M7, refusal rates,
   over-classification and actual destinations of missed secrets. Give paired 95% cluster bootstrap intervals
   for M1 differences (10,000 resamples, seed 0). Request-level p-values are nominal. All secondary tests
   are exploratory. Failure to detect a difference cannot establish equivalence.
3. Include the same requests with optimised Presidio alone, French Presidio alone and routing alone.
   These isolate the trade-off between masking and routing. A separate stock LiteLLM + Presidio integration
   comparison requires a working proxy, pinned versions and identical fixtures. Keep that result separate.
4. Report L3 and secret recall separately against the 95% targets, with uncertainty, and count any true
   L3 routed to cloud. Avoid claims of a sub-1% leak rate. Before freezing N, specify a minimum meaningful
   effect, expected discordance, author mix and sensitivity of power to clustering. Validate the quotas
   in `harness.validate` against the final design before creating a tag.

## Size (calculations, not results)

`python plan_power.py` prints these tables. The rates are assumptions chosen for the design. They do not
come from an earlier set.

Primary comparison, exact McNemar at 0.05, 10,000 simulations. A and B are the shares of conversations
exposed in one arm only. The second figure assumes ten authors whose
conversations are correlated: for discordant conversations, the direction (A only or B only) has an intraclass
correlation of 0.1 within an author.

| Conversations | A 2 %, B 8 % | A 3 %, B 7 % |
|---:|---:|---:|
| 100 | 36.0 % / 37.5 % | 15.2 % / 15.8 % |
| 300 | 89.7 % / 88.0 % | 52.5 % / 52.9 % |
| 600 | 99.8 % / 99.0 % | 85.9 % / 80.8 % |

With no true difference, the correlated scenario at 600 conversations still rejects in 9.3 % of simulations
instead of at most 5 %. The author effect must therefore be reported, and the p-value read with it.

Recall above 95 % (one-sided, 95 % confidence), for L3 and for secrets separately, if true recall is 98 %:

| Independent positives | Misses allowed | Power |
|---:|---:|---:|
| 59 | 0 | 30.4 % |
| 100 | 1 | 40.3 % |
| 300 | 8 | 84.9 % |

One positive per conversation is counted. Several positives in one conversation are worth less.
With the mix of development set 2 (70 L3 and 20 Blocked conversations of 240), 300 conversations would hold about 88 and 25. No miss would be allowed for L3
(power 17 %), and 25 secrets cannot demonstrate 95 % at all. A size of 300 therefore serves the primary comparison, not the recall targets.

**Size decided on 28 December 2026:** 300 conversations for the primary comparison, and a separate triage-only slice of short single-turn requests.

- With 10 % of discordant conversations, 300 conversations give about 89 % power for a gap of six points (2 % against 8 %) and 53 % for four points
  (3 % against 7 %). With the assumed author correlation and no true difference, the test rejects in 5.7 % of simulations. The smallest gap that
  matters and the share of each author are still to be fixed before freezing.
- The slice holds on its own 300 independent L3 positives, 300 independent secrets and a number of benign controls fixed in advance, so that
  flagging everything is not rewarded.
- For the slice only, each recall is tested separately with a one-sided exact binomial test at 5 %: at most eight misses in 300. False alarms are
  reported on the benign controls.
- The two groups are never pooled, and the slice never enters the leak rates. Short requests may differ in difficulty from whole conversations: a
  target met on the slice is not a target met on conversations. Recall on conversations is descriptive, on one request per conversation chosen by
  a rule fixed in advance.
- The current report does not do this yet: it uses all requests, Wilson intervals and point estimates. The slice, its scoring command and its
  independence assumptions are to be frozen with the main set.

## Authoring and review

- Synthetic conversations only. Use separate authors, including at least two humans or agents from a
  different model family. Archive prompts and model revisions where available. Keep a separately reported
  adversarial slice. Do not expose ordinary authors to code, results or previous examples.
- Include multilingual and mixed turns, pasted documents, tool outputs, late cues, ambiguous names,
  public look-alikes and placeholder-like input. Cap eligible mentions at 15 per conversation.
- Before the pick, have two human reviewers independently label a stratified sample of 30 conversations
  without model predictions (`review_labels.py`). Check spans, identity links, sensitivity and expected action. Record raw
  agreement, disagreements and adjudication. Keep original labels. Report automated labels separately.
- Before showing any rule output, record an independent judgment of whether a larger model is needed.
  Keep it keyed by conversation and turn, separate from the mechanical `expect.complexity` and
  `expect.route` fields used by the validator and M3. Compare simple versus non-simple predictions
  with these judgments descriptively (confusion matrix, precision and recall for “larger needed”).
  M3 combines a higher predicted tier and a local decision on an expected external OPEN/L2 request.
  The rendered history can change complexity. Neither M3 nor grid agreement establishes answer quality.

## Freeze and run

Commit the synthetic input, annotation records, code, lock and model revisions. Run
`python harness.py validate conv_blind5.json`, `python eval_leak.py dryrun conv_blind5.json` and the checks.
Publish an annotated `pick-blind5` tag on that clean commit before scoring. Record the public tag and
input digest. Score once with `python eval_leak.py conv_blind5.json`. Publish the results and register the
spent set together. Compare code and inputs with the tag. A public record cannot rule out unreported runs.

## Separate utility study

The following is a proposal for a separate experiment. It does not change the primary comparison,
sample sizes or scoring of blind set 5. Design it now and pilot the procedure offline. Simulated
replies and demo timings cannot establish the value of hybrid routing.

1. Use a separate set of synthetic tasks approved for both local and external processing. Include
   simple tasks, M3 cases and tasks selected for external routing. Use the final hybrid policy on
   fixed input histories to define disjoint strata before generating answers. Give M3 cases their
   own stratum, then group other tasks by simulated route and complexity. Freeze sampling, task mix,
   models, success rubric, minimum useful gain and resource budgets before collecting answers.
   Report each stratum separately. A deliberately enriched sample does not estimate the frequency of these cases in ordinary use.
2. Run the same tasks under local-only and hybrid policies, in random order, with the same masking,
   final checks and refusal rules. Only the hybrid arm can use an approved external route. Never
   override a local decision to obtain a remote answer. Use fake providers for blocked and restricted
   controls. Report any forbidden routing attempt as a safety failure.
3. Score task completion, unsupported statements and omissions with routes hidden and answer order
   randomised. Count refusals, timeouts and withheld answers as unsuccessful on eligible tasks.
   Report the paired difference in success (hybrid minus local-only) with a 95% bootstrap interval
   resampling whole task pairs, grouped by source conversation when tasks share a history.
   Pairs routed locally in both arms measure local performance. They cannot estimate the benefit
   of a remote answer. Report the actual routes alongside the assigned policies.
4. Record machine and runtime, provider/model revisions, prompt, decoding settings, token counts,
   dated prices and measurement boundaries. Report exposure, cold and warm end-to-end latency
   (p50/p95), peak local memory and total measured cost divided by successful tasks per arm.
   Include failed attempts in costs. If there are no successes, report the ratio as undefined.
   Identify unpriced components. Report energy separately where comparable, with estimates labelled.
