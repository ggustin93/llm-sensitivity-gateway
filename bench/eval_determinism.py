"""Is Presidio deterministic enough for a stateless mapping (v0.3)? Decides stateless vs session table.

Usage: nice -n 10 env OMP_NUM_THREADS=2 .venv/bin/python eval_determinism.py [conv_dev.json|conv_blind.json|conv_blind2.json]
Same Presidio config as eval_presidio.py. Conversations are synthetic, written for this test (not data*.jsonl); conv_dev.json and conv_blind.json are spent.
Each turn re-masks the whole history with mapping.mask_history. The fake model answers by reusing the placeholders
it was given in new sentences; its answer is restored and sent back in clear on the next turn, as a client does.
Checks: (A) same spans on repeat, (B) in a fresh process, (C) in reverse order; (D) a placeholder keeps its value
across turns; (E) a restored answer re-masks to what the model wrote; (F) no mapped value left in masked text;
(G) each person (a template field {surface|identity}, identity defaults to surface) gets one placeholder and
no ambiguous mention; (H) each mention is masked; (I) no placeholder stands for two people. F holds by construction.
Writes runs/eval_determinism-*/eval_determinism_<set>.{json,md}.
"""
from latency.common import new_run
import json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENTITIES = ["PERSON", "LOCATION", "EMAIL_ADDRESS", "PHONE_NUMBER", "IBAN_CODE"]

# turns: ("user"|"tool", text) or ("assistant", template); template fields name real values, replaced by their placeholder
SET = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] != "--spans" else "conv_dev.json"
CONVS = json.load(open(os.path.join(HERE, SET)))  # [[role, text]]; assistant text is a template, see above
TAG = os.path.splitext(os.path.basename(SET))[0].removeprefix("conv_")


def engine():
    from presidio_analyzer import AnalyzerEngine
    from presidio_analyzer.nlp_engine import NlpEngineProvider
    from presidio_analyzer.predefined_recognizers import PhoneRecognizer
    nlp = NlpEngineProvider(nlp_configuration={"nlp_engine_name": "spacy",
                                               "models": [{"lang_code": "fr", "model_name": "fr_core_news_lg"}]}).create_engine()
    an = AnalyzerEngine(nlp_engine=nlp, supported_languages=["fr"])
    an.registry.add_recognizer(PhoneRecognizer(supported_language="fr", supported_regions=("BE", "FR", "NL")))
    return lambda text: [(r.start, r.end, r.entity_type) for r in an.analyze(text=text, language="fr", entities=ENTITIES)]


if __name__ == "__main__" and sys.argv[1:2] == ["--spans"]:  # fresh-process worker for check B
    detect = engine()
    print(json.dumps([sorted(detect(t)) for t in json.load(sys.stdin)]))
    sys.exit()

sys.path.insert(0, HERE)
from mapping import mask_history, new_salt, restore, same_person  # noqa: E402

FIELD = re.compile(r"\{([^}|]+)(?:\|([^}]+))?\}")  # {surface} or {surface|identity}: who the mention really is


def resolve(surface, forms):
    """Placeholder a mention gets: its exact form, else the only placeholder with a compatible form, else None."""
    if surface in forms:
        return forms[surface]
    hits = {p for f, p in forms.items() if p.startswith("[PERSON_") and same_person(f, surface)}
    return hits.pop() if len(hits) == 1 else None


def speak(x, forms):
    """The fake model writes the placeholder it saw for the mention (or its person), else the value in clear."""
    return resolve(x[1], forms) or resolve(x[2] or x[1], forms) or x[1]


detect = engine()
log, texts = [], []
d_bad = e_bad = f_bad = g_bad = h_bad = i_bad = 0
n_ment = n_ids = 0
for ci, conv in enumerate(CONVS):
    salt = new_salt()
    history, prev = [], {}
    for role, text in conv:
        if role == "assistant":
            forms = {}
            _, m = mask_history(history, detect, forms, salt=salt)
            model_out = FIELD.sub(lambda x: speak(x, forms), text)
            history.append(restore(model_out, m))
        else:
            history.append(text)
        masked, m = mask_history(history, detect, salt=salt)
        if role == "assistant" and masked[-1] != model_out:  # (E)
            e_bad += 1; log.append({"conv": ci, "check": "E", "model_wrote": model_out, "re_masked": masked[-1]})
        changed = {p: (prev[p], m.get(p)) for p in prev if m.get(p) != prev[p]}
        if changed:  # (D)
            d_bad += 1; log.append({"conv": ci, "check": "D", "turn": len(history), "changed": changed})
        leaks = [v for v in m.values() for x in masked if v in x]
        if leaks:  # (F)
            f_bad += 1; log.append({"conv": ci, "check": "F", "turn": len(history), "left": leaks})
        prev = m
    forms = {}
    mask_history(history, detect, forms, salt=salt)
    mentions = dict.fromkeys((x[1], x[2] or x[1]) for r, t in conv if r == "assistant" for x in FIELD.finditer(t))
    by_id = {}
    for surface, ident in mentions:
        n_ment += 1
        p = resolve(surface, forms)
        if p is None and not any(same_person(f, surface) for f in forms):  # (H) never masked
            h_bad += 1; log.append({"conv": ci, "check": "H", "mention": surface})
        else:
            by_id.setdefault(ident, set()).add(p)  # None = ambiguous mention, counts as a split
    for ident, ps in by_id.items():
        n_ids += 1
        if len(ps) > 1 or None in ps:  # (G) one person, one placeholder
            g_bad += 1; log.append({"conv": ci, "check": "G", "person": ident, "placeholders": sorted(map(str, ps))})
    owners = {}
    for ident, ps in by_id.items():
        for p in ps - {None}:
            owners.setdefault(p, set()).add(ident)
    for p, ids in owners.items():
        if len(ids) > 1:  # (I) one placeholder, two people
            i_bad += 1; log.append({"conv": ci, "check": "I", "placeholder": p, "people": sorted(ids)})
    texts += history
    log.append({"conv": ci, "final_mapping": prev, "final_masked": masked})

spans = [sorted(detect(t)) for t in texts]
a_bad = sum(sorted(detect(t)) != s for _ in range(3) for t, s in zip(texts, spans))  # (A)
fresh = json.loads(subprocess.run([sys.executable, __file__, "--spans"], input=json.dumps(texts), capture_output=True,
                                  text=True, check=True).stdout)
b_bad = sum([tuple(x) for x in f] != s for f, s in zip(fresh, spans))  # (B)
c_bad = sum(sorted(detect(t)) != s for t, s in reversed(list(zip(texts, spans))))  # (C)

out = {"conversations": len(CONVS), "texts": len(texts),
       "checks": {"A repeat (3x)": f"{a_bad} / {3 * len(texts)} differ", "B fresh process": f"{b_bad} / {len(texts)} differ",
                  "C reverse order": f"{c_bad} / {len(texts)} differ",
                  "D placeholder changed value": f"{d_bad} turns",
                  "E restored answer re-masks differently": f"{e_bad} answers",
                  "F mapped value left in masked text (holds by construction)": f"{f_bad} turns",
                  "G value (template identity) with 2+ placeholders or an ambiguous mention": f"{g_bad} / {n_ids} values",
                  "H mention never masked": f"{h_bad} / {n_ment} mentions",
                  "I placeholder shared by 2+ values": f"{i_bad} placeholders"},
       "log": log}
output = new_run("eval_determinism")
json.dump(out, open(os.path.join(output, f"eval_determinism_{TAG}.json"), "x"), ensure_ascii=False, indent=1)
md = ["# Presidio determinism for a stateless mapping (fr_core_news_lg, spec v0.1 config)\n",
      f"Set `{SET}`: {len(CONVS)} synthetic conversations written for this test, {len(texts)} messages. Small set: it can show a problem, "
      "not prove its absence.\n", "| Check | Result |", "|---|---|", *[f"| {k} | {v} |" for k, v in out["checks"].items()],
      "\n## Differences\n", *([f"- {json.dumps(x, ensure_ascii=False)}" for x in log if "check" in x] or ["- none"])]
open(os.path.join(output, f"eval_determinism_{TAG}.md"), "x").write("\n".join(md) + "\n")
print("\n".join(md))
