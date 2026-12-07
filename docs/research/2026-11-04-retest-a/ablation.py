"""Why do public requests reach L3 under A+ids? Diagnostic only on spent blind set 4, no gain number.

For each true-OPEN request predicted L3 (recs.pkl from retest.py, run "A+ids"): does an explicit l3_cue appear in the
request, or did the binary art. 9 head alone raise it; and which person.cues fire. Messages are the conversation's
own turns before the request (the run's restored answers are approximated by the authored ones).
Run: bench/.venv/bin/python ablation.py   (needs recs.pkl; spaCy models, no e5, no Presidio)
"""
import collections, json, os, pickle, sys
HERE = os.path.dirname(os.path.abspath(__file__))
B = str(__import__("pathlib").Path(HERE).parents[2] / "bench")
sys.path.insert(0, B); os.chdir(B)
import person
from classifier import GATE
from harness import parse
from rules import l3_cue

person.NER, person._ner = GATE.split(","), None
# recs.pkl is written by retest.py in this folder (git-ignored, never downloaded): a trusted local file
recs = pickle.load(open(os.path.join(HERE, "recs.pkl"), "rb"))["A+ids"]
convs = {c["id"]: parse(c) for c in json.load(open("conv_blind4.json"))}
hits = [r for r in recs if r["expect"]["level"] == "OPEN" and r["pred"] == "L3"]
src, cues, only = collections.Counter(), collections.Counter(), collections.Counter()
for r in hits:
    turns = convs[r["conv"]]["turns"]
    ends = [i for i, t in enumerate(turns) if t["role"] == "assistant"]
    msgs = [t["text"] for t in turns[:ends[r["req"]]]]
    src["l3_cue explicite" if any(l3_cue(m) for m in msgs) else "tête binaire seule"] += 1
    fired = {c for m in msgs for c in person.cues(m)}
    cues.update(fired)
    only[" + ".join(sorted(fired)) or "aucun"] += 1
out = [f"# Ablation : publiques classées L3 (A+ids), jeu n°4 dépensé, diagnostic seulement\n",
       f"n = {len(hits)} requêtes OPEN prédites L3\n", "## Source de l'indice art. 9\n"]
out += [f"- {k} : {v}" for k, v in src.most_common()]
out += ["\n## Indices « personne » qui se déclenchent (une requête peut en avoir plusieurs)\n"]
out += [f"- {k} : {v}" for k, v in cues.most_common()]
out += ["\n## Combinaisons\n"] + [f"- {k} : {v}" for k, v in only.most_common(8)]
print("\n".join(out))
open(os.path.join(HERE, "ablation.md"), "w").write("\n".join(out) + "\n")
