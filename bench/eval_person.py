"""Factored decision: the model may raise a request to L2/L3 only if it points to a person (person.py).

Usage: .venv/bin/python eval_person.py [--holdout]
Data and split from lvl.py (old data.jsonl + new data2.jsonl). e5-small int8 frozen + logistic head trained on
all dev rows; 5-fold GroupKFold out-of-fold on dev tunes t2/t3 for 99 % recall with the rules floor (eval.py).
Gate: no person cue -> the model is capped at L1 (rules floor still applies). Dev only by default;
--holdout scores both held-out blocks (old templates, new `hold` rows) once. Writes runs/eval_person-*/eval_person.{json,md}.
"""
from latency.common import new_run
import json, os, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
import lvl
from person import cues

HOLDOUT = "--holdout" in sys.argv
d = lvl.load(); y, R = d.y, d.R.clip(max=3)
E = lvl.frozen_embeddings([r["text"] for r in d.rows])


def head(): return LogisticRegression(C=10, max_iter=2000, class_weight="balanced")


def proba(m, X):
    P = np.zeros((len(X), 4)); P[:, m.classes_] = m.predict_proba(X); return P


P = np.zeros((len(y), 4)); di = np.where(d.dev)[0]
for tr, te in GroupKFold(5).split(di, groups=d.g[di]):
    P[di[te]] = proba(head().fit(E[di[tr]], y[di[tr]]), E[di[te]])
hold = d.hold_old | d.hold_new
if HOLDOUT:
    P[hold & ~d.blk] = proba(head().fit(E[d.dev], y[d.dev]), E[hold & ~d.blk])
P2, P3, A = P[:, 2:].sum(1), P[:, 3], P.argmax(1)
t2, t3 = lvl.thresholds(P2, P3, d, d.dev, 0.99)
C = [cues(r["text"]) for r in d.rows]; has_p = np.array([bool(c) for c in C])
base = lvl.ship(d, P2, P3, A, t2, t3)
gate = np.where(has_p, base, np.maximum(R, np.minimum(A, 1)))
V = {"baseline: rules + model + thresholds": base, "gate: no person -> cap L1": gate}

pos = (y >= 2) & ~d.blk
masks = {"dev old": d.dev & d.is_old, "dev new": d.dev & ~d.is_old, "dev all": d.dev}
if HOLDOUT:
    masks |= {"held-out old": d.hold_old & ~d.blk, "held-out new": d.hold_new & ~d.blk, "held-out all": hold & ~d.blk}
out = {"t2": t2, "t3": t3,
       "tables": {m: {k: lvl.score(y, v, mk) for k, v in V.items()} for m, mk in masks.items()},
       "gate_recall": {m: lvl.rate(has_p[mk & pos].sum(), (mk & pos).sum()) for m, mk in masks.items()},
       "by_lang": {f"{m} {l}": {k: lvl.score(y, v, mk & (d.lang == l)) for k, v in V.items()}
                   for m, mk in masks.items() if m.endswith("all") for l in ("fr", "nl", "en")},
       "gate_misses": [f"[{m}] L{y[i]}: {d.rows[i]['text']}" for m, mk in masks.items() if not m.endswith("all")
                       for i in np.where(mk & pos & ~has_p)[0]],
       "misses": [f"[{m}] L{y[i]}→L{gate[i]}: {d.rows[i]['text']}" for m, mk in masks.items() if not m.endswith("all")
                  for i in np.where(mk & pos & (gate < y))[0]],
       "still_promoted": [f"[{m}] {d.rows[i]['text']} [{','.join(C[i])}]" for m, mk in masks.items() if not m.endswith("all")
                          for i in np.where(mk & ~pos & (gate >= 2))[0]]}
output = new_run("eval_person")
json.dump(out, open(os.path.join(output, "eval_person.json"), "x"), ensure_ascii=False, indent=1)

fmt = lvl.fmt
md = ["# Person-reference gate on e5-small int8 + rules (data.jsonl + data2.jsonl)\n",
      f"Head trained on all dev rows; t2 = {t2:.3f}, t3 = {t3:.3f} (dev OOF, 99 % recall with the rules floor). "
      "Rates: k/n, Wilson 95 % (rows of a template are not independent: intervals are optimistic).\n",
      "## Gate recall on true L2/L3 (person cue found)\n"] + [f"- {m}: {fmt(r)}" for m, r in out["gate_recall"].items()]
for name, tab in (("tables", out["tables"]), ("by_lang", out["by_lang"])):
    md += [f"\n## {name}\n", "| Split | Config | Acc | Under (< L2) | Under (any, incl. L3→L2) | Over | L0/L1 sent to ≥ L2 |",
           "|---|---|---|---|---|---|---|"]
    md += [f"| {m} | {k} | {v['acc']:.3f} | {fmt(v['under_below_L2'])} | {fmt(v['under_any'])} | {fmt(v['over'])} | {fmt(v['open_to_protected'])} |"
           for m, t in tab.items() for k, v in t.items()]
for k in ("gate_misses", "misses", "still_promoted"):
    md += [f"\n## {k} (gate)\n"] + [f"- {t}" for t in out[k]]
open(os.path.join(output, "eval_person.md"), "x").write("\n".join(md) + "\n")
print("\n".join(md))
