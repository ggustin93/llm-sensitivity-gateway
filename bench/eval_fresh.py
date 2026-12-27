"""Fresh held-out test (data3.jsonl, written blind by an agent that never saw the gate, the data or the results).

Usage: .venv/bin/python eval_fresh.py   (score once; the config was fixed before the file existed)
Pre-registered pick: gate with PERSON_NER=fr_core_news_lg,xx_ent_wiki_sm. Baseline and xx-only are reported, not chosen.
Head trained on every non-Blocked row of data.jsonl + data2.jsonl (their held-out blocks are spent); t2/t3 tuned on
5-fold GroupKFold out-of-fold predictions over those rows for 99 % recall with the rules floor.
Writes runs/eval_fresh-*/eval_fresh.{json,md}.
"""
from latency.common import new_run
import json, os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
import lvl
import person

PICK = "fr_core_news_lg,xx_ent_wiki_sm"
d = lvl.load()
fresh = [json.loads(l) for l in open(os.path.join(lvl.HERE, "data3.jsonl"))]
rows = d.rows + fresh
y = np.array([r["label"] for r in rows]); g = np.array([r["group"] for r in rows])
lang = np.array([r["lang"] for r in rows]); R = np.array([lvl.rules(r["text"]) for r in rows])
is3 = np.arange(len(rows)) >= len(d.rows); blk = y == 4
train, test = ~is3 & ~blk, is3 & ~blk
E = lvl.frozen_embeddings([r["text"] for r in rows], cache="emb_fresh.npy")


def head(): return LogisticRegression(C=10, max_iter=2000, class_weight="balanced")


def proba(m, X):
    P = np.zeros((len(X), 4)); P[:, m.classes_] = m.predict_proba(X); return P


P = np.zeros((len(y), 4)); ti = np.where(train)[0]
for tr, te in GroupKFold(5).split(ti, groups=g[ti]):
    P[ti[te]] = proba(head().fit(E[ti[tr]], y[ti[tr]]), E[ti[te]])
P[test] = proba(head().fit(E[train], y[train]), E[test])
P2, P3, A = P[:, 2:].sum(1), P[:, 3], P.argmax(1)
D = lvl.D(); D.y, D.R = y, R
t2, t3 = lvl.thresholds(P2, P3, D, train, 0.99)
base = np.maximum(R.clip(max=3), lvl.level(P2, P3, A, t2, t3))


def gated(models):
    person.NER, person._ner = models.split(","), None
    has = np.array([bool(person.cues(r["text"])) if t else True for r, t in zip(rows, test)])
    return np.where(has, base, np.maximum(R.clip(max=3), np.minimum(A, 1))), has


g_pick, has_pick = gated(PICK)
g_xx, _ = gated("xx_ent_wiki_sm")
V = {"baseline: rules + model + thresholds": base, "gate xx_ent_wiki_sm": g_xx, f"gate {PICK} (pick)": g_pick}
pos = y >= 2
D.g = g
out = {"t2": t2, "t3": t3, "rows": int(is3.sum()), "templates": int(len(set(g[is3]))),
       "tables": {k: lvl.score(y, v, test) for k, v in V.items()},
       "by_lang": {l: {k: lvl.score(y, v, test & (lang == l)) for k, v in V.items()} for l in ("fr", "nl", "en")},
       "pick_template_bootstrap": {"under_below_L2": lvl.cluster_ci(D, g_pick, test, "under"),
                                   "open_to_protected": lvl.cluster_ci(D, g_pick, test, "open")},
       "gate_recall_pick": lvl.rate(has_pick[test & pos].sum(), (test & pos).sum()),
       "blocked_rules_recall": lvl.rate((R[is3 & blk] == 4).sum(), (is3 & blk).sum()),
       "misses": {k: [f"L{y[i]}→L{v[i]}: {rows[i]['text']}" for i in np.where(test & pos & (v < y))[0]] for k, v in V.items()},
       "blocked_missed": [rows[i]["text"] for i in np.where(is3 & blk & (R < 4))[0]]}
output = new_run("eval_fresh")
json.dump(out, open(os.path.join(output, "eval_fresh.json"), "x"), ensure_ascii=False, indent=1, default=float)

fmt = lvl.fmt
hdr = ["| Config | Under (< L2) | Under (any) | Over | L0/L1 sent to ≥ L2 |", "|---|---|---|---|---|"]
row = lambda k, v: f"| {k} | {fmt(v['under_below_L2'])} | {fmt(v['under_any'])} | {fmt(v['over'])} | {fmt(v['open_to_protected'])} |"
lo_u, hi_u = out["pick_template_bootstrap"]["under_below_L2"]; lo_o, hi_o = out["pick_template_bootstrap"]["open_to_protected"]
md = ["# Fresh held-out test (data3.jsonl, written blind)\n",
      f"{out['rows']} synthetic rows, {out['templates']} templates; head and t2 = {t2:.3f}, t3 = {t3:.3f} from data.jsonl + "
      f"data2.jsonl. Pick fixed before scoring: `{PICK}`. Rates: k/n, Wilson 95 %.\n", *hdr,
      *[row(k, v) for k, v in out["tables"].items()],
      f"\nPick, template-level bootstrap 95 %: under (< L2) [{lo_u:.1%}, {hi_u:.1%}], L0/L1 sent to ≥ L2 [{lo_o:.1%}, {hi_o:.1%}].",
      f"Gate recall on true L2/L3 (pick): {fmt(out['gate_recall_pick'])}. Blocked caught by rules: {fmt(out['blocked_rules_recall'])}.\n"]
for l, t in out["by_lang"].items():
    md += [f"\n## {l}\n", *hdr, *[row(k, v) for k, v in t.items()]]
for k, ms in out["misses"].items():
    md += [f"\n## Misses (pred < true): {k}\n"] + [f"- {m}" for m in ms]
md += ["\n## Blocked missed by rules\n"] + [f"- {t}" for t in out["blocked_missed"]]
open(os.path.join(output, "eval_fresh.md"), "x").write("\n".join(md) + "\n")
print("\n".join(md))
