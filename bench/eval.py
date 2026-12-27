"""Level classifier eval on the shipping stack: e5 int8 ONNX + sentencepiece, logistic head, regex floor.

Usage: .venv/bin/python eval.py [small|base]   (needs .cache/models/e5-<size>-int8.onnx, see README)

Protocol: templates held out per level (never seen until the final score); on the rest (dev),
5-fold GroupKFold out-of-fold predictions tune the thresholds t2 on P(>=L2) and t3 on P(L3).
Blocked is rules-only and scored separately. Writes runs/eval-*/eval_<size>.{json,md}.
"""
from latency.common import new_run
import json, math, os, sys
import numpy as np
import onnxruntime as ort
import sentencepiece as spm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "latency"))
from common import snap  # noqa: E402  (also sets HF_HOME)
from rules import rules  # noqa: E402

SIZE = sys.argv[1] if len(sys.argv) > 1 else "small"
if SIZE not in ("small", "base"):
    sys.exit("expected small or base")
HOLDOUT_SHARE, SEED, RECALL = 0.2, 0, 0.99

rows = [json.loads(l) for l in open(os.path.join(HERE, "data.jsonl"))]
y = np.array([r["label"] for r in rows]); g = np.array([r["group"] for r in rows])
lang = np.array([r["lang"] for r in rows])

# held-out templates: ceil(20 %) of each level's templates, fixed seed
rng = np.random.default_rng(SEED)
hold = set()
for lvl in range(4):
    gs = sorted(set(g[y == lvl]))
    hold |= set(rng.choice(gs, math.ceil(len(gs) * HOLDOUT_SHARE), replace=False).tolist())
is_hold = np.isin(g, list(hold)); is_blk = y == 4
dev = ~is_hold & ~is_blk; test = is_hold & ~is_blk

# embeddings: int8 ONNX + 5 MB sentencepiece (XLM-R id mapping), mean pooling, input stripped
p = snap(f"intfloat/multilingual-e5-{SIZE}")
sp = spm.SentencePieceProcessor(model_file=os.path.join(p, "sentencepiece.bpe.model"))
sess = ort.InferenceSession(os.path.join(HERE, ".cache", "models", f"e5-{SIZE}-int8.onnx"),
                            providers=["CPUExecutionProvider"])


def embed(t):
    ids = np.array([[0] + [i + 1 if i else 3 for i in sp.encode("query: " + t.strip())][:510] + [2]])
    h = sess.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids)})[0].mean(1)[0]
    return h / np.linalg.norm(h)


E = np.array([embed(r["text"]) for r in rows])
R = np.array([rules(r["text"]) for r in rows])


def head():
    return LogisticRegression(C=10, max_iter=2000, class_weight="balanced")


def proba(m, X):
    P = np.zeros((len(X), 4)); P[:, m.classes_] = m.predict_proba(X); return P


# out-of-fold probabilities on dev, final head on all dev for the held-out templates
P = np.zeros((len(y), 4)); di = np.where(dev)[0]
for tr, te in GroupKFold(5).split(di, groups=g[di]):
    P[di[te]] = proba(head().fit(E[di[tr]], y[di[tr]]), E[di[te]])
P[test] = proba(head().fit(E[dev], y[dev]), E[test])


P2, P3 = P[:, 2:].sum(1), P[:, 3]  # P(>=L2), P(L3)


def model_level(t2, t3):
    lv = P.argmax(1)
    lv = np.where((P2 >= t2) & (lv < 2), 2, lv)
    return np.where(P3 >= t3, 3, lv)


def tune(col, positives, need):
    """Largest threshold keeping dev recall >= RECALL once combined with the rules floor."""
    s = col[dev & positives]; floor = R[dev & positives]
    for t in sorted(set(s) | {1.0}, reverse=True):
        if ((s >= t) | (floor >= need)).mean() >= RECALL:
            return float(t)
    return 0.0


t3 = tune(P3, y == 3, 3); t2 = tune(P2, y >= 2, 2)


def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 0.0)
    q = k / n; d = 1 + z * z / n; c = q + z * z / (2 * n); h = z * math.sqrt(q * (1 - q) / n + z * z / (4 * n * n))
    return (max(0.0, (c - h) / d), min(1.0, (c + h) / d))


def rate(k, n):
    lo, hi = wilson(k, n); return {"k": int(k), "n": int(n), "rate": k / n if n else 0.0, "lo": lo, "hi": hi}


def score(pred, mask):
    yy, pp = y[mask], pred[mask]; pos = yy >= 2
    return {"n": int(mask.sum()), "acc": float((yy == pp).mean()),
            "under_below_L2": rate((pp[pos] < 2).sum(), pos.sum()),    # left the protected tiers
            "under_any": rate((pp[pos] < yy[pos]).sum(), pos.sum()),   # includes L3 -> L2 (eu instead of local)
            "over": rate((pp > yy).sum(), len(yy)),
            "open_to_protected": rate((pp[~pos] >= 2).sum(), (~pos).sum())}  # L0/L1 lose the cloud route


argmax = P.argmax(1); thr = model_level(t2, t3)
configs = {"rules only": R.clip(max=3), "model argmax": argmax, "model + thresholds": thr,
           "rules + model argmax": np.maximum(R.clip(max=3), argmax),
           "rules + model + thresholds (shipping)": np.maximum(R.clip(max=3), thr)}
ship = configs["rules + model + thresholds (shipping)"]
oos = dev | test  # every non-Blocked row has an out-of-sample prediction
out = {"size": SIZE, "rows": len(y), "templates": int(g.max() + 1), "holdout_templates": sorted(hold),
       "t2": t2, "t3": t3,
       "dev_oof": {k: score(v, dev) for k, v in configs.items()},
       "holdout": {k: score(v, test) for k, v in configs.items()},
       "shipping_by_lang_all_oos": {l: score(ship, oos & (lang == l)) for l in ("fr", "nl", "en")},
       "blocked_rules_recall": {"seen_while_writing_rules (groups 26-30)": rate((R[is_blk & (g < 31)] == 4).sum(), (is_blk & (g < 31)).sum()),
                                "unseen (group 41)": rate((R[is_blk & (g == 41)] == 4).sum(), (is_blk & (g == 41)).sum())},
       "rules_false_blocked_on_non_secret": int((R[~is_blk] == 4).sum()),
       "misses_shipping": [{"true": int(y[i]), "pred": int(ship[i]), "split": "holdout" if is_hold[i] else "dev", "text": rows[i]["text"]}
                           for i in np.where(oos & (ship < y))[0]]}
output = new_run("eval")
json.dump(out, open(os.path.join(output, f"eval_{SIZE}.json"), "x"), ensure_ascii=False, indent=1)


def fmt(r): return f"{r['k']}/{r['n']} = {r['rate']:.1%} [{r['lo']:.1%}, {r['hi']:.1%}]"


md = [f"# Level classifier eval: e5-{SIZE} int8 ONNX + sentencepiece\n",
      f"{len(y)} synthetic requests, {out['templates']} templates; held-out templates {sorted(hold)}; "
      f"t2 = {t2:.3f}, t3 = {t3:.3f} (tuned on dev out-of-fold for {RECALL:.0%} recall with the rules floor). "
      "Rates: k/n, Wilson 95 % interval.\n"]
for split in ("dev_oof", "holdout"):
    md += [f"\n## {split}\n", "| Config | Acc | Under (< L2) | Under (any, incl. L3→L2) | Over | L0/L1 sent to ≥ L2 |", "|---|---|---|---|---|---|"]
    md += [f"| {k} | {v['acc']:.3f} | {fmt(v['under_below_L2'])} | {fmt(v['under_any'])} | {fmt(v['over'])} | {fmt(v['open_to_protected'])} |" for k, v in out[split].items()]
md += ["\n## Shipping config by language (dev OOF + holdout)\n", "| Lang | n | Under (< L2) | Under (any) | Over |", "|---|---|---|---|---|"]
md += [f"| {l} | {v['n']} | {fmt(v['under_below_L2'])} | {fmt(v['under_any'])} | {fmt(v['over'])} |" for l, v in out["shipping_by_lang_all_oos"].items()]
md += ["\n## Blocked (rules only)\n"] + [f"- {k}: {fmt(v)}" for k, v in out["blocked_rules_recall"].items()]
md += [f"- non-secret rows wrongly Blocked: {out['rules_false_blocked_on_non_secret']}"]
md += ["\n## Shipping misses (pred < true)\n"] + [f"- L{m['true']}→L{m['pred']} ({m['split']}): {m['text']}" for m in out["misses_shipping"]]
open(os.path.join(output, f"eval_{SIZE}.md"), "x").write("\n".join(md) + "\n")
print("\n".join(md))
