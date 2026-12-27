"""Dev-only experiments on frozen int8 e5-small embeddings: data size and head variants (never touches held-out rows).

Usage: .venv/bin/python exp.py   -> prints tables, writes runs/exp-*/exp_frozen.json
"""
from latency.common import new_run
import json, os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from lvl import *

d = load(); E = frozen_embeddings([r["text"] for r in d.rows])
di = np.where(d.dev)[0]; old_dev, new_dev = d.dev & d.is_old, d.dev & ~d.is_old
print(f"rows {len(d.rows)}  dev {d.dev.sum()} (old {old_dev.sum()}, new {new_dev.sum()})  dev positives {(d.y[d.dev] >= 2).sum()}  "
      f"templates dev {len(set(d.g[d.dev]))}  hold_old {d.hold_old.sum()} hold_new {d.hold_new.sum()} (unscored here)")


def lr(C=10, bal=True):
    return LogisticRegression(C=C, max_iter=3000, class_weight="balanced" if bal else None)


def p4(m, X):
    P = np.zeros((len(X), 4)); P[:, m.classes_] = m.predict_proba(X); return P


def head_multinomial(C=10, bal=True):
    def f(Xt, yt, Xe):
        P = p4(lr(C, bal).fit(Xt, yt), Xe); return P[:, 2:].sum(1), P[:, 3], P.argmax(1)
    return f


def head_binary(C=10):  # separate binary heads for >=L2 and L3; 4-class argmax from the baseline head
    def f(Xt, yt, Xe):
        P = p4(lr(10).fit(Xt, yt), Xe)
        return (lr(C).fit(Xt, yt >= 2).predict_proba(Xe)[:, 1], lr(C).fit(Xt, yt == 3).predict_proba(Xe)[:, 1], P.argmax(1))
    return f


def head_ordinal(C=10):  # cumulative binary heads >=L1, >=L2, >=L3
    def f(Xt, yt, Xe):
        c = [lr(C).fit(Xt, yt >= k).predict_proba(Xe)[:, 1] for k in (1, 2, 3)]
        A = (np.array(c) >= 0.5).sum(0)
        return c[1], c[2], A
    return f


def oof(head, train_mask, eval_mask, k=5):
    """Out-of-fold (GroupKFold by template) on eval_mask rows; rows outside train_mask are never used for training."""
    out = [np.zeros(len(d.y)) for _ in range(2)] + [np.zeros(len(d.y), int)]
    ei = np.where(eval_mask & train_mask)[0]
    for tr, te in GroupKFold(k).split(ei, groups=d.g[ei]):
        extra = np.where(train_mask & ~eval_mask)[0]   # rows outside the OOF universe that may still train (none here)
        t = np.concatenate([ei[tr], extra]); r = head(E[t], d.y[t], E[ei[te]])
        for o, v in zip(out, r): o[ei[te]] = v
    return out


def report(name, P2, P3, A, mask, recalls=(1.0, 0.99, 0.95, 0.90), show=None):
    row = {}
    for r in recalls:
        t2, t3 = thresholds(P2, P3, d, mask, r)
        s = score(d.y, ship(d, P2, P3, A, t2, t3), mask)
        row[r] = (t2, t3, s)
    cells = " | ".join(f"{row[r][2]['open_to_protected']['rate']:.0%} (u {row[r][2]['under_any']['k']})" for r in recalls)
    print(f"| {name} | {cells} |")
    return row


hdr = "| variant | " + " | ".join(f"open@recall {r:.0%}" for r in (1.0, 0.99, 0.95, 0.90)) + " |\n|---|---|---|---|---|"
res = {}

print("\n## 1. Data: same head (LR C=10 balanced), evaluated on the same rows\n(open = % of dev L0/L1 sent to >= L2; u = L2/L3 rows below their level, any; thresholds tuned on the evaluated rows)")
print(hdr)
# old data only: train on old dev; new-dev rows are then genuinely unseen, old-dev rows are OOF
h = head_multinomial(); Po = oof(h, old_dev, old_dev); Pn = h(E[old_dev], d.y[old_dev], E[new_dev])
P2 = np.zeros(len(d.y)); P3 = np.zeros(len(d.y)); A = np.zeros(len(d.y), int)
for o, a in zip((P2, P3, A), Po): o[old_dev] = a[old_dev]
for o, a in zip((P2, P3, A), Pn): o[new_dev] = a
for nm, m in (("old-dev rows only", old_dev), ("new-dev rows only", new_dev), ("old+new dev rows", d.dev)):
    res["trained_old_only/" + nm] = report(f"trained on old dev only, eval {nm}", P2, P3, A, m)
Pc = oof(h, d.dev, d.dev)
for nm, m in (("old-dev rows only", old_dev), ("new-dev rows only", new_dev), ("old+new dev rows", d.dev)):
    res["trained_all_dev/" + nm] = report(f"trained on old+new dev OOF, eval {nm}", *Pc, m)

print("\n## 2. Heads on old+new dev (OOF, GroupKFold 5 by template)")
print(hdr)
for C in (0.3, 1, 3, 10, 30, 100):
    res[f"mn_C{C}"] = report(f"multinomial C={C} balanced", *oof(head_multinomial(C), d.dev, d.dev), d.dev)
res["mn_nobal"] = report("multinomial C=10 no class weight", *oof(head_multinomial(10, False), d.dev, d.dev), d.dev)
for C in (1, 10):
    res[f"bin_C{C}"] = report(f"binary heads (>=L2, L3) C={C}", *oof(head_binary(C), d.dev, d.dev), d.dev)
    res[f"ord_C{C}"] = report(f"ordinal cumulative heads C={C}", *oof(head_ordinal(C), d.dev, d.dev), d.dev)

output = new_run("exp")
json.dump({k: {str(r): {"t2": v[0], "t3": v[1], **v[2]} for r, v in x.items()} for k, x in res.items()},
          open(os.path.join(output, "exp_frozen.json"), "x"), indent=1)
