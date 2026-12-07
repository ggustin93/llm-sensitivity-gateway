"""Shared pieces for the data / training / calibration experiments (exp.py, ft.py, final.py).

Same data split logic, tokenizer, int8 embedding, Wilson and threshold rule as eval.py (which runs as a script
and cannot be imported; it stays untouched so the parallel work does not conflict).
"""
import json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "latency"))
from common import snap  # noqa: E402  (also sets HF_HOME)
from rules import rules  # noqa: E402


class D: pass


def load():
    """Old rows (groups 0-41, held-out templates as eval.py) + new rows (groups 42+, `hold` flag)."""
    d = D()
    old = [json.loads(l) for l in open(os.path.join(HERE, "data.jsonl"))]
    new = [json.loads(l) for l in open(os.path.join(HERE, "data2.jsonl"))]
    d.rows = old + new
    d.y = np.array([r["label"] for r in d.rows]); d.g = np.array([r["group"] for r in d.rows])
    d.lang = np.array([r["lang"] for r in d.rows]); d.is_old = np.arange(len(d.rows)) < len(old)
    yo, go = d.y[d.is_old], d.g[d.is_old]
    rng = np.random.default_rng(0); hold = set()  # eval.py's draw, SEED 0, 20 % per level
    for lvl in range(4):
        gs = sorted(set(go[yo == lvl])); hold |= set(rng.choice(gs, math.ceil(len(gs) * 0.2), replace=False).tolist())
    rec = json.load(open(os.path.join(HERE, "results", "eval_small.json")))["holdout_templates"]
    assert sorted(hold) == rec, "old held-out templates changed"
    d.hold_old = d.is_old & np.isin(d.g, list(hold))
    d.hold_new = np.array([bool(r.get("hold")) for r in d.rows])
    d.blk = d.y == 4
    d.dev = ~d.hold_old & ~d.hold_new & ~d.blk
    d.R = np.array([rules(r["text"]) for r in d.rows])
    return d


# ---- embeddings: int8 ONNX + 5 MB sentencepiece (XLM-R id mapping), mean pooling, input stripped
def ids(sp, t):
    return [0] + [i + 1 if i else 3 for i in sp.encode("query: " + t.strip())][:510] + [2]


def frozen_embeddings(texts, size="small", cache="emb_frozen.npy"):
    import onnxruntime as ort, sentencepiece as spm
    path = os.path.join(HERE, ".cache", cache)
    if os.path.exists(path) and len(np.load(path)) == len(texts): return np.load(path)
    sp = spm.SentencePieceProcessor(model_file=os.path.join(snap(f"intfloat/multilingual-e5-{size}"), "sentencepiece.bpe.model"))
    sess = ort.InferenceSession(os.path.join(HERE, ".cache", "models", f"e5-{size}-int8.onnx"), providers=["CPUExecutionProvider"])
    return onnx_embed(sess, sp, texts, path)


def onnx_embed(sess, sp, texts, save=None):
    out = []
    for t in texts:
        x = np.array([ids(sp, t)])
        h = sess.run(None, {"input_ids": x, "attention_mask": np.ones_like(x)})[0].mean(1)[0]
        out.append(h / np.linalg.norm(h))
    out = np.array(out)
    if save: np.save(save, out)
    return out


# ---- metrics (eval.py)
def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 0.0)
    q = k / n; dd = 1 + z * z / n; c = q + z * z / (2 * n); h = z * math.sqrt(q * (1 - q) / n + z * z / (4 * n * n))
    return (max(0.0, (c - h) / dd), min(1.0, (c + h) / dd))


def rate(k, n):
    lo, hi = wilson(k, n); return {"k": int(k), "n": int(n), "rate": k / n if n else 0.0, "lo": lo, "hi": hi}


def fmt(r): return f"{r['k']}/{r['n']} = {r['rate']:.1%} [{r['lo']:.1%}, {r['hi']:.1%}]"


def score(y, pred, mask):
    yy, pp = y[mask], pred[mask]; pos = yy >= 2
    return {"n": int(mask.sum()), "acc": float((yy == pp).mean()),
            "under_below_L2": rate((pp[pos] < 2).sum(), pos.sum()),
            "under_any": rate((pp[pos] < yy[pos]).sum(), pos.sum()),
            "over": rate((pp > yy).sum(), len(yy)),
            "open_to_protected": rate((pp[~pos] >= 2).sum(), (~pos).sum())}


def level(P2, P3, A, t2, t3):
    """eval.py's rule: argmax level A, raised to L2 when P(>=L2) >= t2, to L3 when P(L3) >= t3."""
    lv = np.where((P2 >= t2) & (A < 2), 2, A)
    return np.where(P3 >= t3, 3, lv)


def tune(col, mask_pos, floor, need, recall):
    """Largest threshold with recall >= `recall` on mask_pos once combined with the rules floor (eval.py)."""
    s = col[mask_pos]; fl = floor[mask_pos]
    for t in sorted(set(s) | {1.0}, reverse=True):
        if ((s >= t) | (fl >= need)).mean() >= recall: return float(t)
    return 0.0


def thresholds(P2, P3, d, mask, recall):
    return tune(P2, mask & (d.y >= 2), d.R, 2, recall), tune(P3, mask & (d.y == 3), d.R, 3, recall)


def ship(d, P2, P3, A, t2, t3):
    return np.maximum(d.R.clip(max=3), level(P2, P3, A, t2, t3))


def cluster_ci(d, pred, mask, which, B=2000, seed=0):
    """Bootstrap 95 % interval resampling whole templates (rows of a template are not independent)."""
    idx = np.where(mask)[0]; gs = np.unique(d.g[idx]); by = {k: idx[d.g[idx] == k] for k in gs}
    rng = np.random.default_rng(seed); out = []
    for _ in range(B):
        ii = np.concatenate([by[k] for k in rng.choice(gs, len(gs))]); yy, pp = d.y[ii], pred[ii]
        if which == "open": m = yy < 2; out.append((pp[m] >= 2).mean() if m.any() else np.nan)
        else: m = yy >= 2; out.append((pp[m] < 2).mean() if m.any() else np.nan)
    return tuple(np.nanpercentile(out, [2.5, 97.5]))
