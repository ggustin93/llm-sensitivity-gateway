"""Shared pieces for the data / training / calibration experiments (exp.py, ft.py, final.py).

Same data split logic, tokenizer, int8 embedding, Wilson and threshold rule as eval.py (which runs as a script
and cannot be imported; it stays untouched so the parallel work does not conflict).
"""
import hashlib, io, json, math, os, sys, tempfile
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
def windows(sp, text, overlap=64):
    """XLM-R IDs. Keep the query prefix on every window and the original first 512 IDs."""
    pieces = sp.encode("query: " + text.strip())
    prefix = sp.encode("query:")
    if pieces[:len(prefix)] != prefix:
        raise ValueError("unexpected SentencePiece query prefix")
    width = 510 - len(prefix)
    if not 0 <= overlap < width:
        raise ValueError("invalid window overlap")
    body = pieces[len(prefix):]
    start = 0
    while True:
        chunk = prefix + body[start:start + width]
        yield [0] + [i + 1 if i else 3 for i in chunk] + [2]
        if start + width >= len(body):
            break
        start += width - overlap


def ids(sp, t):
    # Frozen training vectors keep the historical one-vector-per-row recipe.
    return next(windows(sp, t))


EMBED = b"query prefix, 510 pieces, mean pooling, unit norm"  # change it when ids() or onnx_embed() changes


def cache_key(model, tokenizer, texts):
    """One digest over the embedding recipe, the two model files and the texts."""
    h = hashlib.sha256(EMBED)
    for f in (model, tokenizer):
        with open(f, "rb") as stream:
            h.update(hashlib.file_digest(stream, "sha256").digest())
    for t in texts:
        h.update(hashlib.sha256(t.encode()).digest())
    return h.hexdigest()


def seal(key, data):
    return f"{key} {hashlib.sha256(data).hexdigest()}".encode()


def cached(path, key):
    """The saved array, only if its key file names these inputs and these very bytes; else None."""
    try:
        with open(path, "rb") as f:
            data = f.read()
        with open(path + ".key", "rb") as f:
            found = f.read()
    except OSError:
        return None
    return np.load(io.BytesIO(data)) if found == seal(key, data) else None


def store(path, key, E):
    """Array, then its key file, each put in place whole. A run stopped in between leaves a pair that cached() refuses."""
    buf = io.BytesIO(); np.save(buf, E); data = buf.getvalue()
    for name, content in ((path, data), (path + ".key", seal(key, data))):
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(content)
            os.replace(tmp, name)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)


def frozen_embeddings(texts, size="small", cache="emb_frozen.npy"):
    import onnxruntime as ort, sentencepiece as spm
    path = os.path.join(HERE, ".cache", cache)
    model = os.path.join(HERE, ".cache", "models", f"e5-{size}-int8.onnx")
    vocab = os.path.join(snap(f"intfloat/multilingual-e5-{size}"), "sentencepiece.bpe.model")
    key = cache_key(model, vocab, texts)
    E = cached(path, key)
    if E is None:
        sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
        E = onnx_embed(sess, spm.SentencePieceProcessor(model_file=vocab), texts)
        store(path, key, E)
    return E


def onnx_embed(sess, sp, texts):
    return embed_ids(sess, (ids(sp, t) for t in texts))


def embed_ids(sess, chunks):
    out = []
    for chunk in chunks:
        x = np.array([chunk])
        h = sess.run(None, {"input_ids": x, "attention_mask": np.ones_like(x)})[0].mean(1)[0]
        out.append(h / np.linalg.norm(h))
    return np.array(out)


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


if __name__ == "__main__":  # self-check of the embedding cache (no model needed)
    class Tokenizer:
        def encode(self, text):
            return [4, 5] + list(range(10, 10 + len(text.removeprefix("query:").strip())))

    for size, count in ((0, 1), (508, 1), (509, 2), (952, 2), (953, 3)):
        chunks = list(windows(Tokenizer(), "x" * size))
        assert len(chunks) == count and all(c[:3] == [0, 5, 6] and c[-1] == 2 and len(c) <= 512 for c in chunks)
        assert chunks[0][3:-1] + [i for c in chunks[1:] for i in c[67:-1]] == list(range(11, 11 + size))

    with tempfile.TemporaryDirectory() as tmp:
        model, vocab, path = (os.path.join(tmp, name) for name in ("model", "vocab", "emb.npy"))

        def write(f, data):
            with open(f, "wb") as stream:
                stream.write(data)
        write(model, b"weights"); write(vocab, b"pieces")
        key = cache_key(model, vocab, ["bonjour", "dag"])
        assert key == cache_key(model, vocab, ["bonjour", "dag"])
        for other in (["bonjour", "hallo"], ["dag", "bonjour"], ["bonjourdag"], ["bonjour", "dag", ""]):
            assert key != cache_key(model, vocab, other), other  # the old test (same number of rows) accepted the first two
        write(vocab, b"other pieces")
        other_vocab = cache_key(model, vocab, ["bonjour", "dag"])
        write(vocab, b"pieces"); write(model, b"other weights")
        assert len({key, other_vocab, cache_key(model, vocab, ["bonjour", "dag"])}) == 3
        A, B = np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([[0.5, 0.5], [0.25, 0.75]])
        assert cached(path, key) is None  # nothing saved yet
        store(path, key, A)
        assert (cached(path, key) == A).all() and cached(path, other_vocab) is None
        np.save(path, B)  # a run for other inputs stopped after the array and before the key file
        assert cached(path, key) is None and cached(path, other_vocab) is None
        store(path, other_vocab, B)
        assert (cached(path, other_vocab) == B).all() and cached(path, key) is None
        for junk in (b"\xff", b"0" * 64, b""):  # unreadable key, key of the first format, empty key
            write(path + ".key", junk)
            assert cached(path, other_vocab) is None
        os.remove(path + ".key")
        assert cached(path, other_vocab) is None
        assert sorted(os.listdir(tmp)) == ["emb.npy", "model", "vocab"]  # no temporary file left
    print("lvl self-check ok")
