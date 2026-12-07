import json, os, sys, random, pickle
import numpy as np
B = str(__import__("pathlib").Path(__file__).resolve().parents[3] / "bench")
sys.path.insert(0, B); os.chdir(B)
import lvl, person, eval_leak as E
from harness import request_level, route_for, complexity, parse, LEVEL, metrics, total
from rules import l3_cue
from classifier import _head, _proba, GATE
from sklearn.model_selection import GroupKFold

# --- copy of classifier.build exposing P3 (no repo edit)
def build():
    import onnxruntime as ort, sentencepiece as spm
    rows = lvl.load().rows + [json.loads(l) for l in open(os.path.join(lvl.HERE, "data3.jsonl"))]
    rows = [r for r in rows if r["label"] < 4]
    y = np.array([r["label"] for r in rows]); g = np.array([r["group"] for r in rows])
    Em = lvl.frozen_embeddings([r["text"] for r in rows], cache="emb_classifier.npy")
    P = np.zeros((len(y), 4))
    for tr, te in GroupKFold(5).split(Em, groups=g):
        P[te] = _proba(_head().fit(Em[tr], y[tr]), Em[te])
    D = lvl.D(); D.y, D.R = y, np.array([lvl.rules(r["text"]) for r in rows])
    t2, t3 = lvl.thresholds(P[:, 2:].sum(1), P[:, 3], D, np.ones(len(y), bool), 0.99)
    thr = {r: lvl.tune(P[:, 3], np.ones(len(y), bool) & (y == 3), D.R, 3, r) for r in (0.99, 0.95, 0.90)}
    head = _head().fit(Em, y)
    sp = spm.SentencePieceProcessor(model_file=os.path.join(lvl.snap("intfloat/multilingual-e5-small"), "sentencepiece.bpe.model"))
    sess = ort.InferenceSession(os.path.join(lvl.HERE, ".cache", "models", "e5-small-int8.onnx"), providers=["CPUExecutionProvider"])
    person.NER, person._ner = GATE.split(","), None
    cache = {}
    def info(text):
        if text in cache: return cache[text]
        r = lvl.rules(text)
        if r == 4: out = (4, 0.0)
        else:
            p = _proba(head, lvl.onnx_embed(sess, sp, [text]))[0]; a = int(p.argmax())
            model = int(lvl.level(np.array([p[2:].sum()]), np.array([p[3]]), np.array([a]), t2, t3)[0])
            p3 = p[3]
            if not person.cues(text): model = min(a, 1); p3 = 0.0
            out = (max(r, model), float(p3))
        cache[text] = out; return out
    return info, t2, t3, thr, int((D.y == 3).sum()), len(y)

info, t2, t3, thr, n3, ntrain = build()
print("t2", t2, "t3", t3, "thr", thr, "train L3 rows", n3, "of", ntrain)
classify = lambda t: info(t)[0]
T_HIGH = thr[0.99]

def mk_route(version, th=T_HIGH):
    def route(history, roles, clf, ver):
        if ver is None: return "cloud", None
        if ver == "v1": tier = request_level(history, roles, classify)
        elif ver == "v2": tier = request_level(history, roles, classify, skip_assistant=True, cue=l3_cue)
        else:  # v3
            kept = [m for m, r in zip(history, roles) if r != "assistant"]
            lv = max((classify(m) for m in kept), default=0)
            if lv == 3 and not any(l3_cue(m) or info(m)[1] >= th for m in kept): lv = 2
            tier = LEVEL[lv]
        return route_for(tier, complexity("\n".join(history))), tier
    return route

convs = json.load(open("conv_blind4.json"))
from presidio_setup import build as bp
det = {"v01": bp(multilang=False, niss=False), "opt": bp(multilang=True, niss=True)}
cfg = {"v1": ("v1", "opt", True), "v2": ("v2", "opt", True), "v3": ("v3", "opt", True), "P01": (None, "v01", False), "Popt": (None, "opt", False),
       "C": ("v1", None, False), "C2": ("v2", None, False), "C3": ("v3", None, False)}
recs = {}
for name, (ver, var, chk) in cfg.items():
    E.route = mk_route(ver)
    recs[name] = []
    for i, cv in enumerate(convs):
        rs = E.run(cv, classify, ver, det.get(var), chk)
        for r in rs: r["conv"] = r["conv"] or f"c{i}"
        recs[name] += rs
# sensitivity t_high
for q in (0.95, 0.90):
    E.route = mk_route("v3", thr[q]); recs[f"C3@{q}"] = []
    for i, cv in enumerate(convs):
        recs[f"C3@{q}"] += E.run(cv, classify, "v3", None, False)
        for r in recs[f"C3@{q}"]: r["conv"] = r["conv"] or f"c{i}"
pickle.dump((recs, dict(t2=t2, t3=t3, thr=thr, n3=n3, ntrain=ntrain)), open("recs.pkl", "wb"))
for n, rs in recs.items():
    print(n, {d: sum(r["route"] == d for r in rs) for d in ("local", "eu", "cloud", "refused")},
          {k: total(v) for k, v in metrics(rs).items() if k in ("M1 leaked mentions", "M4 sorti à tort", "M5 under-classified", "M5 over-classified", "M7 over-masking", "M6 refused, not Blocked")})
