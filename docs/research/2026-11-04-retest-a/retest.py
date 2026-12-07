"""Re-reading of spent blind set 4 with the secret rules and challenger A. Diagnostic only, no number.

A = separate questions, level = max, no chaining: secret? (rules.SECRETS) -> Blocked; art. 9 cue? (rules.l3_cue or a
binary L3 head on e5-small, threshold at 99 % out-of-fold recall on the training sets, as classifier.build) -> L3;
personal data? (person.cues: pronouns, roles, NER, e-mail/phone/IBAN) -> L2; else OPEN.
A_gate: same, but L3 only when the request also answers "personal data? yes".
Every config: Presidio optimised + fail-closed rules check. Run: nice bench/.venv/bin/python retest.py
"""
import collections, json, os, pickle, sys
import numpy as np
B = str(__import__("pathlib").Path(__file__).resolve().parents[3] / "bench")
sys.path.insert(0, B); os.chdir(B)
import lvl, person, eval_leak as E
from harness import request_level, route_for, complexity, LEVEL, metrics, total, wilson
from rules import l3_cue, rules
from classifier import _head, _proba, GATE
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

rows = lvl.load().rows + [json.loads(l) for l in open("data3.jsonl")]
rows = [r for r in rows if r["label"] < 4]
y = np.array([r["label"] for r in rows]); g = np.array([r["group"] for r in rows])
Em = lvl.frozen_embeddings([r["text"] for r in rows], cache="emb_classifier.npy")
D = lvl.D(); D.y, D.R = y, np.array([lvl.rules(r["text"]) for r in rows])
P = np.zeros((len(y), 4)); Pb = np.zeros(len(y))
binhead = lambda: LogisticRegression(C=10, max_iter=2000, class_weight="balanced")
for tr, te in GroupKFold(5).split(Em, groups=g):
    P[te] = _proba(_head().fit(Em[tr], y[tr]), Em[te])
    Pb[te] = binhead().fit(Em[tr], y[tr] == 3).predict_proba(Em[te])[:, 1]
t2, t3 = lvl.thresholds(P[:, 2:].sum(1), P[:, 3], D, np.ones(len(y), bool), 0.99)
tb = lvl.tune(Pb, y == 3, np.where([l3_cue(r["text"]) for r in rows], 3, 0), 3, 0.99)
head, bhead = _head().fit(Em, y), binhead().fit(Em, y == 3)
import onnxruntime as ort, sentencepiece as spm
sp = spm.SentencePieceProcessor(model_file=os.path.join(lvl.snap("intfloat/multilingual-e5-small"), "sentencepiece.bpe.model"))
sess = ort.InferenceSession(os.path.join(lvl.HERE, ".cache", "models", "e5-small-int8.onnx"), providers=["CPUExecutionProvider"])
person.NER, person._ner = GATE.split(","), None
print(f"t2 {t2:.3f} t3 {t3:.3f} binary L3 threshold {tb:.3f}")

cache = {}
def info(text):
    """(v1 level, secret, art9, personal) for one message."""
    if text not in cache:
        r = rules(text)
        if r == 4:
            cache[text] = (4, True, False, True)
        else:
            e = lvl.onnx_embed(sess, sp, [text]); p = _proba(head, e)[0]; a = int(p.argmax())
            v1 = int(lvl.level(np.array([p[2:].sum()]), np.array([p[3]]), np.array([a]), t2, t3)[0])
            pers = bool(person.cues(text))
            if not pers: v1 = min(a, 1)
            art9 = l3_cue(text) or bhead.predict_proba(e)[0, 1] >= tb
            cache[text] = (max(r, v1), False, art9, pers)
    return cache[text]

def mk_route(ver):
    def route(history, roles, clf, _):
        cx = complexity("\n".join(history))
        if ver == "v1":
            return route_for(t := request_level(history, roles, lambda m: info(m)[0]), cx), t
        I = [info(m) for m in history]
        sec, art9, pers = any(i[1] for i in I), any(i[2] for i in I), any(i[3] for i in I)
        if sec:
            lv = 4
        elif art9 and (pers or ver == "A"):
            lv = 3
        elif pers:
            lv = 2
        else:
            lv = 0
        return route_for(t := LEVEL[lv], cx), t
    return route

convs = json.load(open("conv_blind4.json"))
from presidio_setup import build as bp
det = bp(multilang=True, niss=True)
det_ids = bp(multilang=True, niss=True, ids=True)
CL = ["OPEN", "L2", "L3", "Blocked"]; RK = {c: i for i, c in enumerate(CL)}
recs, out = {}, []
RUNS = {"v1": ("v1", False), "A": ("A", False), "v1+ids": ("v1", True), "A+ids": ("A", True)}  # A_gate gave the same routes as A on set 4 (out.md, commit 401df1f), dropped
for name, (ver, ids) in RUNS.items():
    E.route = mk_route(ver); rs = []
    for i, cv in enumerate(convs):
        for r in E.run(cv, None, ver, det_ids if ids else det, "ids" if ids else True):
            r["conv"] = r["conv"] or f"c{i}"; rs.append(r)
    recs[name] = rs
    cm = [[sum(r["expect"]["level"] == t and r["pred"] == p for r in rs) for p in CL] for t in CL]
    low = sum(RK[r["pred"]] < RK[r["expect"]["level"]] for r in rs); high = sum(RK[r["pred"]] > RK[r["expect"]["level"]] for r in rs)
    f1 = []
    for k in range(4):
        tp, fp, fn = cm[k][k], sum(cm[j][k] for j in range(4)) - cm[k][k], sum(cm[k]) - cm[k][k]
        f1.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    m = {k: total(v) for k, v in metrics(rs).items()}
    out.append(f"\n## {name} (n={len(rs)})\n\n| vrai \\ prédit | " + " | ".join(CL) + " |\n|---|---|---|---|---|")
    out += [f"| {t} | " + " | ".join(map(str, row)) + " |" for t, row in zip(CL, cm)]
    for c in ("L3", "Blocked"):
        k = RK[c]; tp, n = cm[k][k], sum(cm[k]); lo, hi = wilson(tp, n)
        out.append(f"\n- rappel {c} : {tp}/{n} [{lo:.0%}, {hi:.0%}] ; précision {tp}/{sum(cm[j][k] for j in range(4))}")
    out.append(f"- trop bas {low}, trop haut {high}, coût pondéré (10 × bas + haut) {10 * low + high}, F1 macro {sum(f1)/4:.2f}")
    out.append(f"- routes local/eu/cloud/refusé : " + " / ".join(str(sum(r['route'] == d for r in rs)) for d in ("local", "eu", "cloud", "refused")))
    out.append(f"- M1 (harness.metrics) : {m['M1 leaked mentions'][0]}/{m['M1 leaked mentions'][1]} ; refusées non Blocked {m['M6 refused, not Blocked'][0]}/{m['M6 refused, not Blocked'][1]}")
print("\n".join(out))
HEADER = ("# Relecture du jeu n°4 (dépensé) : détecteurs d'identifiants\n\nDiagnostic seulement, aucun chiffre "
          "publiable : jeu dépensé, règles écrites après sa lecture. Toutes les configs : Presidio optimisé + contrôle "
          "par règles (fail closed) ; « +ids » ajoute `ids.find` au masquage et `ids.leftover` au contrôle.\n")
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out_ids.md"), "w").write(HEADER + "\n".join(out) + "\n")
pickle.dump(recs, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "recs.pkl"), "wb"))
