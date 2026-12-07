import pickle, json, sys, collections
B = str(__import__("pathlib").Path(__file__).resolve().parents[3] / "bench")
sys.path.insert(0, B)
from harness import parse
recs, meta = pickle.load(open("recs.pkl", "rb"))
convs = json.load(open(B + "/conv_blind4.json")); parsed = {c["id"]: parse(c) for c in convs}
CL = ["OPEN", "L2", "L3", "Blocked"]; NAME = {"Blocked": "Secret"}
div = lambda a, b: a / b if b else 0.0
rows = []
for v, key in (("v1", "C"), ("v2", "C2"), ("v3", "C3")):
    rs = recs[key]; ms = []
    for c in CL:
        tp = sum(r["expect"]["level"] == c and r["pred"] == c for r in rs)
        fp = sum(r["expect"]["level"] != c and r["pred"] == c for r in rs)
        fn = sum(r["expect"]["level"] == c and r["pred"] != c for r in rs)
        p, rc = div(tp, tp + fp), div(tp, tp + fn); f = div(2 * p * rc, p + rc)
        ms.append((p, rc, f))
        rows.append(dict(version=v, classe=NAME.get(c, c), tp=tp, fp=fp, fn=fn, support=tp + fn, precision=p, recall=rc, f1=f))
    rows.append(dict(version=v, classe="Moyenne", tp=None, fp=None, fn=None, support=None,
                     precision=sum(m[0] for m in ms) / 4, recall=sum(m[1] for m in ms) / 4, f1=sum(m[2] for m in ms) / 4))
json.dump(rows, open("classes.json", "w"), ensure_ascii=False, indent=1)
mas = []
for cfg, nm in (("Masquage de base", "P01"), ("Masquage amélioré", "Popt")):
    per = {}
    for r in recs[nm]:
        for m in r["mentions"]:
            if m["public"]: continue
            k = (r["conv"], m["id"]); per[k] = per.get(k, False) or m["clear"]
    t = collections.defaultdict(lambda: [0, 0])
    for (cv, i), clear in per.items():
        ty = parsed[cv]["mentions"][i]["type"] or "?"
        t[ty][1] += 1; t[ty][0] += not clear
    for ty, (mk, n) in sorted(t.items()):
        mas.append(dict(config=cfg, type=ty, masked=mk, sent=n, recall=mk / n if n >= 12 else None))
json.dump(mas, open("masquage.json", "w"), ensure_ascii=False, indent=1)
print(len(rows), len(mas))
for r in rows: print(r["version"], r["classe"], r["tp"], r["fp"], r["fn"], r["support"], *(round(r[k], 3) for k in ("precision", "recall", "f1")))
for r in mas: print(r)
