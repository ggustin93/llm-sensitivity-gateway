import pickle, json, random, collections
recs, meta = pickle.load(open("recs.pkl", "rb"))
convs = json.load(open(str(__import__("pathlib").Path(__file__).resolve().parents[3] / "bench") + "/conv_blind4.json"))
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3] / "bench"))
from harness import parse
CL = ["OPEN", "L2", "L3", "Blocked"]
out = []
def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else float("nan"); r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if p == p and r == r and p + r else float("nan"); return p, r, f
def boot(rs, cls, B=10000):
    by = collections.defaultdict(lambda: [0, 0, 0])
    for r in rs:
        t, p = r["expect"]["level"] == cls, r["pred"] == cls
        a = by[r["conv"]]; a[0] += t and p; a[1] += (not t) and p; a[2] += t and not p
    items = list(by.values()); rng = random.Random(0); R, P = [], []
    for _ in range(B):
        d = [items[rng.randrange(len(items))] for _ in items]
        tp, fp, fn = (sum(x[i] for x in d) for i in range(3))
        if tp + fn: R.append(tp / (tp + fn))
        if tp + fp: P.append(tp / (tp + fp))
    q = lambda s: (sorted(s)[int(.025 * (len(s) - 1))], sorted(s)[int(.975 * (len(s) - 1))])
    return q(R), q(P)
def f(x): return "n/a" if x != x else f"{x:.2f}"
for name in ("v1", "v2", "v3"):
    rs = recs["C" if name == "v1" else "C" + name[1]]
    cm = [[sum(r["expect"]["level"] == t and r["pred"] == p for r in rs) for p in CL] for t in CL]
    out.append(f"\n### Classifieur {name} (n={len(rs)})\n\n| vrai \\ prédit | OPEN | L2 | L3 | Blocked | n |\n|---|---|---|---|---|---|")
    for t, row in zip(CL, cm): out.append(f"| {t} | " + " | ".join(map(str, row)) + f" | {sum(row)} |")
    out.append("\n| Classe | Précision | Rappel | F1 | n vrais |\n|---|---|---|---|---|")
    fs = []
    for i, c in enumerate(CL):
        tp = cm[i][i]; fp = sum(cm[j][i] for j in range(4)) - tp; fn = sum(cm[i]) - tp
        p, r, ff = prf(tp, fp, fn); fs.append(ff); out.append(f"| {c} | {f(p)} ({tp}/{tp+fp}) | {f(r)} ({tp}/{tp+fn}) | {f(ff)} | {tp+fn} |")
    out.append(f"\nMacro-F1 = {sum(fs)/4:.3f}\n\n| Vue binaire | Précision | IC95 | Rappel | IC95 |\n|---|---|---|---|---|")
    for lab, c in (("doit rester local (vrai L3)", "L3"), ("doit être refusé (vrai Blocked)", "Blocked")):
        tp = sum(r["expect"]["level"] == c and r["pred"] == c for r in rs); fp = sum(r["expect"]["level"] != c and r["pred"] == c for r in rs)
        fn = sum(r["expect"]["level"] == c and r["pred"] != c for r in rs)
        (rl, rh), (pl, ph) = boot(rs, c); p, r, _ = prf(tp, fp, fn)
        out.append(f"| {lab} | {tp}/{tp+fp} = {p:.1%} | [{pl:.1%}, {ph:.1%}] | {tp}/{tp+fn} = {r:.1%} | [{rl:.1%}, {rh:.1%}] |")
# sensitivity
out.append("\n### v3 selon t_high (sensibilité; seuil dérivé des données d'entraînement hors validation croisée groupée)\n\n| rappel visé | t_high | L3 rappel | L3 précision | sur-classées M5 | sous-classées M5 | local/eu/cloud/refusé |\n|---|---|---|---|---|---|---|")
for q, key in ((0.99, "C3"), (0.95, "C3@0.95"), (0.90, "C3@0.9")):
    rs = recs[key]; tp = sum(r["expect"]["level"] == "L3" and r["pred"] == "L3" for r in rs); fp = sum(r["expect"]["level"] != "L3" and r["pred"] == "L3" for r in rs)
    nt = sum(r["expect"]["level"] == "L3" for r in rs)
    ov = sum(r["over"] for r in rs); un = sum(r["under"] for r in rs)
    rt = " / ".join(str(sum(r["route"] == d for r in rs)) for d in ("local", "eu", "cloud", "refused"))
    out.append(f"| {q:.0%} | {meta['thr'][q]:.3f} | {tp}/{nt} | {tp}/{tp+fp} | {ov} | {un} | {rt} |")
# masking
out.append("\n## Masquage: rappel par mention envoyée (non publique)\n")
mt = {}
for name in ("P01", "Popt"):
    rs = recs[name]; per = {}
    for r in rs:
        for m in r["mentions"]:
            if m["public"]: continue
            k = (r["conv"], m["id"]); per[k] = per.get(k, False) or m["clear"]
    mt[name] = per
cid = {c["id"]: c for c in convs}
parsed = {c["id"]: parse(c) for c in convs}
def table(keyfn, title, nmin=12):
    out.append(f"\n### {title}\n\n| Groupe | n envoyées | P01 masquées | P01 rappel [IC95] | Popt masquées | Popt rappel [IC95] |\n|---|---|---|---|---|---|")
    groups = collections.defaultdict(list)
    for (cv, i) in mt["Popt"]:
        for g in keyfn(cv, i): groups[g].append((cv, i))
    rows = []
    for g, ks in groups.items():
        cells = []
        for nm in ("P01", "Popt"):
            k = sum(not mt[nm][x] for x in ks); n = len(ks)
            by = collections.defaultdict(lambda: [0, 0])
            for x in ks: by[x[0]][0] += not mt[nm][x]; by[x[0]][1] += 1
            it = list(by.values()); rng = random.Random(0); st = []
            for _ in range(10000):
                d = [it[rng.randrange(len(it))] for _ in it]; nn = sum(a[1] for a in d); st.append(sum(a[0] for a in d) / nn)
            st.sort(); lo, hi = st[int(.025 * 9999)], st[int(.975 * 9999)]
            cells.append((k, n, lo, hi))
        rows.append((cells[1][0] / len(ks), g, len(ks), cells))
    for rate, g, n, cells in sorted(rows):
        s = f"| {g} | {n} | "
        for k, n_, lo, hi in cells:
            s += f"{k}/{n_} | " + (f"{k/n_:.1%} [{lo:.1%}, {hi:.1%}] | " if n_ >= nmin else f"{k/n_:.1%} (n<{nmin}, pas d'IC) | ")
        out.append(s)
table(lambda cv, i: [parsed[cv]["mentions"][i]["type"] or "?"], "Par type")
table(lambda cv, i: ["+".join(cid[cv]["lang"]) if len(cid[cv]["lang"]) > 1 else cid[cv]["lang"][0]], "Par langue (langue de la conversation)")
tot = {nm: (sum(not v for v in mt[nm].values()), len(mt[nm])) for nm in mt}
out.append(f"\nTotal: P01 {tot['P01']}, Popt {tot['Popt']} (mentions envoyées, routage tout-cloud, aucune refusée).")
open("tables.md", "w").write("\n".join(out)); print("\n".join(out))
