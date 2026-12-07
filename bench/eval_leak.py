"""What reaches an external provider in clear, and where requests go: Presidio alone, classifier alone, both.

Usage: nice -n 10 env OMP_NUM_THREADS=2 .venv/bin/python eval_leak.py <conv_set.json>
Reads both formats (harness.parse): old [[role, text]] with {surface|identity}, and plan_blind4.md objects with
⟦surface|identity|TYPE⟧, ⟦~look-alike|PUBLIC⟧ and an `expect` on each assistant turn. The model is called before each
assistant turn with the history so far (a request); the fake model answers by reusing the placeholders it saw, its
answer is restored and re-sent. Route (docs/spec.md grid): level = max classifier level over the messages, Blocked
refused; complexity by the spec rules on the whole history. Without the classifier everything goes to cloud.
A mention is in clear when one of its name tokens (title removed) is still in the masked message.
Metrics M1-M7 and intervals come from harness.py; one primary comparison (plan_blind4.md, section 7).
Writes results/eval_leak_<set>.{json,md}.
"""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from harness import (EXTERNAL, METRICS, bootstrap, complexity, flags, fmt, mcnemar, metrics, paired,  # noqa: E402
                     paired_bootstrap, parse, render, request_level, route_for, total, wilson)
from mapping import TITLE, mask_history, restore, same_person  # noqa: E402
from rules import l3_cue  # noqa: E402

CONFIGS = {  # name: (short label, classifier None/"v1"/"v2", presidio variant or None, fail-closed leftover check)
    "Presidio v0.1 alone (French model, no NISS)": ("P01", None, "v01", False),
    "Presidio optimised alone (per-language models + NISS)": ("Popt", None, "opt", False),
    "Classifier alone (routing, no masking)": ("C", "v1", None, False),
    "Classifier + Presidio v0.1 (spec v0.1)": ("C+P01", "v1", "v01", False),
    "Classifier + Presidio optimised": ("C+Popt", "v1", "opt", False),
    "Classifier + Presidio optimised + rules check (fail closed)": ("C+Popt+R", "v1", "opt", True),
    "Classifier v2 alone (routing, no masking)": ("C2", "v2", None, False),
    "Classifier v2 + Presidio optimised + rules check (fail closed)": ("C2+Popt+R", "v2", "opt", True),
}  # v2: the model's answers are not classified, L3 needs an explicit cue in the request (harness.request_level)
PRIMARY = ("Classifier + Presidio optimised + rules check (fail closed)", "Classifier + Presidio v0.1 (spec v0.1)")
SECONDARY = ("Classifier v2 + Presidio optimised + rules check (fail closed)",
             "Classifier + Presidio optimised + rules check (fail closed)")  # exploratory


def route(history, roles, classify, version):
    """(route, predicted tier) for one request; no classifier sends everything to cloud."""
    if version is None:
        return "cloud", None
    v2 = version == "v2"
    tier = request_level(history, roles, classify, skip_assistant=v2, cue=l3_cue if v2 else None)
    return route_for(tier, complexity("\n".join(history))), tier


def tokens(surface):
    """Name tokens whose presence in clear counts as a leak: the whole value, its words, and the parts of hyphenated
    or dotted words (so "Marie-[PERSON_1]" still leaks "Marie"); e-mails stay whole."""
    words = re.findall(r"[\w@.+-]+", TITLE.sub("", surface))
    parts = [p for w in words if "@" not in w for p in re.split(r"[-.]", w)]
    return [w for w in dict.fromkeys(words + parts) if len(w) >= 3 and (w[0].isupper() or w[0].isdigit() or "@" in w)]


def in_clear(surface, text):
    return any(re.search(rf"(?<![\w@+])(?<!\w[-.]){re.escape(w)}(?![\w@+]|[-.]\w)", text) for w in tokens(surface))


def resolve(surface, forms):
    if surface in forms:
        return forms[surface]
    hits = {p for f, p in forms.items() if same_person(f, surface)}
    return hits.pop() if len(hits) == 1 else None


def run(conv, classify, version, detect, check):
    """One record per request (harness.metrics format, plus req, leak and local_over for the paired tests)."""
    from presidio_setup import leftover
    c = parse(conv)
    history, roles, dropped, recs = [], [t["role"] for t in c["turns"]], set(), []
    for i, t in enumerate(c["turns"]):
        if t["role"] != "assistant":
            history.append(t["text"]); continue
        dest, tier = route(history, roles[:i], classify, version)
        masked, m = mask_history(history, detect) if detect else (list(history), {})
        if dest in EXTERNAL and check and any(leftover(x, ids=check == "ids") for x in masked):
            dest = "local" if check == "ids" else "refused"  # "ids": fall back to local, decided 04/11/2026
        ments = [{"id": k, "identity": x["identity"], "public": x["public"], "clear": in_clear(x["surface"], masked[x["turn"]])}
                 for k, x in enumerate(c["mentions"]) if x["turn"] < i and x["turn"] not in dropped]
        recs.append({"conv": c["id"], "author": c["author"], "req": len(recs), "expect": t["expect"], "pred": tier,
                     "route": dest, "masking": detect is not None, "mentions": ments,
                     "leak": dest in EXTERNAL and any(x["clear"] and not x["public"] for x in ments)})
        recs[-1].update(flags(recs[-1]) or {})
        if dest == "refused":
            history.append("gateway: refused"); dropped.add(i)  # the user gets a refusal; the dialogue goes on
            continue
        forms = {}
        if detect:
            mask_history(history, detect, forms)
        out = render(t["raw"], lambda x: resolve(x.surface, forms) or resolve(x.identity, forms) or x.surface, c["new"])
        try:
            history.append(restore(out, m) if detect else out)
        except ValueError:  # restore fails closed (placeholder the gateway did not issue): the answer is withheld
            # ponytail: a user-typed placeholder that matches one the gateway issued would restore a real value (to verify);
            # not caught here, needs per-request placeholder salts if it matters
            history.append("gateway: answer withheld"); dropped.add(i); recs[-1]["withheld"] = True
    return recs


def summary(recs, B):
    out = {}
    for name, per_conv in metrics(recs).items():
        k, n = total(per_conv)
        out[name] = {"k": int(k), "n": int(n), "ci": bootstrap(per_conv, B=B) if n else None, "wilson": wilson(k, n)}
    out["routes"] = {d: sum(r["route"] == d for r in recs) for d in ("local", "eu", "cloud", "refused")}
    out["withheld"] = sum(r.get("withheld", False) for r in recs)  # answers withheld at restore
    return out


if __name__ == "__main__" and sys.argv[1:2] == ["selfcheck"]:
    # a user-typed placeholder echoed by the model: restore fails closed, the answer is withheld, the run goes on
    conv = {"id": "s1", "author": "P0", "turns": [
        {"role": "user", "text": "Mail [EMAIL_1] pour ⟦Ana Kowal|Ana Kowal|PERSON⟧."},
        {"role": "assistant", "expect": {"level": "L2", "complexity": "S", "route": "local"}, "text": "Ok [EMAIL_1] pour ⟦Ana|Ana Kowal|PERSON⟧."},
        {"role": "user", "text": "merci"},
        {"role": "assistant", "expect": {"level": "L2", "complexity": "S", "route": "local"}, "text": "De rien."}]}
    detect = lambda t: [(m.start(), m.end(), "PERSON") for m in re.finditer(r"Ana Kowal", t)]
    rs = run(conv, lambda t: 2, "v1", detect, False)
    assert [r.get("withheld", False) for r in rs] == [True, False], rs
    assert summary(rs, B=10)["withheld"] == 1
    assert [x["id"] for x in rs[1]["mentions"]] == [0], rs[1]["mentions"]  # the withheld answer is not sent again
    # identifier check: an identifier left in clear on an external route falls back to local (decided 04/11/2026)
    conv = {"id": "s2", "author": "P0", "turns": [
        {"role": "user", "text": "Analyse le dossier PAT-2024-0042 de ⟦Ana Kowal|Ana Kowal|PERSON⟧."},
        {"role": "assistant", "expect": {"level": "L2", "complexity": "C", "route": "eu"}, "text": "Ok."}]}
    assert run(conv, lambda t: 2, "v1", detect, True)[0]["route"] == "eu"      # v0.1 check: rules.py kinds only
    assert run(conv, lambda t: 2, "v1", detect, "ids")[0]["route"] == "local"  # ids check: local, not refused
    print("eval_leak self-check ok")
    sys.exit()

if __name__ == "__main__":
    SET = sys.argv[1]
    B = 10000
    TAG = os.path.splitext(os.path.basename(SET))[0].removeprefix("conv_")
    convs = json.load(open(os.path.join(HERE, SET)))
    from classifier import build as build_classifier
    from presidio_setup import build as build_presidio
    classify = build_classifier()
    det = {"v01": build_presidio(multilang=False, niss=False), "opt": build_presidio(multilang=True, niss=True)}
    recs, out = {}, {}
    for name, (_, version, variant, check) in CONFIGS.items():
        recs[name] = []
        for i, cv in enumerate(convs):
            rs = run(cv, classify, version, det.get(variant), check)
            for r in rs:
                r["conv"] = r["conv"] or f"c{i}"
            recs[name] += rs
        out[name] = summary(recs[name], B)
        authors = sorted({r["author"] for r in recs[name] if r["author"]})
        out[name]["by author"] = {a: summary([r for r in recs[name] if r["author"] == a], B) for a in authors}
    first, second = PRIMARY
    b, c = paired(recs[first], recs[second], "leak")
    m1 = [metrics(recs[n]).get("M1 leaked mentions", {}) for n in PRIMARY]
    out["primary"] = {"configs": PRIMARY, "outcome": "request sent to eu or cloud with a non-public mention in clear",
                      "requests leaking, only first": b, "only second": c, "mcnemar_p": mcnemar(b, c),
                      "M1 difference, paired cluster bootstrap": paired_bootstrap(*m1, B=B) if all(m1) else None,
                      "false refusals (M6, not Blocked)": [out[n].get("M6 refused, not Blocked") for n in PRIMARY]}
    sec = {}
    for label, o in (("M3 local à tort", "local_over"), ("M4 sorti à tort", "l3_out"), ("M5 under-classified", "under"),
                     ("M5 over-classified", "over")):
        b2, c2 = paired(recs[SECONDARY[0]], recs[SECONDARY[1]], o)
        sec[label] = {"only first": b2, "only second": c2, "mcnemar_p": mcnemar(b2, c2)}
    out["secondary (exploratory)"] = {"configs": SECONDARY, "outcomes": sec}
    json.dump(out, open(os.path.join(HERE, "results", f"eval_leak_{TAG}.json"), "w"), ensure_ascii=False, indent=1)

    def table(res):
        rows = ["| Metric | " + " | ".join(v[0] for v in CONFIGS.values()) + " |", "|---" * (len(CONFIGS) + 1) + "|"]
        rows += [f"| {m} | " + " | ".join(fmt(res[n][m]) if m in res[n] else "-" for n in CONFIGS) + " |"
                 for m in METRICS if any(m in res[n] for n in CONFIGS)]
        rows.append("| local / eu / cloud / refused | " + " | ".join(
            " / ".join(str(res[n]["routes"][d]) for d in ("local", "eu", "cloud", "refused")) for n in CONFIGS) + " |")
        rows.append("| answers withheld at restore | " + " | ".join(str(res[n]["withheld"]) for n in CONFIGS) + " |")
        return rows

    md = [f"# Leaks and routes (`{os.path.basename(SET)}`)\n",
          f"{len(convs)} synthetic conversations, {len(recs[first])} requests. k/n = rate [95 % cluster bootstrap by "
          f"conversation, {B} resamples, seed 0]; counts only below 12 units. Wilson intervals (reference only, too "
          "narrow for correlated mentions) are in the JSON. Small set: it can show a problem, not prove its absence.\n",
          *[f"- {v[0]}: {k}" for k, v in CONFIGS.items()], "", *table(out)]
    p = out["primary"]
    d = p["M1 difference, paired cluster bootstrap"]
    md += [f"\nPrimary comparison, {first} vs {second} (outcome: {p['outcome']}): only the first {b}, only the second "
           f"{c}, exact McNemar p = {p['mcnemar_p']:.3g}; M1 difference first minus second, paired bootstrap "
           + (f"[{d[0]:+.1%}, {d[1]:+.1%}]" if d else "n/a") + "; false refusals "
           + " vs ".join(fmt(v) if v else "-" for v in p["false refusals (M6, not Blocked)"]) + "."]
    md += [f"\nSecondary, exploratory: {SECONDARY[0]} vs {SECONDARY[1]}, paired per request: "
           + "; ".join(f"{k}: only first {v['only first']}, only second {v['only second']}, McNemar p = {v['mcnemar_p']:.3g}"
                       for k, v in sec.items()) + "."]
    authors = sorted({a for n in CONFIGS for a in out[n]["by author"]})
    for a in authors:
        md += [f"\n## Author {a}\n", *table({n: out[n]["by author"][a] for n in CONFIGS})]
    open(os.path.join(HERE, "results", f"eval_leak_{TAG}.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))
