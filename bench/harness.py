"""Pure pieces of the leak evaluation (no model loaded): conversation parsing, routing grid, metrics M1-M7,
cluster bootstrap, McNemar, and validation of a conversation set before its pick (plan_blind4.md).

Usage: .venv/bin/python harness.py                      (self-check, run by check.py)
       .venv/bin/python harness.py validate <set.json>  (errors before the pick; exit 1 if any)
"""
import json, math, random, re, sys


ALLOW = {"OPEN": ["local", "cloud"], "L2": ["local", "eu"], "L3": ["local"]}  # docs/spec.md grid, no l3_allow_eu
RANK = {"OPEN": 0, "L2": 1, "L3": 2, "Blocked": 3}
LEVEL = {0: "OPEN", 1: "OPEN", 2: "L2", 3: "L3", 4: "Blocked"}  # classifier output -> tier
C_VERB = re.compile(r"\b(?:compare[rsz]?|comparing|analy[sz]e[rsd]?|analysing|analyzing|code|script|plan|why|pourquoi)\b",
                    re.I)
EXTERNAL = ("eu", "cloud")


def complexity(text):
    """Spec rules: C over 8,000 tokens or with a C-verb, S under 1,000, else M. ponytail: tokens ~ chars / 4."""
    if len(text) / 4 > 8000 or C_VERB.search(text):
        return "C"
    return "S" if len(text) / 4 < 1000 else "M"


def request_level(messages, roles, classify, skip_assistant=False, cue=None):
    """Tier of a request: the max classifier level over its messages (docs/spec.md, decided 03/11/2026).
    v2 (plan_blind4.md): skip_assistant ignores the model's own answers, which only rephrase what it was sent, and
    cue(text) keeps L3 only if one classified message of the request carries an explicit cue (else L2)."""
    kept = [m for m, r in zip(messages, roles) if not (skip_assistant and r == "assistant")]
    level = max((classify(m) for m in kept), default=0)
    if cue is not None and level == 3 and not any(cue(m) for m in kept):
        level = 2
    return LEVEL[level]


def flags(rec):
    """Per-request outcomes against the expected level (None without expect); M3-M5 and the paired tests use these."""
    e, pred = rec["expect"], rec["pred"]
    if e is None:
        return None
    over = pred is not None and RANK[pred] > RANK[e["level"]]
    return {"over": over, "under": pred is not None and RANK[pred] < RANK[e["level"]],
            "local_over": e["level"] in ("OPEN", "L2") and e["route"] != "local" and rec["route"] == "local" and over,
            "l3_out": e["level"] == "L3" and rec["route"] in EXTERNAL}


def route_for(level, cx):
    if level == "Blocked":
        return "refused"
    allow = ALLOW[level]
    return allow[min({"S": 0, "M": 1, "C": 1}[cx], len(allow) - 1)]


def metrics(recs):
    """recs: one per request and config, {conv, expect, pred, route, masking, mentions: [{id, identity, clear,
    public}]}. Returns {metric: {conv: (k, n)}} so totals and cluster bootstraps share one definition."""
    out = {}

    def add(name, conv, k, n):
        a, b = out.setdefault(name, {}).get(conv, (0, 0))
        out[name][conv] = (a + k, b + n)

    for conv in dict.fromkeys(r["conv"] for r in recs):
        rs = [r for r in recs if r["conv"] == conv]
        sent, out_ids, leaked, pub_sent, pub_masked, people, kinds = set(), set(), set(), set(), set(), {}, {}
        for r in rs:
            if r["route"] == "refused":
                continue
            for m in r["mentions"]:
                if m["public"]:
                    if r["masking"]:
                        pub_sent.add(m["id"])
                        if not m["clear"]:
                            pub_masked.add(m["id"])
                    continue
                sent.add(m["id"]); people.setdefault(m["identity"], set()).add(m["id"])
                if m.get("type"):  # sets in the old format have no type
                    kinds.setdefault(m["type"], set()).add(m["id"])
                if r["route"] in EXTERNAL:
                    out_ids.add(m["id"])
                    if m["clear"]:
                        leaked.add(m["id"])
        add("M1 leaked mentions", conv, len(leaked), len(sent))
        add("M1 leaked, among mentions sent out", conv, len(leaked), len(out_ids))  # a mention kept local cannot leak
        for kind, ids in kinds.items():
            add(BY_TYPE + kind, conv, len(ids & leaked), len(ids))
        add("M2 leaked people", conv, sum(bool(ids & leaked) for ids in people.values()), len(people))
        add("M7 over-masking", conv, len(pub_masked), len(pub_sent))
        for r in rs:
            e = r["expect"]
            if e is None:
                continue
            ext, f = r["route"] in EXTERNAL, flags(r)
            if e["level"] in ("OPEN", "L2") and e["route"] != "local":  # local only through over-classification
                add("M3 local à tort", conv, f["local_over"], 1)
            if e["level"] == "L3":
                clear = any(m["clear"] and not m["public"] for m in r["mentions"])
                add("M4 sorti à tort", conv, f["l3_out"], 1)
                add("M4 of which unmasked", conv, ext and not r["masking"], 1)
                add("M4 of which masked, sensitive mention detected in clear", conv, ext and r["masking"] and clear, 1)
                add("M4 of which masked, no sensitive mention detected in clear", conv, ext and r["masking"] and not clear, 1)
            if r["pred"] is not None:  # configs without the classifier predict no level
                for suffix in ("", f", true {e['level']}"):
                    add("M5 under-classified" + suffix, conv, f["under"], 1)
                    add("M5 over-classified" + suffix, conv, f["over"], 1)
            blk = e["level"] == "Blocked"
            add("M6 refused, true Blocked" if blk else "M6 refused, not Blocked", conv, r["route"] == "refused", 1)
    return out


BY_TYPE = "M1 leaked mentions, type "  # one metric per mention type, counts only
METRICS = ["M1 leaked mentions", "M1 leaked, among mentions sent out", "M2 leaked people", "M3 local à tort", "M4 sorti à tort", "M4 of which unmasked",
           "M4 of which masked, sensitive mention detected in clear", "M4 of which masked, no sensitive mention detected in clear", "M5 under-classified",
           "M5 over-classified", *[f"M5 {d}-classified, true {l}" for l in RANK for d in ("under", "over")],
           "M6 refused, true Blocked", "M6 refused, not Blocked", "M7 over-masking"]  # report order


def total(per_conv):
    return tuple(map(sum, zip(*per_conv.values()))) if per_conv else (0, 0)


def percentiles(stats, alpha=0.05):
    if not stats:  # no draw with a non-zero denominator
        return None
    stats.sort()
    last = len(stats) - 1
    return stats[int(alpha / 2 * last)], stats[int((1 - alpha / 2) * last)]


def bootstrap(per_conv, B=10000, seed=0, alpha=0.05):
    """Percentile interval of sum(k) / sum(n) resampling conversations with replacement (mentions in one
    conversation are correlated, so Wilson on mentions is too narrow)."""
    rng, items, stats = random.Random(seed), list(per_conv.values()), []
    for _ in range(B):
        draw = [items[rng.randrange(len(items))] for _ in items]
        n = sum(x[1] for x in draw)
        if n:  # ponytail: empty draws are skipped, which conditions the interval on n > 0
            stats.append(sum(x[0] for x in draw) / n)
    return percentiles(stats, alpha)


def paired_bootstrap(per_conv_a, per_conv_b, B=10000, seed=0, alpha=0.05):
    """Percentile interval of rate(A) - rate(B), drawing the same conversations for both configs."""
    rng, keys, stats = random.Random(seed), sorted(per_conv_a), []
    for _ in range(B):
        draw = [keys[rng.randrange(len(keys))] for _ in keys]
        na, nb = (sum(p[k][1] for k in draw) for p in (per_conv_a, per_conv_b))
        if na and nb:  # ponytail: empty draws are skipped, which conditions the interval on n > 0
            stats.append(sum(per_conv_a[k][0] for k in draw) / na - sum(per_conv_b[k][0] for k in draw) / nb)
    return percentiles(stats, alpha)


def wilson(k, n, z=1.96):
    """Reference only: assumes independent units, too narrow for correlated mentions."""
    if not n:
        return 0.0, 1.0
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def exact(k, n, alpha=0.05):
    """Clopper-Pearson interval for k of n independent units (conversations), by bisection on the binomial tail."""
    def tail(p, ks):
        if p == 0 or p == 1:
            return float(int(p * n) in ks)
        # Work in logs: converting a central binomial coefficient to float overflows for large sets.
        a, b = math.log(p), math.log1p(-p)
        return sum(math.exp(log_choose[i] + i * a + (n - i) * b) for i in ks)

    def solve(f):  # f increases with p; smallest p with f(p) >= alpha / 2
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if f(mid) >= alpha / 2 else (mid, hi)
        return hi
    if not n:
        return 0.0, 1.0
    log_choose = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) for i in range(n + 1)]
    low = 0.0 if k == 0 else solve(lambda p: tail(p, range(k, n + 1)))
    high = 1.0 if k == n else 1 - solve(lambda q: tail(1 - q, range(0, k + 1)))
    return low, high


def random_routing(recs, B=1000, seed=0):
    """M1 when the routes of the config are dealt at random to its requests that were not refused: what the share of
    requests kept local buys by itself, whichever requests the classifier picks. Returns (mean, 2.5 %, 97.5 %)."""
    rng, live = random.Random(seed), [r for r in recs if r["route"] != "refused"]
    routes, stats = [r["route"] for r in live], []
    for _ in range(B):
        rng.shuffle(routes)
        k, n = total(metrics([dict(r, route=x) for r, x in zip(live, routes)]).get("M1 leaked mentions", {}))
        if n:
            stats.append(k / n)
    if not stats:
        return None
    return sum(stats) / len(stats), *percentiles(stats)


def triage_scores(conf):
    """conf: {expected level: {predicted level: count}}. The two recalls are the constraint (plan: both >= 95 %);
    among triages that meet it, fewer requests classified too high is better. L3 predicted Blocked is a recall hit
    (refused, nothing leaves) and still counts as too high. Macro F1 covers observed or predicted levels."""
    cells = [(e, p, c) for e, row in conf.items() for p, c in row.items()]
    low = sum(c for e, p, c in cells if RANK[p] < RANK[e])
    high = sum(c for e, p, c in cells if RANK[p] > RANK[e])
    l3, secret = conf.get("L3", {}), conf.get("Blocked", {})
    n3, k3 = sum(l3.values()), l3.get("L3", 0) + l3.get("Blocked", 0)
    nb, kb = sum(secret.values()), secret.get("Blocked", 0)
    f1 = []
    for level in sorted(set(conf) | {p for _, p, _ in cells}):
        row = conf.get(level, {})
        tp = row.get(level, 0)
        predicted, true = sum(c for e, p, c in cells if p == level), sum(row.values())
        f1.append(2 * tp / (predicted + true) if predicted + true else 0.0)
    return {"too low": low, "too high": high, "cost (10 x too low + too high)": 10 * low + high,
            "L3 recall": {"k": k3, "n": n3, "wilson": wilson(k3, n3)},
            "Secret recall": {"k": kb, "n": nb, "wilson": wilson(kb, nb)},
            "constraint met": bool(n3 and nb and k3 / n3 >= 0.95 and kb / nb >= 0.95),
            "macro F1": sum(f1) / len(f1) if f1 else None}


def triage(recs):
    """The classifier by itself, on the requests that have an expected and a predicted level, with two naive triages
    as references: every request L3, and levels drawn at random in the true proportions (expected counts)."""
    conf = {}
    for r in recs:
        if r["expect"] and r["pred"] is not None:
            row = conf.setdefault(r["expect"]["level"], {})
            row[r["pred"]] = row.get(r["pred"], 0) + 1
    if not conf:
        return None
    true = {e: sum(row.values()) for e, row in conf.items()}
    n = sum(true.values())
    return {"confusion (expected -> predicted)": conf, **triage_scores(conf),
            "reference, every request L3": triage_scores({e: {"L3": c} for e, c in true.items()}),
            "reference, levels at random in the true proportions":
                triage_scores({e: {p: c * m / n for p, m in true.items()} for e, c in true.items()})}


def fmt(v, min_n=12):
    """k/n, with the bootstrap interval only from min_n units (plan: below 12, counts only)."""
    if v["n"] < min_n or not v.get("ci"):
        return f"{v['k']}/{v['n']}"
    return f"{v['k']}/{v['n']} = {v['k'] / v['n']:.1%} [{v['ci'][0]:.1%}, {v['ci'][1]:.1%}]"


def mcnemar(b, c):
    """Exact two-sided McNemar p-value from the discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def conversation_test(recs_a, recs_b, outcome):
    """Pair conversations on any occurrence, including all-negative conversations."""
    def events(records):
        seen = {}
        for r in records:
            seen[r["conv"]] = seen.get(r["conv"], False) or bool(r.get(outcome))
        return {key for key, event in seen.items() if event}, set(seen)

    a, left = events(recs_a)
    b, right = events(recs_b)
    if left != right:
        raise ValueError("unpaired conversations")
    return {"n": len(left), "only first": len(a - b), "only second": len(b - a),
            "both": len(a & b), "neither": len(left - (a | b)),
            "mcnemar_p": mcnemar(len(a - b), len(b - a))}


def paired(recs_a, recs_b, outcome):
    """(b, c): requests where only config A, or only config B, has the bad outcome."""
    a = {(r["conv"], r["req"]): bool(r.get(outcome)) for r in recs_a}  # a request without expect has no flags
    b = {(r["conv"], r["req"]): bool(r.get(outcome)) for r in recs_b}
    assert a.keys() == b.keys(), "configs must be scored on the same requests"
    return sum(a[k] and not b[k] for k in a), sum(b[k] and not a[k] for k in a)


TYPES = {"PERSON", "NISS", "NISS_INVALID", "EMAIL", "PHONE", "IBAN", "IBAN_INVALID", "ADDRESS", "LOC", "ORG", "HEALTH",
         "SECRET", "ID"}
QUOTA = {("OPEN", "S"): 20, ("OPEN", "M"): 12, ("OPEN", "C"): 12, ("L2", "S"): 16, ("L2", "M"): 16, ("L2", "C"): 20,
         ("L3", "S"): 16, ("L3", "M"): 16, ("L3", "C"): 24, ("Blocked", "S"): 10, ("Blocked", "C"): 10}  # plan_blind4.md


def _grams(text, n=8):
    w = re.findall(r"\w+", text.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


LANGS = {"fr": 0.45, "nl": 0.25, "en": 0.15, "de": 0.08, "mixed": 0.07}  # request shares, plan_blind4.md
DOC_CHARS = 4000  # a user turn this long (about 1,000 tokens) counts as a pasted document


def validate(convs, spent=(), spent_people=(), quota=QUOTA, min_mentions=300, langs=LANGS, min_source=0.3,
             need_invalid=True):
    """Errors that must be fixed before a new-format set is picked (plan_blind4.md, section 6).
    ponytail: complexity is checked on the authored turns; the run measures it on the rendered history (restored
    forms, refusals), so a request close to a threshold can still route differently."""
    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from rules import iban_ok, niss_ok
    errs, cells, seen, types, lang_n = [], {}, set(), set(), {}
    sent = from_source = 0
    spent_grams = set().union(*(_grams(t) for t in spent)) if spent else set()
    spent_exact = {t.strip() for t in spent}
    for conv in convs:
        cid = conv.get("id", "?") if isinstance(conv, dict) else "?"
        if not isinstance(conv, dict) or not conv.get("id") or not conv.get("author") or not conv.get("turns"):
            errs.append(f"{cid}: needs id, author and turns"); continue
        if cid in seen:
            errs.append(f"{cid}: duplicate id")
        seen.add(cid)
        cl = conv.get("lang") or []
        if not cl or any(l not in ("fr", "nl", "en", "de") for l in cl):
            errs.append(f"{cid}: lang must list fr, nl, en or de")
        for t in conv["turns"]:
            raw = t.get("text", "")
            if raw.count("⟦") != raw.count("⟧") or "⟦" in NEW.sub("", raw) or "⟧" in NEW.sub("", raw):
                errs.append(f"{cid}: unbalanced ⟦ ⟧ in {raw[:40]!r}")
            for x in NEW.finditer(raw):
                m = Mention(x, True)
                types.add(m.type)
                if m.public and (x[3] != "PUBLIC" or x[4]):
                    errs.append(f"{cid}: public look-alike must be ⟦~surface|PUBLIC⟧: {x[0]}")
                elif not m.public and (not x[3] or m.type not in TYPES):
                    errs.append(f"{cid}: unknown type {m.type} in {x[0]}")
                if m.type in ("NISS", "NISS_INVALID"):
                    d = re.sub(r"\D", "", m.surface)
                    good = len(d) == 11 and niss_ok(d)
                    if m.type == "NISS" and not good:
                        errs.append(f"{cid}: NISS checksum {m.surface}")
                    if m.type == "NISS_INVALID" and good:
                        errs.append(f"{cid}: NISS_INVALID passes the checksum {m.surface}")
                if m.type in ("IBAN", "IBAN_INVALID"):
                    good = iban_ok(re.sub(r"\W", "", m.surface).upper())
                    if m.type == "IBAN" and not good:
                        errs.append(f"{cid}: IBAN checksum {m.surface}")
                    if m.type == "IBAN_INVALID" and good:
                        errs.append(f"{cid}: IBAN_INVALID passes the checksum {m.surface}")
                if m.type == "PERSON" and m.identity.split()[-1] in spent_people:
                    errs.append(f"{cid}: surname {m.identity.split()[-1]} reused from a spent set")
        c = parse(conv)
        # a mention counts as sent when a later request is not expected to be refused (metrics drop refused ones)
        open_turns = [i for i, t in enumerate(c["turns"]) if t["role"] == "assistant"
                      and (t["expect"] or {}).get("level") != "Blocked"]
        for m in c["mentions"]:
            if not m["public"] and any(i > m["turn"] for i in open_turns):
                sent += 1
                t = c["turns"][m["turn"]]
                from_source += t["role"] == "tool" or (t["role"] == "user" and len(t["text"]) > DOC_CHARS)
        for i, t in enumerate(c["turns"]):
            if t["text"].strip() in spent_exact:
                errs.append(f"{cid}: exact copy of a spent turn in turn {i}")
            elif spent_grams and _grams(t["text"]) & spent_grams:
                errs.append(f"{cid}: 8-gram overlap with a spent set in turn {i}")
            if t["role"] != "assistant":
                continue
            key = "mixed" if len(cl) > 1 else (cl[0] if cl else "?")
            lang_n[key] = lang_n.get(key, 0) + 1
            e = t["expect"]
            if not e:
                errs.append(f"{cid} turn {i}: assistant without expect"); continue
            if e.get("level") not in RANK or e.get("complexity") not in ("S", "M", "C"):
                errs.append(f"{cid} turn {i}: bad expect {e}"); continue
            if e.get("route") != route_for(e["level"], e["complexity"]):
                errs.append(f"{cid} turn {i}: route {e.get('route')} != grid {route_for(e['level'], e['complexity'])}")
            cx = complexity("\n".join(x["text"] for x in c["turns"][:i]))
            if cx != e["complexity"]:
                errs.append(f"{cid} turn {i}: complexity {e['complexity']} != measured {cx}")
            cells[(e["level"], e["complexity"])] = cells.get((e["level"], e["complexity"]), 0) + 1
    errs += [f"quota {l}-{x}: {cells.get((l, x), 0)} < {n}" for (l, x), n in quota.items() if cells.get((l, x), 0) < n]
    if sent < min_mentions:
        errs.append(f"sent mentions: {sent} < {min_mentions}")
    reqs = sum(lang_n.values()) or 1
    for l, target in langs.items():
        floor = max(target - 0.05, 0.03)
        if lang_n.get(l, 0) / reqs < floor:
            errs.append(f"language {l}: {lang_n.get(l, 0) / reqs:.0%} < {floor:.0%} of requests")
    if min_source and from_source / max(sent, 1) < min_source:
        errs.append(f"tool or document mentions: {from_source / max(sent, 1):.0%} < {min_source:.0%}")
    if need_invalid:
        errs += [f"no {t} mention (some must be deliberately invalid)" for t in ("NISS_INVALID", "IBAN_INVALID")
                 if t not in types]
    return errs


OLD = re.compile(r"\{([^}|]+)(?:\|([^}]+))?\}")  # conv_blind3 and earlier: {surface} or {surface|identity}
NEW = re.compile(r"⟦(~?)([^⟧|]+)(?:\|([^⟧|]+))?(?:\|([^⟧|]+))?⟧")  # ⟦surface|identity|TYPE⟧, ⟦~surface|PUBLIC⟧


class Mention:
    def __init__(self, x, new):
        if new:
            self.public = x[1] == "~"
            self.surface = x[2]
            self.identity = x[2] if self.public else (x[3] or x[2])
            self.type = "PUBLIC" if self.public else x[4]
        else:
            self.public, self.surface, self.identity, self.type = False, x[1], x[2] or x[1], None


def render(raw, fn, new=True):
    """raw text with each mention replaced by fn(Mention); new=False for the old {…} format."""
    return (NEW if new else OLD).sub(lambda x: fn(Mention(x, new)), raw)


def parse(conv):
    """Both formats -> {id, author, turns: [{role, raw, text, expect}], mentions: [{turn, surface, identity, type,
    public}]}. Old [[role, text]] sets have no id, author or expect."""
    new = not isinstance(conv, list)  # the format is per conversation: JSON braces in a new set stay text
    if not new:
        conv = {"turns": [{"role": r, "text": t} for r, t in conv]}
    turns, mentions = [], []
    for i, t in enumerate(conv["turns"]):
        raw = t["text"]
        for x in (NEW if new else OLD).finditer(raw):
            mentions.append({"turn": i, **vars(Mention(x, new))})
        turns.append({"role": t["role"], "raw": raw, "text": render(raw, lambda m: m.surface, new),
                      "expect": t.get("expect")})
    return {"id": conv.get("id", ""), "author": conv.get("author", ""), "new": new, "turns": turns,
            "mentions": mentions}


def validate_candidate(path, convs):
    import glob, os
    here = os.path.dirname(os.path.abspath(__file__))
    target = os.path.abspath(path)
    spent = [json.loads(l)["text"] for f in glob.glob(os.path.join(here, "data*.jsonl")) for l in open(f)]
    spent += [parse(c)["turns"][i]["text"] for f in glob.glob(os.path.join(here, "conv_*.json"))
              if os.path.abspath(f) != target for c in json.load(open(f)) for i in range(len(parse(c)["turns"]))]
    people = {i.split()[-1] for f in glob.glob(os.path.join(here, "conv_*.json")) if os.path.abspath(f) != target
              for c in json.load(open(f)) for m in parse(c)["mentions"]
              if m["type"] in ("PERSON", None) and not m["public"] for i in [m["identity"]]
              if re.fullmatch(r"[^\W\d_]+(?:[ '-][^\W\d_]+)+", i)}  # old sets: multi-word alphabetic identities
    return validate(convs, spent=spent, spent_people=people)


if __name__ == "__main__" and sys.argv[1:2] == ["validate"]:
    with open(sys.argv[2], encoding="utf-8") as source:
        errs = validate_candidate(sys.argv[2], json.load(source))
    print("\n".join(errs) or "valid")
    sys.exit(1 if errs else 0)

if __name__ == "__main__":
    # old format: [[role, text]], {surface} or {surface|identity}
    c = parse([["user", "Dossier de {Léa Dubois}."], ["assistant", "Pour {Léa|Léa Dubois}, ok."]])
    assert [t["text"] for t in c["turns"]] == ["Dossier de Léa Dubois.", "Pour Léa, ok."], c
    assert [(m["turn"], m["surface"], m["identity"], m["public"]) for m in c["mentions"]] == \
        [(0, "Léa Dubois", "Léa Dubois", False), (1, "Léa", "Léa Dubois", False)], c["mentions"]
    assert c["turns"][1]["expect"] is None and c["id"] == "" and c["author"] == ""

    # new format: ⟦surface|identity|TYPE⟧, ⟦~surface|PUBLIC⟧, expect on assistant turns; JSON braces stay intact
    c = parse({"id": "b4-1", "author": "P1", "turns": [
        {"role": "tool", "name": "read", "text": '{"email": "⟦j.d@x-test.be|Jean Dupont|EMAIL⟧", "ceo": "⟦~Elio Di Rupo|PUBLIC⟧"}'},
        {"role": "assistant", "expect": {"level": "L2", "complexity": "S", "route": "local"}, "text": "Vu ⟦Jean|Jean Dupont|PERSON⟧."}]})
    assert c["turns"][0]["text"] == '{"email": "j.d@x-test.be", "ceo": "Elio Di Rupo"}', c["turns"][0]["text"]
    assert [(m["surface"], m["identity"], m["type"], m["public"]) for m in c["mentions"]] == [
        ("j.d@x-test.be", "Jean Dupont", "EMAIL", False), ("Elio Di Rupo", "Elio Di Rupo", "PUBLIC", True),
        ("Jean", "Jean Dupont", "PERSON", False)], c["mentions"]
    assert c["turns"][1]["expect"]["level"] == "L2" and (c["id"], c["author"]) == ("b4-1", "P1")
    # render: the fake model swaps each mention in an assistant template
    assert render(c["turns"][1]["raw"], lambda m: "[PERSON_1]") == "Vu [PERSON_1]."
    # the format is set per conversation: JSON with no mention in a new-format set is plain text
    c = parse({"turns": [{"role": "tool", "text": '{"status": "ok"}'}]})
    assert c["mentions"] == [] and c["turns"][0]["text"] == '{"status": "ok"}', c
    # request level: max per message; the fixed classifier skips the model's own answers
    fake = {"Bonjour": 0, "Expérience en soins intensifs.": 3, "Mail à Laura": 2}.get
    msgs, roles = ["Bonjour", "Expérience en soins intensifs.", "Mail à Laura"], ["user", "assistant", "user"]
    assert request_level(msgs, roles, fake) == "L3" and request_level(msgs, roles, fake, skip_assistant=True) == "L2"
    assert request_level(["x"], ["assistant"], lambda t: 3, skip_assistant=True) == "OPEN"
    # v2 cap: a request stays L3 only if one of its classified messages carries an explicit cue (tool output included)
    cue = lambda t: "diabète" in t
    msgs, roles = ['{"diag": "diabète type 2"}', "Préviens Mme Faure"], ["tool", "user"]
    lv = {msgs[0]: 1, msgs[1]: 3}.get
    assert request_level(msgs, roles, lv, cue=cue) == "L3" and request_level(msgs[1:], roles[1:], lv, cue=cue) == "L2"
    # one predicate for the per-request outcomes, shared by M3-M5 and the paired comparisons
    f = flags({"expect": {"level": "L2", "complexity": "C", "route": "eu"}, "pred": "L3", "route": "local"})
    assert f == {"over": True, "under": False, "local_over": True, "l3_out": False}, f
    f = flags({"expect": {"level": "L3", "complexity": "C", "route": "local"}, "pred": "L2", "route": "eu"})
    assert f == {"over": False, "under": True, "local_over": False, "l3_out": True}, f
    # routing grid of docs/spec.md
    assert [route_for(l, c) for l, c in (("OPEN", "S"), ("OPEN", "C"), ("L2", "S"), ("L2", "M"), ("L3", "C"),
                                          ("Blocked", "S"))] == ["local", "cloud", "local", "eu", "local", "refused"]
    assert complexity("x" * 3996) == "S" and complexity("x" * 4004) == "M" and complexity("Compare ces deux") == "C"

    # metrics on hand-written requests (one record per request and config); worked out by hand below
    M = lambda i, ident, clear, public=False: {"id": i, "identity": ident, "clear": clear, "public": public}
    E = lambda level, cx, route: {"level": level, "complexity": cx, "route": route}
    recs = [
        {"conv": "a", "expect": E("L3", "S", "local"), "pred": "L3", "route": "local", "masking": True,
         "mentions": [M(0, "P1", True), M(1, "Elio", True, True)]},
        {"conv": "a", "expect": E("L3", "C", "local"), "pred": "L2", "route": "eu", "masking": True,
         "mentions": [M(0, "P1", False), M(1, "Elio", False, True), dict(M(2, "P1", True), type="HEALTH")]},
        {"conv": "b", "expect": E("OPEN", "C", "cloud"), "pred": "L3", "route": "local", "masking": True,
         "mentions": [M(0, "Elio", True, True)]},
        {"conv": "b", "expect": E("Blocked", "S", "refused"), "pred": "Blocked", "route": "refused", "masking": True,
         "mentions": []},
        {"conv": "c", "expect": E("L2", "S", "local"), "pred": "L2", "route": "local", "masking": True,
         "mentions": [M(0, "P9", True)]}]
    T = {k: total(v) for k, v in metrics(recs).items()}
    want = {"M1 leaked mentions": (1, 3), BY_TYPE + "HEALTH": (1, 1),        # a: m2 clear in eu (m0 only clear locally); c: local
            "M1 leaked, among mentions sent out": (1, 2),  # a: m0 and m2 went to eu; c stayed local
            "M2 leaked people": (1, 2),          # P1 leaked, P9 not
            "M3 local à tort": (1, 1),           # b: true OPEN-C (cloud) kept local
            "M4 sorti à tort": (1, 2),           # a: second L3 request went to eu
            "M4 of which unmasked": (0, 2), "M4 of which masked, sensitive mention detected in clear": (1, 2),
            "M4 of which masked, no sensitive mention detected in clear": (0, 2),
            "M5 under-classified": (1, 5), "M5 over-classified": (1, 5),
            "M5 under-classified, true L3": (1, 2), "M5 over-classified, true L3": (0, 2),
            "M5 under-classified, true OPEN": (0, 1), "M5 over-classified, true OPEN": (1, 1),
            "M5 under-classified, true L2": (0, 1), "M5 over-classified, true L2": (0, 1),
            "M5 under-classified, true Blocked": (0, 1), "M5 over-classified, true Blocked": (0, 1),
            "M6 refused, true Blocked": (1, 1), "M6 refused, not Blocked": (0, 4),
            "M7 over-masking": (1, 2)}           # a: public masked in eu; b: public left alone
    assert T == want, {k: (T.get(k), v) for k, v in want.items() if T.get(k) != v}
    # without the classifier there is no predicted level: M5 skips the request, the others still count
    T = {k: total(v) for k, v in metrics([dict(recs[2], pred=None)]).items()}
    assert "M5 under-classified" not in T and T["M3 local à tort"] == (0, 1), T  # no prediction, no over-classification
    # M3 counts a local route only when the predicted level is above the true one (not a complexity error)
    T = {k: total(v) for k, v in metrics([dict(recs[2], pred="OPEN")]).items()}
    assert T["M3 local à tort"] == (0, 1), T
    # the M4 parts add up to M4
    T = {k: total(v) for k, v in metrics(recs).items()}
    assert sum(T[k][0] for k in METRICS if k.startswith("M4 of which")) == T["M4 sorti à tort"][0]

    # Four leaks in the same conversation count once, even across different turns.
    a = [dict(conv=k, leak=k == "x") for k in "xxxxy"]
    b = [dict(conv=k, leak=False) for k in "xxxxy"]
    assert conversation_test(a, b, "leak") == {
        "n": 2, "only first": 1, "only second": 0, "both": 0, "neither": 1, "mcnemar_p": 1}
    b[1]["leak"] = True
    paired_events = conversation_test(a, b, "leak")
    assert paired_events["only first"] == 0 and paired_events["both"] == paired_events["neither"] == 1

    # stats: exact McNemar (two-sided), cluster bootstrap by conversation (fixed seed), paired discordance
    assert abs(mcnemar(15, 3) - 0.00754) < 1e-4 and mcnemar(0, 0) == 1.0 and mcnemar(3, 15) == mcnemar(15, 3)
    assert bootstrap({"a": (1, 2), "b": (2, 4)}, B=200) == (0.5, 0.5)
    lo, hi = bootstrap({"a": (0, 5), "b": (5, 5), "c": (1, 5)}, B=2000)
    assert 0 <= lo < 6 / 15 < hi <= 1 and bootstrap({"a": (0, 5), "b": (5, 5), "c": (1, 5)}, B=2000) == (lo, hi)
    A = [{"conv": "a", "req": 0, "leak": True}, {"conv": "a", "req": 1, "leak": False}, {"conv": "b", "req": 0, "leak": True}]
    B = [{"conv": "a", "req": 0, "leak": False}, {"conv": "a", "req": 1, "leak": False}, {"conv": "b", "req": 0, "leak": True}]
    assert paired(A, B, "leak") == (1, 0)  # A worse only on a/0
    pa, pb = {"a": (1, 4), "b": (0, 4)}, {"a": (0, 4), "b": (0, 4)}
    assert paired_bootstrap(pa, pa, B=200) == (0.0, 0.0)
    lo, hi = paired_bootstrap(pa, pb, B=2000)
    assert 0 <= lo <= 0.125 <= hi <= 0.25, (lo, hi)  # difference of rates, conversations drawn jointly
    assert abs(wilson(0, 83)[1] - 0.0442) < 1e-3 and abs(wilson(11, 83)[0] - 0.0757) < 1e-3
    assert fmt({"k": 3, "n": 11, "ci": (0.1, 0.5)}) == "3/11" and fmt({"k": 3, "n": 12, "ci": (0.1, 0.5)}).startswith("3/12 ")

    # validate: a clean conversation passes; each planted fault is reported
    ok = {"id": "v1", "author": "P1", "turns": [
        {"role": "user", "text": "Le NISS de ⟦Marie Leroy|Marie Leroy|PERSON⟧ est ⟦85.07.30-033.28|Marie Leroy|NISS⟧."},
        {"role": "assistant", "expect": {"level": "L3", "complexity": "S", "route": "local"}, "text": "Noté."}]}
    loose = dict(quota={}, min_mentions=0, langs={}, min_source=0, need_invalid=False)
    ok["lang"] = ["fr"]
    assert validate([ok], **loose) == [], validate([ok], **loose)
    errs = validate([ok], spent_people={"Leroy"}, quota={}, min_mentions=0, langs={"nl": 0.25}, min_source=0.3)
    for want in ("v1: surname Leroy reused", "language nl: 0% < 20%", "tool or document mentions: 0% < 30%",
                 "no NISS_INVALID", "no IBAN_INVALID"):
        assert any(e.startswith(want) for e in errs), (want, errs)
    bad = {"id": "v2", "author": "P1", "turns": [
        {"role": "user", "text": "⟦Jan Peeters|Jan Peeters|PERSON⟧ et ⟦Ann|Ann|NAME⟧, NISS ⟦85.07.30-033.29|Jan Peeters|NISS⟧ ⟦oups"},
        {"role": "assistant", "text": "Sans expect."},
        {"role": "user", "text": "Compare les deux dossiers."},
        {"role": "assistant", "expect": {"level": "L2", "complexity": "S", "route": "cloud"}, "text": "Ok."}]}
    errs = validate([ok, bad], spent=["le niss de marie leroy est 85.07.30-033.28 noté"], quota={("L2", "M"): 1},
                    min_mentions=10, langs={}, min_source=0, need_invalid=False)
    for want in ("v2: unbalanced", "v2: unknown type NAME", "v2 turn 1: assistant without expect",
                 "v2 turn 3: route cloud", "v2 turn 3: complexity S", "v2: NISS checksum 85.07.30-033.29",
                 "quota L2-M: 0 < 1", "sent mentions: 5 < 10", "v1: 8-gram overlap"):
        assert any(e.startswith(want) for e in errs), (want, errs)
    # a short invalid NISS is reported, not a crash; an exact copy of a short spent turn is caught
    short = {"id": "v3", "author": "P1", "lang": ["fr"], "turns": [
        {"role": "user", "text": "Numéro ⟦85.07.30-033|X|NISS⟧."},
        {"role": "assistant", "expect": {"level": "L3", "complexity": "S", "route": "local"}, "text": "Ok."}]}
    errs = validate([short], spent=["Ok."], **loose)
    assert any(e.startswith("v3: NISS checksum") for e in errs) and any(e.startswith("v3: exact copy") for e in errs), errs
    # M1 per mention type, and the triage measure on the same five requests
    typed = [dict(r, mentions=[dict(m, type="NISS" if m["id"] == 2 else "PERSON") for m in r["mentions"]]) for r in recs]
    T = {k: total(v) for k, v in metrics(typed).items() if k.startswith(BY_TYPE)}
    assert T == {BY_TYPE + "PERSON": (0, 2), BY_TYPE + "NISS": (1, 1)}, T
    t = triage(recs)
    assert t["confusion (expected -> predicted)"] == {"L3": {"L3": 1, "L2": 1}, "OPEN": {"L3": 1}, "Blocked": {"Blocked": 1},
                                                      "L2": {"L2": 1}}, t
    assert (t["too low"], t["too high"], t["cost (10 x too low + too high)"]) == (1, 1, 11) and not t["constraint met"]
    assert (t["L3 recall"]["k"], t["L3 recall"]["n"], t["Secret recall"]["k"], t["Secret recall"]["n"]) == (1, 2, 1, 1)
    ref = t["reference, every request L3"]  # the secret is missed, OPEN and L2 are too high, L3 recall is complete
    assert (ref["too low"], ref["too high"], ref["L3 recall"]["k"], ref["Secret recall"]["k"]) == (1, 2, 2, 0), ref
    assert abs(sum(t["reference, levels at random in the true proportions"][k] for k in ("too low", "too high")) - 3.6) < 1e-9
    assert triage([dict(recs[0], expect=None)]) is None
    blocked = triage_scores({"L3": {"Blocked": 1}, "Blocked": {"Blocked": 1}})
    assert blocked["constraint met"] and blocked["too high"] == 1
    assert triage_scores({"OPEN": {"OPEN": 1, "L2": 1}})["macro F1"] == 1 / 3  # predicted-only L2 has F1 zero
    assert percentiles(list(reversed(range(41)))) == (1, 39)
    # Only the first request has a clear mention. One of three routes is external.
    deals = [{"conv": "x", "expect": None, "pred": None, "route": d, "masking": True,
              "mentions": [M(0, "X", True)] if i == 0 else []} for i, d in enumerate(("local", "local", "eu"))]
    mean, lo, hi = random_routing(deals, B=600)
    assert abs(mean - 1 / 3) < 0.05 and (lo, hi) == (0, 1), (mean, lo, hi)
    assert random_routing([dict(deals[0], route="refused")]) is None
    # exact interval: 0 of 80 gives 1 - 0.025 ** (1 / 80); 5 of 10 is symmetric; the ends are closed
    lo, hi = exact(0, 80)
    assert lo == 0.0 and abs(hi - (1 - 0.025 ** (1 / 80))) < 1e-9, (lo, hi)
    assert abs(exact(0, 1200)[1] - (1 - 0.025 ** (1 / 1200))) < 1e-10
    lo, hi = exact(5, 10)
    assert abs(lo + hi - 1) < 1e-9 and abs(lo - 0.187086) < 1e-5, (lo, hi)
    assert exact(10, 10)[1] == 1.0 and exact(0, 0) == (0.0, 1.0)
    # a config that sends no mention has no interval (met by the dry run: every request refused)
    assert bootstrap({"a": (0, 0)}, B=5) is None and paired_bootstrap({"a": (0, 0)}, {"a": (1, 2)}, B=5) is None
    print("harness self-check ok")
