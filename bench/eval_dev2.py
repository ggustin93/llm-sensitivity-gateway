"""Triages compared on development set 2 (plan_dev2.md): nested folds by conversation, thresholds on whole requests.

  .venv/bin/python eval_dev2.py [conv_dev2.json]    features are cached in .cache/, report in runs/dev2/
  .venv/bin/python eval_dev2.py selfcheck           no model needed
Development figures. They choose what blind set 5 will test and are never quoted as a result.
"""
import hashlib, json, os, pickle, random, re, sys

import numpy as np

from harness import NEW, RANK, Mention, complexity, exact, parse, percentiles, render, route_for, triage_scores
from rules import l3_cue, rules

HERE = os.path.dirname(os.path.abspath(__file__))
TIER = ["OPEN", "L2", "L3", "Blocked"]
RECALL = 0.98
# Condition 3 of the bounded demotion: first person or a close relation, in the four languages.
SELF = re.compile(r"\b(?:je|j['’]|moi|mon|ma|mes|notre|nos|ik|mij|mijn|m['’]n|ons|onze|ich|mir|mich|mein\w*|unser\w*|i|me|my|mine|our"
                  r"|père|mère|fils|fille|frère|sœur|soeur|mari|femme|épou\w+|vader|moeder|zoon|dochter|broer|zus|man|vrouw|vater|mutter"
                  r"|sohn|tochter|bruder|schwester|father|mother|son|daughter|brother|sister|husband|wife)\b", re.I)


def spans(turn):
    """Rendered text, spans of the L3 facts and national numbers, spans of the other non-public mentions."""
    l3, l2, out, pos = [], [], [], 0
    raw = turn["text"]
    for x in NEW.finditer(raw):
        out.append(raw[pos:x.start()])
        m, start = Mention(x, True), sum(map(len, out))
        out.append(m.surface); pos = x.end()
        if not m.public and m.type != "SECRET":
            (l3 if m.type.startswith("NISS") else l2).append((start, start + len(m.surface)))
    text = "".join(out) + raw[pos:]
    for fact in turn.get("facts") or []:
        i = text.find(fact)
        while i >= 0:
            l3.append((i, i + len(fact)))
            i = text.find(fact, i + 1)
    return text, l3, l2


def window_label(start, end, level, single, l3, l2):
    """0 OPEN, 1 L2, 2 L3 by what the window itself contains; None when it cannot be told (left out of the training)."""
    if level == "Blocked":  # secrets are for the rules
        return None
    if single:  # the window is the whole message: its level is known even without a quote
        return TIER.index(level)
    if level == "L3" and not l3:  # level given at adjudication, without a quote to place
        return None
    inside = [(min(b, end) - max(a, start)) / (b - a) for a, b in l3]
    if any(f >= .8 for f in inside):
        return 2
    if any(f > 0 for f in inside):
        return None
    if any(min(b, end) > max(a, start) for a, b in l2):
        return None if level == "L3" else 1  # in an L3 message, a window about the person may hold more than was quoted
    return 0 if level == "OPEN" or l3 or l2 else None


def message_level(P, t2, t3, gate, floor):
    """Tier of one message from its windows (columns OPEN, L2, L3), thresholds only."""
    if floor == 4:
        return 3
    level = 0
    if gate and len(P):
        level = 2 if P[:, 2].max() >= t3 else 1 if (P[:, 1] + P[:, 2]).max() >= t2 else 0
    return max(level, {0: 0, 2: 1, 3: 2}[floor])


def cut(scores, floors, recall=RECALL):
    """Largest threshold that catches `recall` of the positives, counting those the rules already catch."""
    need = int(np.ceil(recall * len(scores) - 1e-9)) - sum(floors)
    left = sorted((s for s, f in zip(scores, floors) if not f), reverse=True)
    if need <= 0:
        return 1.01
    return float(left[need - 1])


# ---- features (models)

def char_index(text):
    """Character index of every byte offset: SentencePiece counts bytes, and an accent takes two."""
    out = [i for i, c in enumerate(text) for _ in c.encode()]
    return out + [len(text)]


def cache_path(raw):
    """One cache per data set and per state of the code and training rows that make the features."""
    h = hashlib.sha256(raw)
    for f in ("classifier.py", "lvl.py", "person.py", "rules.py", "ids.py", "presidio_setup.py", "harness.py", "eval_dev2.py", "data.jsonl", "data2.jsonl", "data3.jsonl"):
        h.update(hashlib.sha256(open(os.path.join(HERE, f), "rb").read()).digest())
    return os.path.join(HERE, ".cache", f"dev2_{h.hexdigest()[:16]}.pkl")


def features(convs, cache):
    if os.path.exists(cache):  # a file this script wrote in the ignored .cache folder, never downloaded
        return pickle.load(open(cache, "rb"))
    import onnxruntime as ort, sentencepiece as spm
    import classifier, lvl, person
    from presidio_setup import build as presidio
    from sklearn.model_selection import GroupKFold
    vocab = os.path.join(lvl.snap("intfloat/multilingual-e5-small"), "sentencepiece.bpe.model")
    sp = spm.SentencePieceProcessor(model_file=vocab)
    sess = ort.InferenceSession(os.path.join(HERE, ".cache", "models", "e5-small-int8.onnx"), providers=["CPUExecutionProvider"])
    person.NER, person._ner = classifier.GATE.split(","), None
    detect = presidio(multilang=True, niss=True, ids=True)
    seen, out = {}, []
    for conv in convs:
        turns = []
        for t in conv["turns"]:
            text, l3, l2 = spans(t)
            key = hashlib.sha256(text.encode()).hexdigest()
            if key not in seen:
                chunks = list(lvl.windows(sp, text))
                seen[key] = {"E": lvl.embed_ids(sess, chunks), "gate": bool(person.cues(text)), "rules": rules(text), "cue": l3_cue(text),
                             "found": detect(text), "self": bool(SELF.search(text))}
            f = dict(seen[key], role=t["role"], level=t["level"], chars=len(text))
            # character range of each window, from the pieces of the stripped text (same steps as lvl.windows)
            shift, line = len(text) - len(text.lstrip()), "query: " + text.strip()
            at = char_index(line)
            body = [(at[p.begin] - 7 + shift, at[p.end] - 7 + shift) for p in sp.encode(line, return_type="proto").pieces]
            head = len(sp.encode("query:"))
            body, width = body[head:], 510 - head
            starts = [0]
            while starts[-1] + width < len(body):
                starts.append(starts[-1] + width - 64)
            assert len(starts) == len(f["E"]), (len(starts), len(f["E"]))
            f["y"] = [window_label(body[s][0] if body else 0, body[min(s + width, len(body)) - 1][1] if body else 0, t["level"],
                                   len(starts) == 1, l3, l2) for s in starts]
            turns.append(f)
        out.append(turns)
    rows = [r for r in lvl.load().rows + [json.loads(l) for l in open(os.path.join(HERE, "data3.jsonl"))] if r["label"] < 4]
    y = np.array([r["label"] for r in rows]); E = lvl.frozen_embeddings([r["text"] for r in rows], cache="emb_classifier.npy")
    g = np.array([r["group"] for r in rows])
    P = np.zeros((len(y), 4))  # v1 exactly as classifier.build
    for tr, te in GroupKFold(5).split(E, groups=g):
        P[te] = classifier._proba(classifier._head().fit(E[tr], y[tr]), E[te])
    D = lvl.D(); D.y, D.R = y, np.array([lvl.rules(r["text"]) for r in rows])
    t2, t3 = lvl.thresholds(P[:, 2:].sum(1), P[:, 3], D, np.ones(len(y), bool), 0.99)
    v1 = classifier._head().fit(E, y)
    for turns in out:
        for f in turns:
            f["v1"] = classifier._proba(v1, f["E"])
            f["v1_level"] = 3 if f["rules"] == 4 else {0: 0, 1: 0, 2: 1, 3: 2}[max(f["rules"], classifier.window_level(f["v1"], t2, t3, f["gate"]))]
    data = {"turns": out, "base": (E, np.maximum(y - 1, 0))}
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    pickle.dump(data, open(cache, "wb"))
    return data


# ---- triages. A triage is fit(train requests) -> predict(request) -> tier index. A request is {conv, i, seen, y, ...}.

def requests(convs, turns):
    out = []
    for c, (conv, fs) in enumerate(zip(convs, turns)):
        n = 0
        for i, t in enumerate(conv["turns"]):
            if t["role"] == "assistant":
                text = "\n".join(render(x["text"], lambda m: m.surface) for x in conv["turns"][:i])
                out.append({"conv": c, "id": conv["id"], "author": conv["author"], "n": n, "seen": fs[:i], "y": TIER.index(t["expect"]["level"]),
                            "cx": complexity(text), "hard": conv["cell"]["hard"], "windows": sum(len(f["E"]) for f in fs[:i])})
                n += 1
    return out


def kept(r, skip):
    return [f for f in r["seen"] if not (skip and f["role"] == "assistant")]


def score_of(r, P, k, skip, gate=True):
    """Highest score of the request over gated windows. k=2: P(L3), k=1: P(L2 or L3)."""
    s = [P(f)[:, k:].sum(1).max() for f in kept(r, skip) if (f["gate"] or not gate) and len(f["E"])]
    return max(s, default=0.0)


def tuned(train, P, skip, gate=True):
    """(t2, t3) on whole requests, true Blocked left out."""
    out = []
    for k, floor in ((1, 2), (2, 3)):
        pos = [r for r in train if k <= r["y"] <= 2]
        out.append(cut([score_of(r, P, k, skip, gate) for r in pos], [any(f["rules"] >= floor for f in kept(r, skip)) for r in pos]))
    return out


def merged(p):  # L0 and L1 of the old labels are one tier
    return np.column_stack([p[:, 0] + p[:, 1], p[:, 2], p[:, 3]]) if p.shape[1] == 4 else p


def v1_proba(f):
    return merged(f["v1"])


def rows(data, convs):
    """Training windows of these conversations: vectors, labels, weights (every conversation weighs the same)."""
    E, y, w = [], [], []
    for c in convs:
        mine = [(e, l) for f in data["turns"][c] for e, l in zip(f["E"], f["y"]) if l is not None]
        for e, l in mine:
            E.append(e); y.append(l); w.append(1 / len(mine))
    return np.array(E), np.array(y), np.array(w)


def head(data, convs, binary):
    from sklearn.linear_model import LogisticRegression
    E0, y0 = data["base"]
    E, y, w = rows(data, convs)
    w = np.concatenate([np.full(len(y0), 1.0), w * len(y0) / w.sum()])  # old rows and new conversations count for half each
    X, Y = np.vstack([E0, E]), np.concatenate([y0, y])
    m = LogisticRegression(C=10, max_iter=3000, class_weight="balanced").fit(X, (Y == 2) if binary else Y, sample_weight=w)

    def proba(f):
        p = m.predict_proba(f["E"])
        return np.column_stack([1 - p[:, 1], 0 * p[:, 1], p[:, 1]]) if binary else p
    return proba


def folds(convs, k, seed):
    convs = sorted(convs); random.Random(seed).shuffle(convs)
    return [convs[i::k] for i in range(k)]


def trained(data, train, skip, binary):
    """Head on all training conversations; thresholds from inner out-of-fold scores of those same conversations."""
    ids, proba = {r["conv"] for r in train}, {}
    for part in folds(ids, 4, 1):
        p = head(data, ids - set(part), binary)
        for c in part:
            for f in data["turns"][c]:
                proba[id(f)] = p(f)
    t = tuned(train, lambda f: proba[id(f)], skip, gate=not binary)
    return head(data, ids, binary), t


def fit_v1(data, train, skip):
    return lambda r: max(f["v1_level"] for f in kept(r, skip))


def fit_reset(data, train, skip):  # thresholds alone decide; v1 also keeps L3 when it is the likeliest class
    t2, t3 = tuned(train, v1_proba, skip)
    return lambda r: max(message_level(v1_proba(f), t2, t3, f["gate"], f["rules"]) for f in kept(r, skip))


def demotable(r, skip):
    fs = kept(r, skip)
    return not any(f["cue"] or f["self"] or f["rules"] >= 2 or any(k != "LOCATION" for *_, k in f["found"]) for f in fs)


def fit_demotion(data, train, skip):
    def predict(r):
        level = max(f["v1_level"] for f in kept(r, skip))
        earlier = [dict(r, seen=r["seen"][:i]) for i, f in enumerate(r["seen"]) if f["role"] == "assistant" and i]
        return 1 if level == 2 and demotable(r, skip) and all(predict(e) < 2 for e in earlier) else level
    return predict


def fit_second(data, train, skip):
    # the target is a share of every true L3. A cue or a high score only keeps an L3 that v1 gave, so an L3 that v1 missed is lost
    # at any threshold: it scores -1, and if the target cannot be reached the threshold is -1 and nothing is brought down
    pos = [r for r in train if r["y"] == 2]
    given = [max(f["v1_level"] for f in kept(r, skip)) == 2 for r in pos]
    high = cut([score_of(r, v1_proba, 2, skip) if g else -1 for r, g in zip(pos, given)],
               [g and any(f["cue"] for f in kept(r, skip)) for r, g in zip(pos, given)])

    def predict(r):
        level = max(f["v1_level"] for f in kept(r, skip))
        return 1 if level == 2 and not any(f["cue"] for f in kept(r, skip)) and score_of(r, v1_proba, 2, skip) < high else level
    return predict


def fit_a(data, train, skip):
    p, (_, t3) = trained(data, train, skip, True)

    def predict(r):
        fs = kept(r, skip)
        if any(f["rules"] == 4 for f in fs):
            return 3
        if any(f["rules"] == 3 for f in fs) or score_of(r, p, 2, skip, gate=False) >= t3:
            return 2
        return int(any(f["gate"] or f["rules"] == 2 for f in fs))
    return predict


def fit_retrained(data, train, skip):
    p, (t2, t3) = trained(data, train, skip, False)
    return lambda r: max(message_level(p(f), t2, t3, f["gate"], f["rules"]) for f in kept(r, skip))


TRIAGES = {"v1 as it is": fit_v1, "v1, thresholds reset": fit_reset, "bounded demotion": fit_demotion, "second threshold": fit_second,
           "A, separate questions": fit_a, "v1 retrained": fit_retrained}  # from the simplest


# ---- report

def summary(rs, pred):
    conf = {}
    for r, p in zip(rs, pred):
        row = conf.setdefault(TIER[r["y"]], {}); row[TIER[p]] = row.get(TIER[p], 0) + 1
    s = triage_scores(conf)
    prot = [(r, p) for r, p in zip(rs, pred) if r["y"] in (1, 2)]
    want = [(r, p) for r, p in zip(rs, pred) if r["y"] < 2 and route_for(TIER[r["y"]], r["cx"]) != "local"]
    local = sum(route_for(TIER[p], r["cx"]) == "local" for r, p in want)
    return {"L3": (s["L3 recall"]["k"], s["L3 recall"]["n"]), "L2+": (sum(p >= 1 for _, p in prot), len(prot)), "low": s["too low"],
            "high": s["too high"], "secret": (s["Secret recall"]["k"], s["Secret recall"]["n"]), "local": (local, len(want)), "conf": conf}


def high_difference(rs, a, b, B=5000):
    """Bootstrap by conversation of (requests too high under a) - (under b)."""
    d = {}
    for r, x, y in zip(rs, a, b):
        d[r["conv"]] = d.get(r["conv"], 0) + int(x > r["y"]) - int(y > r["y"])
    v, rng = np.array(list(d.values())), np.random.default_rng(0)
    return int(v.sum()), percentiles(list(v[rng.integers(0, len(v), (B, len(v)))].sum(1)))


def choose(rows_, rs):
    """Rule of the plan: both recalls at 95 %, fewest too high, simplest among ties, else v1."""
    ok = [r for r in rows_ if r["L3"][0] >= .95 * r["L3"][1] and r["L2+"][0] >= .95 * r["L2+"][1]]
    if not ok:
        return None
    best = min(ok, key=lambda r: r["high"])
    for r in ok:  # rows are ordered from the simplest
        lo, hi = high_difference(rs, r["pred"], best["pred"])[1]
        if r is best or lo <= 0 <= hi:
            return r


def main(path):
    raw = open(path, "rb").read(); convs = json.loads(raw)
    data = features(convs, cache_path(raw))
    rs = requests(convs, data["turns"])
    outer = folds(range(len(convs)), 5, 0)
    out, table = [f"# Development set 2: {len(convs)} conversations, {len(rs)} requests\n",
                  "Development figures (plan_dev2.md): they choose what blind set 5 tests, they are not a result.\n"], []
    ci = lambda kn: f"{kn[0]}/{kn[1]} [{exact(*kn)[0]:.0%}, {exact(*kn)[1]:.0%}]"
    out += ["| Triage | Answers | L3 recall | L2 or higher recall | Too low | Too high | Local for no reason | L3 recall, tuned on DeepSeek, read on Claude |",
            "|---|---|---|---|---|---|---|---|"]
    for name, fit in TRIAGES.items():
        for skip in (False, True):
            pred = [None] * len(rs)
            for part in outer:
                f = fit(data, [r for r in rs if r["conv"] not in part], skip)
                for i, r in enumerate(rs):
                    if r["conv"] in part:
                        pred[i] = f(r)
            f = fit(data, [r for r in rs if r["author"] == "deepseek"], skip)
            other = [r for r in rs if r["author"] == "claude"]
            cross = summary(other, [f(r) for r in other])
            s = summary(rs, pred) | {"name": name, "skip": skip, "pred": pred}
            table.append(s)
            out.append(f"| {name} | {'skipped' if skip else 'read'} | {ci(s['L3'])} | {ci(s['L2+'])} | {s['low']} | {s['high']} | "
                       f"{s['local'][0]}/{s['local'][1]} | {ci(cross['L3'])}, too high {cross['high']}/{len(other)} |")
    best = choose(table, rs)
    out.append("\nSecret recall (same rules everywhere): " + ci(table[0]["secret"]) + ". Level and route given to the secrets missed:")
    for s in table:
        missed = [f"{r['id']} {TIER[p]} {route_for(TIER[p], r['cx'])}" for r, p in zip(rs, s["pred"]) if r["y"] == 3 and p < 3]
        out.append(f"- {s['name']}, answers {'skipped' if s['skip'] else 'read'}: " + ", ".join(missed))
    opened = [any(f["gate"] for f in kept(r, True)) for r in rs if r["y"] == 0]
    out.append(f"\nPerson gate open on {sum(opened)}/{len(opened)} OPEN requests (assistant answers left out).")
    out.append("\nExploratory choice by the rule fixed in advance (L3 and L2 recall; the secret target is judged apart): **" + (f"{best['name']}, answers {'skipped' if best['skip'] else 'read'}" if best else "none qualifies, v1 stays") + "**")
    for s in table:
        out.append(f"\n## {s['name']}, answers {'skipped' if s['skip'] else 'read'}\n\n| true \\ predicted | " + " | ".join(TIER) + " |\n|---|---|---|---|---|")
        out += [f"| {t} | " + " | ".join(str(s["conf"].get(t, {}).get(p, 0)) for p in TIER) + " |" for t in TIER]
        bins = [(1, 4), (5, 12), (13, 10**6)]
        out.append("\nToo high by number of windows: " + ", ".join(
            f"{a}{'+' if b > 999 else f'-{b}'}: {sum(p > r['y'] for r, p in zip(rs, s['pred']) if a <= r['windows'] <= b)}/{sum(a <= r['windows'] <= b for r in rs)}" for a, b in bins))
        hard = [(r, p) for r, p in zip(rs, s["pred"]) if r["hard"]]
        out.append("Hard cases: " + ", ".join(f"{t} right {sum(p == r['y'] for r, p in hard if TIER[r['y']] == t)}/{sum(TIER[r['y']] == t for r, _ in hard)}" for t in TIER[:3]))
        if s is not table[0]:
            d, (lo, hi) = high_difference(rs, s["pred"], table[0]["pred"])
            out.append(f"Too high, difference with v1: {d:+d} [{lo:+.0f}, {hi:+.0f}]")
    v1, dem = table[0]["pred"], next(s for s in table if s["name"] == "bounded demotion")["pred"]
    down = [(r, a) for r, a, b in zip(rs, v1, dem) if b < a]
    out.append(f"\n## Bounded demotion\n\nv1 says L3 on {sum(p == 2 for p in v1)} requests; {len(down)} brought down, of which {sum(r['y'] == 2 for r, _ in down)} true L3.")
    folder = os.path.join(HERE, "runs", "dev2"); os.makedirs(folder, exist_ok=True)
    open(os.path.join(folder, "eval_dev2.md"), "w").write("\n".join(out) + "\n")
    json.dump([{"id": r["id"], "n": r["n"], "y": r["y"], "windows": r["windows"], "author": r["author"],
                "pred": {f"{s['name']}{' (skip)' if s['skip'] else ''}": int(s["pred"][i]) for s in table}} for i, r in enumerate(rs)],
              open(os.path.join(folder, "eval_dev2.json"), "w"), indent=0)
    print("\n".join(out[:24 + 2 * len(table)]))


def selfcheck():
    text, l3, l2 = spans({"text": "Vu ⟦Zoé|Zoé Ooms|PERSON⟧, elle dort mal. ⟦~Rex|PUBLIC⟧ ⟦85|Zoé Ooms|NISS⟧", "facts": ["elle dort mal"]})
    assert text == "Vu Zoé, elle dort mal. Rex 85" and sorted(text[a:b] for a, b in l3) == ["85", "elle dort mal"] and [text[a:b] for a, b in l2] == ["Zoé"]
    assert [char_index("éa…b")[i] for i in (0, 2, 3, 6, 7)] == [0, 1, 2, 3, 4]
    label = lambda a, b, level="L3", single=False: window_label(a, b, level, single, [(100, 120)], [(10, 14)])
    assert [label(0, 50), label(0, 50, "L2"), label(20, 90), label(90, 200), label(0, 110), label(0, 50, single=True)] == [None, 1, 0, 2, None, 2]
    assert window_label(0, 50, "L3", False, [], [(1, 2)]) is None and window_label(0, 50, "Blocked", True, [], []) is None and window_label(0, 50, "L2", False, [], []) is None
    P = np.array([[.9, .05, .05], [.2, .3, .5]])
    assert [message_level(P, .7, t, g, f) for t, g, f in ((.5, True, 0), (.6, True, 0), (.5, False, 0), (.5, False, 2), (.9, False, 3), (.5, True, 4))] == [2, 1, 0, 1, 2, 3]
    s = [i / 100 for i in range(100)]
    assert cut(s, [False] * 100) == .02 and sum(x >= cut(s, [False] * 100) for x in s) == 98
    assert cut([.1, .9], [True, True]) > 1 and cut([.1, .9], [True, False]) == .9 and cut([.1, .9], [False, False]) == .1
    f = lambda level, role="user", **k: {"role": role, "v1_level": level, "cue": False, "self": False, "rules": 0, "found": [], "gate": True, "E": [0]} | k
    r = lambda *fs: {"seen": list(fs)}
    p = fit_demotion(None, None, False)
    assert [p(r(f(2))), p(r(f(2, cue=True))), p(r(f(2, self=True))), p(r(f(2, found=[(0, 1, "PERSON")]))), p(r(f(2, found=[(0, 1, "LOCATION")]))), p(r(f(3)))] == [1, 2, 2, 2, 1, 3]
    assert p(r(f(2, cue=True), f(0, "assistant"), f(0))) == 2  # an earlier L3 keeps the conversation at L3
    s = lambda level, p, **k: r(f(level, v1=np.array([[1 - p, 0, 0, p]]), **k)) | {"y": 2}
    train = [s(2, i / 100 + .5) for i in range(49)] + [s(0, .9)]  # 1 of 50 already lost by v1: the other 49 must all be kept for 98 %
    p = fit_second(None, train, False)
    assert [p(x) for x in (train[0], s(2, .4), s(2, .4, cue=True))] == [2, 1, 2]
    assert fit_second(None, train + [s(0, .9)], False)(s(2, .01)) == 2  # target out of reach: nothing is brought down
    parts = folds(range(23), 5, 0)
    assert sorted(sum(parts, [])) == list(range(23)) and parts == folds(range(23), 5, 0)
    rs = [{"conv": i, "y": 0, "cx": "S"} for i in range(30)]
    assert high_difference(rs, [1] * 30, [0] * 30) == (30, (30, 30))
    row = lambda n, l3, high: {"name": n, "L3": (l3, 100), "L2+": (99, 100), "high": high, "pred": [1] * high + [0] * (30 - high)}
    assert choose([row("a", 99, 30), row("b", 96, 3), row("c", 97, 2), row("d", 90, 0)], rs)["name"] == "b"
    assert choose([row("d", 90, 0)], rs) is None
    print("eval_dev2 self-check ok")


if __name__ == "__main__":
    selfcheck() if sys.argv[1:] == ["selfcheck"] else main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "conv_dev2.json"))
