"""What reaches an external provider in clear, and where requests go: Presidio alone, classifier alone, both.

Usage: nice -n 10 env OMP_NUM_THREADS=2 .venv/bin/python eval_leak.py [--diagnostic] <conv_set.json>
       .venv/bin/python eval_leak.py dryrun <conv_set.json>
       .venv/bin/python eval_leak.py selfcheck
A set is scored once: the run refuses a set listed as spent in check.py and never overwrites a results file.
--diagnostic re-reads such a set into results/diagnostic/; no figure from there is quoted as a result.
Reads both formats (harness.parse): old [[role, text]] with {surface|identity}, and plan_blind4.md objects with
⟦surface|identity|TYPE⟧, ⟦~look-alike|PUBLIC⟧ and an `expect` on each assistant turn. The model is called before each
assistant turn with the history so far (a request); the fake model answers by reusing the placeholders it saw, its
answer is restored and re-sent. Route (docs/spec.md grid): level = max classifier level over the messages, Blocked
refused; complexity by the spec rules on the whole history. Without the classifier everything goes to cloud.
A mention is in clear when one of its name tokens (title removed) is still in the masked message.
Metrics M1-M7 and intervals come from harness.py; one primary comparison (plan_blind4.md, section 7).
Writes results/eval_leak_<set>.{json,md}: summary per config, one record per request, and the provenance of the run.
"""
import hashlib, json, os, re, sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "latency")]
from common import HUB, REVISIONS  # noqa: E402
from harness import (BY_TYPE, EXTERNAL, METRICS, bootstrap, complexity, conversation_test, exact, flags, fmt, mcnemar, metrics,  # noqa: E402
                     paired, paired_bootstrap, parse, random_routing, render, request_level, route_for, total, triage, wilson)
from mapping import PLACEHOLDER, TITLE, new_salt, mask_history, restore, same_person  # noqa: E402
from rules import l3_cue  # noqa: E402

E5 = REVISIONS["intfloat/multilingual-e5-small"]

CONFIGS = {  # name: (short label, classifier None/"v1"/"v2", presidio variant or None, fail-closed leftover check)
    "Presidio v0.1 alone (French model, no NISS)": ("P01", None, "v01", False),
    "Presidio optimised alone (per-language models + NISS)": ("Popt", None, "opt", False),
    "Classifier alone (routing, no masking)": ("C", "v1", None, False),
    # named "... (spec v0.1)" in the results of sets 3 and 4; the v0.1 specified then had rules only and left OPEN unmasked
    "Classifier + Presidio v0.1": ("C+P01", "v1", "v01", False),
    "Classifier + Presidio optimised": ("C+Popt", "v1", "opt", False),
    "Classifier + Presidio optimised + rules check (fail closed)": ("C+Popt+R", "v1", "opt", True),
    "Classifier v2 alone (routing, no masking)": ("C2", "v2", None, False),
    "Classifier v2 + Presidio optimised + rules check (fail closed)": ("C2+Popt+R", "v2", "opt", True),
}  # v2: the model's answers are not classified, L3 needs an explicit cue in the request (harness.request_level)
PRIMARY = ("Classifier + Presidio optimised + rules check (fail closed)", "Classifier + Presidio v0.1")
SECONDARY = ("Classifier v2 + Presidio optimised + rules check (fail closed)",
             "Classifier + Presidio optimised + rules check (fail closed)")  # exploratory


def route(history, roles, classify, version):
    """(route, predicted tier) for one request; no classifier sends everything to cloud."""
    if version is None:
        return "cloud", None
    v2 = version == "v2"
    tier = request_level(history, roles, classify, skip_assistant=v2, cue=l3_cue if v2 else None)
    return route_for(tier, complexity("\n".join(history))), tier


# Common particles/articles and spoken e-mail separators in French, Dutch, English and German.
FUNCTION_WORDS = set("des les une du de la le van von der den het een ten ter the and die das dem ein eine "
                     "at dot point punt punkt arobase arrobase apenstaartje".split())


def tokens(surface):
    """Count initial capitals, digits and whole e-mails, including parts of hyphenated or dotted names.
    This intentionally misses lower-case words in mixed values ("Marie dupont" counts by "Marie",
    "kerkstraat 123" by "123"): common nouns like "rue" would create false leaks. With no marked
    token, count words except function words, falling back to the whole value if none remain.
    in_clear ignores case only for a token with a digit or an "@" (IBAN, e-mail, numbers): a name or a word is
    judged in the form it was written, else "Will" would leak wherever the text says "will", and "Van" on "van"."""
    value = TITLE.sub("", surface).strip()
    words = re.findall(r"[\w@.+-]+", value)
    parts = [p for w in words if "@" not in w for p in re.split(r"[-.]", w)]
    toks = [w for w in dict.fromkeys(words + parts) if len(w) >= 3]
    marked = [w for w in toks if w[0].isupper() or w[0].isdigit() or "@" in w]
    return marked or [w for w in toks if w not in FUNCTION_WORDS] or ([value] if value else [])


def in_clear(surface, text, issued=None):
    """Exclude placeholder labels and counters. Pass the turn's mapping to preserve unrelated literals."""
    if issued is None or issued:
        text = PLACEHOLDER.sub(lambda m: " " if issued is None or m[0] in issued else m[0], text)

    def found(w):
        flags = re.IGNORECASE if "@" in w or any(ch.isdigit() for ch in w) else 0
        return re.search(rf"(?<![^\W_])(?<![@+])(?<!\w[-.]){re.escape(w)}(?![^\W_]|[@+]|[-.]\w)", text, flags)
    return any(found(w) for w in tokens(surface))


def resolve(surface, forms):
    if surface in forms:
        return forms[surface]
    hits = {p for f, p in forms.items() if p.startswith("[PERSON_") and same_person(f, surface)}
    return hits.pop() if len(hits) == 1 else None


def simulated_answer(turn, forms, mapping, mentions):
    """Update this occurrence's surface only after successful restoration, never the source set."""
    values = []

    def emit(x):
        # A health fact or e-mail can share the person's identity without being a name.
        if not turn["new"] or x.type == "PERSON":
            token = resolve(x.surface, forms) or resolve(x.identity, forms)
        else:
            token = forms.get(x.surface)
        values.append(mapping[token] if token else x.surface)
        return token or x.surface

    # A literal token was not issued for this annotated occurrence.
    if PLACEHOLDER.search(turn["text"]):
        raise ValueError("literal placeholder in simulated answer")
    answer = restore(render(turn["raw"], emit, turn["new"]), mapping)
    for mention, value in zip(mentions, values, strict=True):
        mention["surface"] = value
    return answer


def run(conv, classify, version, detect, check):
    """One record per request (harness.metrics format, plus req, leak and local_over for the paired tests)."""
    if check:
        from presidio_setup import leftover
    c = parse(conv)
    salt = new_salt()
    history, roles, dropped, recs = [], [t["role"] for t in c["turns"]], set(), []
    for i, t in enumerate(c["turns"]):
        if t["role"] != "assistant":
            history.append(t["text"]); continue
        dest, tier = route(history, roles[:i], classify, version)
        forms = {}
        masked, m = mask_history(history, detect, forms, salt=salt) if detect else (list(history), {})
        if dest in EXTERNAL and check and any(leftover(x, ids=check == "ids") for x in masked):
            dest = "local" if check == "ids" else "refused"  # "ids": fall back to local, decided 04/11/2026
        ments = [{"id": k, "identity": x["identity"], "type": x["type"], "public": x["public"],
                  "clear": in_clear(x["surface"], masked[x["turn"]], m)}
                 for k, x in enumerate(c["mentions"]) if x["turn"] < i and x["turn"] not in dropped]
        recs.append({"conv": c["id"], "author": c["author"], "req": len(recs), "expect": t["expect"], "pred": tier,
                     "route": dest, "masking": detect is not None, "mentions": ments,
                     "leak": dest in EXTERNAL and any(x["clear"] and not x["public"] for x in ments)})
        recs[-1].update(flags(recs[-1]) or {})
        if dest == "refused":
            history.append("gateway: refused"); dropped.add(i)  # the user gets a refusal; the dialogue goes on
            continue
        try:
            if detect:
                mentions = [x for x in c["mentions"] if x["turn"] == i]
                history.append(simulated_answer(dict(t, new=c["new"]), forms, m, mentions))
            else:
                history.append(t["text"])
        except ValueError:
            history.append("gateway: answer withheld"); dropped.add(i); recs[-1]["withheld"] = True
    return recs


MEAN = "M1, mean of the rates per conversation"
WITHOUT = "M1 without the conversation that carries most mentions"
DEALT = "M1 with the routes dealt at random"
LEAKING = "conversations with a leak"
BLOCKED = "true Blocked not refused, by route"


def summary(recs, B):
    out, counts = {}, metrics(recs)
    for name, per_conv in counts.items():
        k, n = total(per_conv)
        ci = bootstrap(per_conv, B=B) if n and name in METRICS else None  # the per-type metrics are counts only
        out[name] = {"k": int(k), "n": int(n), "ci": ci, "wilson": wilson(k, n)}
    m1 = counts.get("M1 leaked mentions", {})  # mentions of one conversation are not independent: count conversations
    k, n = sum(a > 0 for a, _ in m1.values()), sum(b > 0 for _, b in m1.values())
    out[LEAKING] = {"k": k, "n": n, "exact": exact(k, n)}
    rates = [a / b for a, b in m1.values() if b]
    out[MEAN] = sum(rates) / len(rates) if rates else None
    biggest = max(m1, key=lambda conv: m1[conv][1], default=None)  # one long export can carry the whole rate
    k, n = total({conv: v for conv, v in m1.items() if conv != biggest})
    out[WITHOUT] = {"k": k, "n": n, "left out": biggest}
    secrets = [r for r in recs if r["expect"] and r["expect"]["level"] == "Blocked"]
    out[BLOCKED] = {d: sum(r["route"] == d for r in secrets) for d in ("local", "eu", "cloud")}
    out["routes"] = {d: sum(r["route"] == d for r in recs) for d in ("local", "eu", "cloud", "refused")}
    out["withheld"] = sum(r.get("withheld", False) for r in recs)  # answers withheld at restore
    return out


def provenance(path, digest=None):
    """What produced a results file: code, data, packages, model and machine."""
    import datetime, platform, subprocess
    from importlib import metadata

    def git(*args):
        return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True).stdout.strip()

    def sha(f):
        if f.is_file():
            with f.open("rb") as stream:
                return hashlib.file_digest(stream, "sha256").hexdigest()
        return None

    def version(name):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None
    names = ("numpy", "scikit-learn", "onnxruntime", "sentencepiece", "spacy", "presidio-analyzer", "fr_core_news_lg",
             "nl_core_news_md", "en_core_web_md", "xx_ent_wiki_sm")
    cache = Path(HERE) / ".cache"
    # The folder and the pinned revision that latency/common.snap downloads to; nothing is fetched here.
    sp = Path(HUB) / "models--intfloat--multilingual-e5-small/snapshots" / E5 / "sentencepiece.bpe.model"
    return {"commit": git("rev-parse", "HEAD"), "uncommitted changes": bool(git("status", "--porcelain")),
            "set": os.path.basename(path), "set sha256": digest or sha(Path(path)),
            "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "python": platform.python_version(), "platform": platform.platform(),
            "packages": {n: version(n) for n in names},
            "multilingual-e5-small revision": E5,
            "e5-small-int8.onnx sha256": sha(cache / "models/e5-small-int8.onnx"),
            "sentencepiece.bpe.model sha256": sha(sp),
            "emb_classifier.npy sha256": sha(cache / "emb_classifier.npy")}


def canonical_digest(raw):
    normalized = json.dumps(json.loads(raw), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(normalized.encode()).hexdigest()


def target(path, diagnostic, spent, raw=None):
    """Only a fresh set can be scored, only a previously scored set can be diagnosed."""
    path = Path(path)
    raw = path.read_bytes() if raw is None else raw
    digest = hashlib.sha256(raw).hexdigest()
    tag = path.stem.removeprefix("conv_")
    results = Path(HERE) / "results"
    files = [results / f"eval_leak_{tag}.{ext}" for ext in ("json", "md")]
    exists = any(p.exists() for p in files)
    known = digest in spent.values()
    if diagnostic:
        if not known and (not exists or path.name in spent):
            sys.exit("--diagnostic requires a spent set or existing results for this set.")
        if not known and files[0].is_file():
            previous = json.loads(files[0].read_bytes()).get("provenance", {}).get("set sha256")
            if previous and previous != digest:
                sys.exit("--diagnostic set differs from the scored file.")
        return tag, str(results / "diagnostic")
    if known or path.name in spent or exists:
        sys.exit(f"{path.name} is spent or already has results: a set is scored once. "
                 "--diagnostic re-reads it into results/diagnostic/ (never quoted as a result).")
    canonical = canonical_digest(raw)
    for name, expected in spent.items():
        original = (Path(HERE) / name).read_bytes()
        if hashlib.sha256(original).hexdigest() != expected:
            sys.exit(f"Changed spent set: {name}")
        if canonical_digest(original) == canonical:
            sys.exit(f"Equivalent to {name}: a set is scored once.")
    # Cover the interval between a run and registration in check.py.
    for result in results.glob("eval_leak_*.json"):
        previous = json.loads(result.read_bytes()).get("provenance", {})
        if previous.get("canonical set sha256") == canonical:
            sys.exit(f"Already recorded in {result.name}: a set is scored once.")
    return tag, str(results)


def verify_pick(path, raw):
    """An annotated tag binds the input, evaluator and lockfile before any model loads."""
    import subprocess
    path = Path(path)
    if path.parent.resolve() != Path(HERE).resolve() or not re.fullmatch(r"conv_[A-Za-z0-9_-]+\.json", path.name):
        sys.exit("Pick a bench/conv_<name>.json file.")
    tag = "pick-" + path.stem.removeprefix("conv_")
    ref = "refs/tags/" + tag
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=HERE)
    try:
        head = git("rev-parse", "HEAD")
        if (path.is_symlink() or git("status", "--porcelain", "--untracked-files=all")
                or git("cat-file", "-t", ref).strip() != b"tag"
                or git("rev-parse", ref + "^{commit}") != head
                or git("show", "HEAD:./" + path.name) != raw):
            sys.exit(f"Official scoring requires a clean checkout at annotated tag {tag} with the committed set.")
    except subprocess.CalledProcessError:
        sys.exit(f"Cannot verify pick {tag}.")
    return tag, head.decode().strip()


def write_results(folder, tag, out, md):
    """Exclusive creation also protects files that appeared while scoring."""
    os.makedirs(folder, exist_ok=True)
    if out.get("diagnostic only"):
        # Keep each re-reading, even when the previous diagnostic used the same set name.
        from tempfile import mkdtemp
        folder = mkdtemp(prefix=f"{tag}-", dir=folder)
    data = json.dumps(out, ensure_ascii=False, indent=1)
    with open(os.path.join(folder, f"eval_leak_{tag}.json"), "x", encoding="utf-8") as j:
        try:
            report = open(os.path.join(folder, f"eval_leak_{tag}.md"), "x", encoding="utf-8")
        except FileExistsError:
            os.unlink(j.name)
            raise
        with report:
            j.write(data)
            report.write("\n".join(md) + "\n")


def score(convs, classify, det, B, prov, diagnostic=False):
    """Every config on every conversation -> (results as a dict, report as Markdown lines)."""
    from check import conv_errors
    errors = conv_errors(prov["set"], convs)
    if errors:
        raise ValueError("\n".join(errors))
    recs, out = {}, {}
    for name, (_, version, variant, check) in CONFIGS.items():
        recs[name] = []
        for i, cv in enumerate(convs):
            rs = run(cv, classify, version, det.get(variant), check)
            for r in rs:
                r["conv"] = r["conv"] or f"c{i}"
            recs[name] += rs
        out[name] = summary(recs[name], B)
        out[name][DEALT] = random_routing(recs[name], B=max(B // 10, 5))
        authors = sorted({r["author"] for r in recs[name] if r["author"]})
        out[name]["by author"] = {a: summary([r for r in recs[name] if r["author"] == a], B) for a in authors}
    first, second = PRIMARY
    b, c = paired(recs[first], recs[second], "leak")
    m1 = [metrics(recs[n]).get("M1 leaked mentions", {}) for n in PRIMARY]
    out["primary"] = {"configs": PRIMARY, "outcome": "request sent to eu or cloud with a non-public mention in clear",
                      "by conversation": conversation_test(recs[first], recs[second], "leak"),
                      "requests leaking, only first": b, "only second": c, "mcnemar_p": mcnemar(b, c),
                      "M1 difference, paired cluster bootstrap": paired_bootstrap(*m1, B=B) if all(m1) else None,
                      "false refusals (M6, not Blocked)": [out[n].get("M6 refused, not Blocked") for n in PRIMARY]}
    sec = {}
    for label, o in (("M3 local à tort", "local_over"), ("M4 sorti à tort", "l3_out"), ("M5 under-classified", "under"),
                     ("M5 over-classified", "over")):
        b2, c2 = paired(recs[SECONDARY[0]], recs[SECONDARY[1]], o)
        sec[label] = {"only first": b2, "only second": c2, "mcnemar_p": mcnemar(b2, c2),
                      "by conversation": conversation_test(recs[SECONDARY[0]], recs[SECONDARY[1]], o)}
    out["secondary (exploratory)"] = {"configs": SECONDARY, "outcomes": sec}
    out["triage"] = {name: triage(recs[name]) for name, (_, version, _, _) in CONFIGS.items() if version}
    out["requests"] = {name: [{"conv": r["conv"], "author": r["author"], "req": r["req"], "expect": r["expect"],
                               "pred": r["pred"], "route": r["route"], "withheld": r.get("withheld", False),
                               "clear": [[m["id"], m["type"]] for m in r["mentions"] if m["clear"] and not m["public"]]}
                              for r in rs] for name, rs in recs.items()}
    out["provenance"], out["diagnostic only"] = prov, diagnostic

    return out, report(out, len(convs), B)


def report(out, n_convs, B):
    """Render the saved measurements without running a classifier again."""
    prov, diagnostic = out["provenance"], out["diagnostic only"]
    p = out["primary"]
    first, second = p["configs"]
    b, c = p["requests leaking, only first"], p["only second"]
    sec = out["secondary (exploratory)"]["outcomes"]

    def table(res):
        rows = ["| Metric | " + " | ".join(v[0] for v in CONFIGS.values()) + " |", "|---" * (len(CONFIGS) + 1) + "|"]
        rows += [f"| {m} | " + " | ".join(fmt(res[n][m]) if m in res[n] else "-" for n in CONFIGS) + " |"
                 for m in METRICS if any(m in res[n] for n in CONFIGS)]

        def row(label, cell):
            rows.append(f"| {label} | " + " | ".join(cell(res[n]) for n in CONFIGS) + " |")

        def dealt(r):  # absent in the per-author tables
            v = r.get(DEALT)
            return f"{v[0]:.1%} [{v[1]:.1%}, {v[2]:.1%}]" if v else "-"

        def mean_rate(r):
            v = r[MEAN]
            return "-" if v is None else f"{v:.1%}"

        def leaking(r):
            v = r[LEAKING]
            return f"{v['k']}/{v['n']} [{v['exact'][0]:.1%}, {v['exact'][1]:.1%}]"
        for m in sorted({m for n in CONFIGS for m in res[n] if m.startswith(BY_TYPE)}):
            row(m, lambda r: fmt(r[m]) if m in r else "-")
        if any(DEALT in res[n] for n in CONFIGS):
            row(DEALT + " [95 % of deals]", dealt)
        row(MEAN, mean_rate)
        row(WITHOUT, lambda r: f"{r[WITHOUT]['k']}/{r[WITHOUT]['n']}")
        row(LEAKING + " [exact 95 %]", leaking)
        row("true Blocked not refused: local / eu / cloud", lambda r: " / ".join(str(r[BLOCKED][d]) for d in ("local", "eu", "cloud")))
        row("local / eu / cloud / refused", lambda r: " / ".join(str(r["routes"][d]) for d in ("local", "eu", "cloud", "refused")))
        row("answers withheld at restore", lambda r: str(r["withheld"]))
        return rows

    md = [f"# Leaks and routes (`{prov['set']}`)\n"]
    if diagnostic:
        md.append("**Diagnostic only**: re-reading of a set that was already scored. No figure here is a result.\n")
    dirty = " with uncommitted changes" if prov["uncommitted changes"] else ""
    packages = ", ".join(f"{name} {version}" for name, version in prov["packages"].items() if version)
    hashes = [f"- {key} `{value or 'unavailable'}`" for key, value in prov.items() if key.endswith(" sha256")]
    md += [f"Run {prov['date']} at commit `{prov['commit']}`{dirty}. Python {prov['python']} on {prov['platform']}.\n",
           "<details><summary>Packages and SHA-256 digests</summary>\n", packages, "", *hashes, "\n</details>\n",
           f"{n_convs} synthetic conversations, {len(out['requests'][first])} requests. k/n = rate [95 % cluster bootstrap by "
           f"conversation, {B} resamples, seed 0]; counts only below 12 units for bootstrap metrics. Wilson intervals (reference only, too "
           "narrow for correlated mentions) are in the JSON. Small set: it can show a problem, not prove its absence.\n",
           *[f"- {v[0]}: {k}" for k, v in CONFIGS.items()], "", *table(out)]
    d = p["M1 difference, paired cluster bootstrap"]
    md += [f"\nPrimary comparison, {first} vs {second} (outcome: {p['outcome']}): only the first {b}, only the second "
           f"{c}, exact McNemar p = {p['mcnemar_p']:.3g}; M1 difference first minus second, paired bootstrap "
           + (f"[{d[0]:+.1%}, {d[1]:+.1%}]" if d else "n/a") + "; false refusals "
           + " vs ".join(fmt(v) if v else "-" for v in p["false refusals (M6, not Blocked)"]) + "."]
    md += [f"\nSecondary, exploratory, p-values not corrected for the four tests: {SECONDARY[0]} vs {SECONDARY[1]}, paired "
           "per request: " + "; ".join(f"{k}: only first {v['only first']}, only second {v['only second']}, McNemar p = "
                                       f"{v['mcnemar_p']:.3g}" for k, v in sec.items()) + ". "
           "M3 and M5 over-classification overlap by definition. Every request wrongly kept local in M3 is "
           "also over-classified in M5, so their p-values are not independent."]
    md += ["\nRequest-level McNemar p-values above are nominal. Turns share a conversation.",
           "The comparison below counts each conversation once if any turn has the outcome. "
           "It assumes independent conversations. Secondary tests remain exploratory.\n",
           "| Outcome by conversation | Pairs | Only first | Only second | Both | Neither | Exact McNemar p |",
           "|---|---|---|---|---|---|---|"]
    for outcome, comparison in [("Primary leak", p), *sec.items()]:
        ct = comparison["by conversation"]
        md.append(f"| {outcome} | {ct['n']} | {ct['only first']} | {ct['only second']} | "
                  f"{ct['both']} | {ct['neither']} | {ct['mcnemar_p']:.3g} |")
    tri = {v: x for v, x in out["triage"].items() if x}
    if tri:
        def line(label, x, expected=False):
            def count(value):
                return f"{value:.2f}" if expected else str(value)

            def recall(value):
                if not value["n"]:
                    return "-"
                ratio = f"{count(value['k'])}/{value['n']:.0f}"
                lo, hi = value["wilson"]
                return ratio if expected else f"{ratio} [{lo:.1%}, {hi:.1%}]"

            l3, secret = recall(x["L3 recall"]), recall(x["Secret recall"])
            met = "yes" if x["constraint met"] else "no"
            return (f"| {label} | {l3} | {secret} | {count(x['too low'])} | {count(x['too high'])} | "
                    f"{count(x['cost (10 x too low + too high)'])} | {x['macro F1']:.2f} | {met} |")
        refs = ("reference, every request L3", "reference, levels at random in the true proportions")
        md += ["\n## Triage by configuration, per request\n",
               "L3 and Secret recall must both reach 95 %. Among eligible configurations, fewer requests classified "
               "too high is better. Macro F1 does not decide. The 95 % Wilson intervals can be too narrow because "
               "requests in a conversation are correlated. Random levels use expected counts without intervals.\n",
               "| Config | L3 recall (L3 or Blocked) | Secret recall | too low | too high | cost (10 x too low + too high) | macro F1 | constraint met |",
               "|---" * 8 + "|", *[line(CONFIGS[name][0], x) for name, x in tri.items()],
               *[line(ref, next(iter(tri.values()))[ref], ref == refs[1]) for ref in refs], ""]
        md += [f"Confusion, {CONFIGS[name][0]} (expected -> predicted counts): " + "; ".join(
            f"{e}: " + ", ".join(f"{p} {c}" for p, c in row.items()) for e, row in x["confusion (expected -> predicted)"].items())
            + ".\n" for name, x in tri.items()]
    for a in sorted({a for n in CONFIGS for a in out[n]["by author"]}):
        md += [f"\n## Author {a}\n", *table({n: out[n]["by author"][a] for n in CONFIGS})]
    return md


if __name__ == "__main__" and sys.argv[1:2] == ["selfcheck"]:
    # a value typed in lower case counts as leaked when it stays in clear, by its words or as a whole
    assert tokens("Dr. Noor El Amrani") == ["Noor", "Amrani"] and tokens("noor el amrani") == ["noor", "amrani"]
    assert tokens("nl91abna0417164300") == ["nl91abna0417164300"] and tokens("li") == ["li"] and tokens("Mme ") == []
    assert in_clear("noor el amrani", "voir noor demain") and not in_clear("noor el amrani", "voir [PERSON_1] demain")
    assert not in_clear("1", "[ID_1]") and not in_clear("PERSON", "[PERSON_1]")
    issued = {"[ID_1]": "123"}
    assert not in_clear("1", "ref_[ID_1]", issued) and in_clear("1", "1 and [ID_1]", issued)
    assert in_clear("1", "[ID_1]", {}) and in_clear("2", "[ID_2]", issued)
    assert in_clear("li", "pour li, merci") and not in_clear("li", "le lit est libre")
    assert tokens("noor van dam") == ["noor", "dam"] and tokens("van der") == ["van der"]
    assert tokens("sari at orbel dot local") == ["sari", "orbel", "local"]
    assert tokens("Marie dupont") == ["Marie"] and tokens("kerkstraat 123") == ["123"]
    assert not in_clear("firza van doren", "van [PERSON_1]") and in_clear("firza van doren", "voir firza")
    # case is ignored for identifiers and e-mails only: a name is judged as written, a common word is not a leak
    assert in_clear("be72123456890000", "BE72123456890000") and in_clear("Sari@Orbel.example", "sari@orbel.example")
    assert not in_clear("Will Aerts", "it will be sent to [PERSON_1]") and not in_clear("Van Doren", "brief van [PERSON_1]")
    assert in_clear("Will Aerts", "ask Will") and not in_clear("zorbitakey", "key=ZorbitaKey")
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
    first_conv = conv
    # A short annotated form can expand to the full name on restore. Only the surname survives
    # a partial re-mask, so checking the original first name would miss the leak.
    expect = dict(level="L2", complexity="C", route="eu")
    sample = dict(id="restore", author="test", turns=[
        dict(role="user", text="Analyse ⟦Alina Sorel|Alina Sorel|PERSON⟧."),
        dict(role="assistant", text="ref_⟦Alina|Alina Sorel|PERSON⟧", expect=expect),
        dict(role="user", text="Encore."), dict(role="assistant", text="Ok.", expect=expect)])
    full = lambda t: [(m.start(), m.end(), "PERSON") for m in re.finditer("Alina Sorel", t)]
    assert not run(sample, lambda t: 2, "v1", full, False)[1]["leak"]
    assert in_clear("Alina Sorel", "ref_Alina Sorel") and in_clear("Alina", "ref_Alina")
    # a place named like the person must not stand in for that person
    turn = parse({"id": "s3", "author": "P0", "turns": [{"role": "user", "text": "Bonjour"}, {"role": "assistant",
                   "text": "⟦Paris Martin|Paris Martin|PERSON⟧", "expect": {"level": "OPEN", "complexity": "S", "route": "local"}}]})
    city = "[LOCATION_1_0123456789abcdef]"
    assert simulated_answer(dict(turn["turns"][1], new=turn["new"]), {"Paris": city}, {city: "Paris"},
                            [{"surface": "Paris Martin"}]) == "Paris Martin"
    # Exercise a missed re-mask in isolation from the normal global replacement.
    from unittest.mock import patch
    original = mask_history
    def partial(history, detect, forms, *, salt):
        masked, mapping = original(history, detect, forms, salt=salt)
        if len(history) > 1:
            assert history[1] == "ref_Alina Sorel"
            masked[1] = f"ref_{next(iter(mapping))} Sorel"
        return masked, mapping
    with patch.dict(globals(), mask_history=partial):
        last = run(sample, lambda t: 2, "v1", full, False)[1]
        assert last["leak"] and last["mentions"][1]["clear"]
    assert "⟦Alina|" in sample["turns"][1]["text"]
    sample["turns"][1]["text"] = "Diagnosis: ⟦pneumonia|Alina Sorel|HEALTH⟧"
    last = run(sample, lambda t: 2, "v1", full, False)[1]
    assert last["leak"] and last["mentions"][1]["type"] == "HEALTH" and last["mentions"][1]["clear"]
    sample["turns"][1]["text"] = "Literal [PERSON_1]"
    assert run(sample, lambda t: 2, "v1", full, False)[0]["withheld"]
    sample["turns"][1]["text"] = "![note](https://example.org/?q=⟦Alina|Alina Sorel|PERSON⟧)"
    replies = run(sample, lambda t: 2, "v1", full, False)
    assert replies[0]["withheld"] and summary(replies, B=10)["withheld"] == 1
    assert len(replies[1]["mentions"]) == 1
    # identifier check: an identifier left in clear on an external route falls back to local (decided 04/11/2026)
    conv = {"id": "s2", "author": "P0", "turns": [
        {"role": "user", "text": "Analyse le dossier PAT-2024-0042 de ⟦Ana Kowal|Ana Kowal|PERSON⟧."},
        {"role": "assistant", "expect": {"level": "L2", "complexity": "C", "route": "eu"}, "text": "Ok."}]}
    assert run(conv, lambda t: 2, "v1", detect, True)[0]["route"] == "eu"      # v0.1 check: rules.py kinds only
    assert run(conv, lambda t: 2, "v1", detect, "ids")[0]["route"] == "local"  # ids check: local, not refused
    # Invented histories diverge: only unmasked v1 sees the echoed placeholder in the next request.
    from tempfile import TemporaryDirectory
    from unittest.mock import patch

    first_conv["turns"][-1]["expect"]["level"] = "L3"
    secret = {"id": "s3", "author": "P1", "turns": [
        {"role": "user", "text": "Compare ⟦zorbitakey|Key|SECRET⟧."},
        {"role": "assistant", "text": "OK", "expect": {"level": "Blocked", "complexity": "C", "route": "refused"}}]}
    convs = [first_conv, conv, secret]
    classify = lambda t: 4 if t.startswith("Ok [EMAIL_1]") else 2
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        fresh, old, alias = (root / f"conv_{name}.json" for name in ("fresh", "old", "alias"))
        fresh.write_text(json.dumps(convs))
        old.write_text(json.dumps([secret]))
        alias.write_bytes(old.read_bytes())
        spent = {old.name: hashlib.sha256(old.read_bytes()).hexdigest()}
        prov = provenance(fresh)
        assert prov["commit"] and prov["set sha256"] == hashlib.sha256(fresh.read_bytes()).hexdigest()
        hub = root / ".cache/hf/hub"
        sp = hub / "models--intfloat--multilingual-e5-small/snapshots" / E5 / "sentencepiece.bpe.model"
        sp.parent.mkdir(parents=True)
        emb = root / ".cache/emb_classifier.npy"
        with patch.dict(globals(), HERE=tmp, HUB=str(hub)):
            assert provenance(fresh)["sentencepiece.bpe.model sha256"] is None
            assert provenance(fresh)["multilingual-e5-small revision"] == E5 == sp.parent.name
            sp.write_bytes(b"vocab")
            emb.write_bytes(b"embeddings")
            hashes = provenance(fresh)
            for f in (sp, emb):
                assert hashes[f.name + " sha256"] == hashlib.sha256(f.read_bytes()).hexdigest()
            tag, folder = target(fresh, False, spent)
            for path, diag in ((fresh, True), (old, False), (alias, False)):
                try:
                    target(path, diag, spent)
                    assert False, (path, diag)
                except SystemExit as exc:
                    assert ("--diagnostic requires" if diag else "scored once") in str(exc)
            alias.write_text(json.dumps([secret], sort_keys=True, indent=2))
            try:
                target(alias, False, spent)
                assert False, "renamed and reformatted set"
            except SystemExit as exc:
                assert "Equivalent" in str(exc)
            alias.write_bytes(old.read_bytes())
            with patch("subprocess.check_output", side_effect=[b"v", b"", b"tag", b"v", fresh.read_bytes()]):
                assert verify_pick(fresh, fresh.read_bytes()) == ("pick-fresh", "v")
            for replies in ([b"v", b"dirty"], [b"v", b"", b"commit"], [b"v", b"", b"tag", b"x"],
                            [b"v", b"", b"tag", b"v", b"changed"]):
                with patch("subprocess.check_output", side_effect=replies):
                    try:
                        verify_pick(fresh, fresh.read_bytes())
                        assert False, "unverified pick"
                    except SystemExit:
                        pass
            assert target(alias, True, spent)[1].endswith("diagnostic")
            out, lines = score(convs, classify, {"v01": detect, "opt": detect}, 10, prov, diagnostic=True)
            plain = next(name for name, cfg in CONFIGS.items() if cfg[0] == "C")
            masked = PRIMARY[1]
            assert set(out["triage"]) == {n for n, cfg in CONFIGS.items() if cfg[1]}
            assert out["triage"][plain]["L3 recall"]["k"] == 1 and out["triage"][masked]["L3 recall"]["k"] == 0
            assert all(len(rs) == 4 for rs in out["requests"].values())
            assert out["requests"][masked][-1]["clear"] == [[0, "SECRET"]]
            assert out[masked][BLOCKED]["eu"] == 1 and out[masked][BY_TYPE + "SECRET"]["k"] == 1
            assert out[masked][MEAN] == 1 / 3 and out[masked][LEAKING]["k"] == 1
            md = "\n".join(lines)
            assert "| Primary leak | 3 |" in md and "nominal" in md
            assert "Diagnostic only" in md and "p-values are not independent" in md and "95 % Wilson" in md
            assert prov["set sha256"] in md and prov["commit"] in md and "emb_classifier.npy sha256" in md
            assert "| C | 1/1 [20.7%, 100.0%] | 0/1 [0.0%, 79.3%]" in md and "L3 or Blocked" in md
            assert "0.50/1" in md and report(json.loads(json.dumps(out)), len(convs), 10) == lines
            diagnostics = Path(folder) / "diagnostic"
            for _ in range(2):
                write_results(diagnostics, tag, out, lines)
            assert len(list(diagnostics.glob("*/eval_leak_fresh.json"))) == 2
            write_results(folder, tag, {"provenance": prov}, ["Demo"])
            assert target(fresh, True, spent)[1].endswith("diagnostic")
            fresh.write_text("[{}]")
            try:
                target(fresh, True, spent)
                assert False, "same name, different content"
            except SystemExit as exc:
                assert "differs" in str(exc)
            for suffix in ("json", "md"):
                try:
                    target(fresh, False, spent)
                    assert False, suffix
                except SystemExit:
                    pass
                try:
                    write_results(folder, tag, {}, [])
                    assert False, suffix
                except FileExistsError:
                    pass
                result = Path(folder) / f"eval_leak_fresh.{suffix}"
                assert result.read_text().strip() and "zorbitakey" not in result.read_text()
                result.unlink()
    print("eval_leak self-check ok")
    sys.exit()


if __name__ == "__main__" and sys.argv[1:2] == ["dryrun"]:
    # Before a pick: the whole set through every config with a fake detector and a fake triage, no model and no figure.
    # Any case the eval does not handle raises here instead of during the single scored run.
    SET = os.path.join(HERE, sys.argv[2])
    convs = json.loads(Path(SET).read_bytes())
    prov = provenance(SET)
    fake = lambda t: [(m.start(), m.end(), "PERSON") for m in re.finditer(r"\b[A-ZÀ-Ý]\w+(?: [A-ZÀ-Ý]\w+)+", t)]
    for level in (0, 2, 3, 4):  # every route: cloud, eu, local, refused
        out, md = score(convs, lambda t: level, {"v01": fake, "opt": fake}, 20, prov)
        json.dumps(out)  # the results must serialise
    print("dryrun ok, no figure produced")
    sys.exit()

if __name__ == "__main__":
    from check import SPENT_CONV
    DIAG = "--diagnostic" in sys.argv[1:]
    SET = os.path.join(HERE, [a for a in sys.argv[1:] if a != "--diagnostic"][0])
    raw = Path(SET).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    TAG, OUT = target(SET, DIAG, SPENT_CONV, raw)
    convs = json.loads(raw)
    if not DIAG:
        from harness import validate_candidate
        pick = verify_pick(SET, raw)
        errors = validate_candidate(SET, convs)
        if errors:
            sys.exit("\n".join(errors))
    from classifier import build as build_classifier
    from presidio_setup import build as build_presidio
    det = {"v01": build_presidio(multilang=False, niss=False), "opt": build_presidio(multilang=True, niss=True)}
    classify = build_classifier()
    prov = provenance(SET, digest)
    prov["canonical set sha256"] = canonical_digest(raw)
    if not DIAG:
        prov["pick"] = pick[0]
    out, md = score(convs, classify, det, 10000, prov, DIAG)
    if not DIAG and (verify_pick(SET, raw) != pick or prov["commit"] != pick[1] or prov["uncommitted changes"]):
        sys.exit("Pick changed during scoring.")
    write_results(OUT, TAG, out, md)
    print("\n".join(md))
