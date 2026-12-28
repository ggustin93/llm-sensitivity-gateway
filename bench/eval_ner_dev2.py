"""PERSON masking on development set 2: the current detector against GLiNER2, alone and together (plan_dev2.md, question 3).

  <gliner venv>/python eval_ner_dev2.py detect <conv.json> <spans.json>   needs `gliner2[local]`, kept out of the bench lock
  .venv/bin/python eval_ner_dev2.py score <conv.json> <spans.json>
Every message goes through mapping.mask_history, as in the gateway: a name found once is masked everywhere in what is sent. A mention is
judged on the first request that sends it, without the messages that come later. "In clear" is judged on the whole message: one
occurrence left in clear counts for every mention of that name in the message.
The padding files are read too, for false alarms. Development figures, never quoted as a result.
"""
import hashlib, json, os, re, sys, time

MODEL, REVISION = "fastino/GLiNER2-Guardrails-PII-Multi", "aad696b2f681"
CUTS = (0.5, 0.9)


def texts(path):
    from harness import parse
    return {hashlib.sha256(t["text"].encode()).hexdigest(): t["text"] for c in json.load(open(path)) for t in parse(c)["turns"]}


def detect(path, out):
    from gliner2 import GLiNER2
    model, found, took = GLiNER2.from_pretrained(MODEL, revision=REVISION), {}, []
    if os.path.exists(out):  # only the texts that changed
        old = json.load(open(out)); found, took = old["spans"], old["took"]
        assert (old["model"], old["revision"]) == (MODEL, REVISION), "spans of another model"
    for k, text in texts(path).items():
        if k in found:
            continue
        start = time.time()
        r = model.extract_entities_long(text, ["person"], chunk_size=300, chunk_overlap=40, threshold=min(CUTS), include_spans=True, include_confidence=True)
        found[k] = [(e["start"], e["end"], e["confidence"]) for e in r["entities"].get("person", [])]
        took.append((len(text), time.time() - start))
    json.dump({"model": MODEL, "revision": REVISION, "spans": found, "took": took}, open(out, "w"))


def named(surface, identity):
    """The mention holds a part of the name. "My father" points to a person, but no name detector is meant to find it."""
    words = lambda t: re.findall(r"[^\W\d_]{2,}", t.lower())
    return any(a == b or len(a) >= 3 and b.startswith(a) for a in words(surface) for b in words(identity))  # "Flo" for Florian


def score(path, spans):
    from eval_leak import in_clear
    from harness import parse
    from mapping import mask_history
    from presidio_setup import build
    data = json.load(open(spans))
    now = build(multilang=True, niss=True, ids=True)

    def gliner(text, cut):
        return [(a, b, "PERSON") for a, b, p in data["spans"][hashlib.sha256(text.encode()).hexdigest()] if p >= cut]

    arms = {"current (spaCy through Presidio)": now}
    for cut in CUTS:
        arms[f"GLiNER2 at {cut} for names, the rest unchanged"] = lambda t, c=cut: [d for d in now(t) if d[2] != "PERSON"] + gliner(t, c)
        arms[f"both, GLiNER2 at {cut}"] = lambda t, c=cut: now(t) + gliner(t, c)
    raw = json.load(open(path))
    langs = {c["id"]: "+".join(c["lang"]) for c in raw}
    print("| Detector | PERSON mentions masked at the first request that sends them | People with a mention in clear | By language | "
          "Same, whole conversation read at once | Look-alikes masked | Names masked in messages without any mark, per 10,000 characters |\n|---|---|---|---|---|---|---|")
    for name, find in arms.items():
        hit, whole, pub, by, people, bare, chars, extra = [0, 0], [0, 0], [0, 0], {}, set(), set(), 0, 0
        for c in map(parse, raw):
            texts_, first = [t["text"] for t in c["turns"]], {}
            ends = [i for i, t in enumerate(c["turns"]) if t["role"] == "assistant" and i] + [len(texts_)]
            views = {e: mask_history(texts_[:e], find, salt="0" * 16) for e in ends}  # what each request sends, then the whole conversation
            for m in c["mentions"]:
                end = next(e for e in ends if e > m["turn"])
                last = m["turn"] >= ends[-2] if len(ends) > 1 else True  # in the last answer: no request sends it
                clear, clear_all = (in_clear(m["surface"], v[0][m["turn"]], v[1]) for v in (views[end], views[len(texts_)]))
                if m["public"]:
                    pub[0] += not clear; pub[1] += 1
                elif m["type"] == "PERSON" and named(m["surface"], m["identity"]):
                    whole[0] += not clear_all; whole[1] += 1
                    if last:
                        continue
                    who = (c["id"], m["identity"]); people.add(who)
                    hit[0] += not clear; hit[1] += 1
                    n = by.setdefault(langs[c["id"]], [0, 0]); n[0] += not clear; n[1] += 1
                    if clear:
                        bare.add(who)
            marked = {m["turn"] for m in c["mentions"]}
            for i, text in enumerate(views[len(texts_)][0]):
                if i not in marked:
                    chars += len(texts_[i]); extra += text.count("[PERSON_")
        pct = lambda v: f"{v[0]}/{v[1]} = {v[0] / v[1]:.1%}"
        print(f"| {name} | {pct(hit)} | {len(bare)}/{len(people)} | " + ", ".join(f"{l} {x / y:.0%}" for l, (x, y) in sorted(by.items()))
              + f" | {pct(whole)} | {pub[0]}/{pub[1]} | {extra / max(chars, 1) * 1e4:.2f} |", flush=True)
    n, s = sum(a for a, _ in data["took"]), sum(b for _, b in data["took"])
    print(f"\nGLiNER2 on this machine: {n} characters in {s:.0f} s, {s / n * 1000 * 1000:.0f} ms per 1,000 characters")


if __name__ == "__main__":
    assert named("M. Ooms", "Zoé Ooms") and named("zoé", "Zoé Ooms") and named("Flo", "Florian Ooms") and not named("Mon père", "Piotr Noël")
    {"detect": detect, "score": score}[sys.argv[1]](*sys.argv[2:])
