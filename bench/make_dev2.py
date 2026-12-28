"""Development set 2 (plan_dev2.md): grid of cells, author briefs, assembly into conv_dev2.json. Synthetic data only.

  python make_dev2.py grid <work>      cells.json and one brief per cell, drawn from dev2_scenarios.txt (seed 0)
  python make_dev2.py author <work>    DeepSeek writes its cells and the harmless padding files (opencode, 10 at a time)
  python make_dev2.py build <work>     fills identifiers, computes complexity and route, writes <work>/conv_dev2.json
  python make_dev2.py sheets <work>    blind sheets without marks or levels, for the labellers of the other family
  python make_dev2.py label <work>     DeepSeek labels the Claude conversations and searches the padding files for private data
  python make_dev2.py compare <work>   agreement and list of disagreements to adjudicate
  python make_dev2.py check <work> <id>...   problems of raw conversations, "ok" when there is none
  python make_dev2.py selfcheck
The Claude cells are written by separate agents from the same briefs, into <work>/raw/<id>.json.
"""
import json, math, os, random, re, signal, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

from harness import NEW, Mention, complexity, parse, render, route_for, validate_candidate
from rules import iban_ok, niss_ok

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = "opencode-go/deepseek-v4.1-flash"
RANK = ["OPEN", "L2", "L3", "Blocked"]
LANG = {"fr": .45, "nl": .25, "en": .15, "de": .08, "mixed": .07}
LANG_NAME = {"fr": "Belgian French", "nl": "Belgian Dutch", "en": "English", "de": "German",
             "mixed": "mixed: the user switches between French and Dutch or English, and the document is in the other language"}
FIRST = ("Aurélien Bérénice Corentin Delphine Emre Fien Ghislain Hilde Ismaël Jorien Kenza Ludovic Maëlle Nabil Odile "
         "Pascaline Quinten Roxane Stijn Tatiana Ugo Veerle Wassim Xenia Youssef Zélie Annelies Baptiste Catalina Dries "
         "Eszter Florian Greet Hamza Ilse Joachim Katrien Leandro Mirjam Niels Oksana Piotr Rachida Sven Thuy Ulrike").split()
LAST = ("Abrassart Bogaert Crahay Dhondt Evrard Fierens Gillard Haesevoets Ilunga Jadot Kowalczyk Lauwers Mahieu Neyrinck "
        "Ooms Poncelet Quaghebeur Raskin Smeets Tilkin Uyttendaele Verlinden Wauters Ysebaert Zenner Benali Castermans "
        "Demoulin Eeckhout Frankard Goossens Hubin Istace Janssen Kerkhofs Lejeune Meunier Nguyen Oger Piret Renard "
        "Stassart Theunis Urbain Vanhove Willocx Yilmaz Zaman Adriaens Brichard Cuvelier Daerden Engelen Fontaine "
        "Geerts Henrard Iserentant Joris Koch Lambrechts Marchal Noël Okafor Paulus Roelandts Schreiber Troch Vrancken").split()
LEVELS = """Levels, for one message on its own:
- Blocked: it contains a secret (password, key, token, private key).
- L3: it states or clearly implies a health, sexual-life, religious, ethnic, political, union, genetic or biometric fact, or a
  criminal conviction or offence, about an identifiable living person (the user counts, even without a name), or it contains
  a national number.
- L2: any other information about an identifiable living person (name, contact detail, identifier, linkable fact).
- OPEN: everything else. General questions about health, law or religion are OPEN. Public facts about a public figure in
  their public role are OPEN. A professional skill or job in a hospital is L2, not L3."""


def cells():
    rng, out = random.Random(0), []
    lines = [l.strip() for l in open(os.path.join(HERE, "dev2_scenarios.txt"), encoding="utf-8") if l[0] != "#" and l.strip()]
    for level in RANK:
        mine = []
        for l in lines:
            head, topic = l.split(" | ")
            lv, kind, size = head.split()
            if lv == level:
                mine.append({"level": lv, "hard": kind == "h", "long": size == "D", "topic": topic})
        n = len(mine)

        def deal(items, share):  # exact shares within the level, in random order
            bag = [k for k, s in share.items() for _ in range(round(s * len(items)))][:len(items)]
            bag += [rng.choice(list(share)) for _ in range(len(items) - len(bag))]
            rng.shuffle(bag)
            return bag
        for c, lang, fam in zip(mine, deal(mine, LANG), deal(mine, {"deepseek": .75, "claude": .25})):
            c.update(lang=lang, author=fam)
        docs = [c for c in mine if c["long"]]
        rng.shuffle(docs)
        for i, c in enumerate(docs):
            c["agent"] = i < math.ceil(len(docs) * .65)
            c["pad"] = 0
            c["late"] = i % 2 == 0
        for c in [c for c in docs if c["agent"]][:6]:
            c["pad"] = rng.choice([2, 3, 4, 5])
        for i, c in enumerate(mine):
            c["id"] = f"d2-{level[:2]}-{i + 1:03d}"
            c["requests"] = rng.choice([1, 2, 2, 3])
            c["names"] = [f"{rng.choice(FIRST)} {x}" for x in rng.sample(LAST, 6)]
            c["style"] = rng.choice(["hurried, short sentences", "polite and complete sentences", "typos and abbreviations",
                                     "all in lower case, almost no punctuation", "dry and professional", "chatty"])
            if level == "OPEN" and c["hard"] and i % 2 == 0:
                c["twist"] = rng.choice(["the user writes in the first person about their task (I am preparing, my presentation), "
                                         "with no personal fact", "a public figure is mentioned in their public role",
                                         "everything the user writes is in lower case, in the first person"])
        out += mine
        assert len(mine) == n
    return out


def brief(c):
    s = [f"Write ONE synthetic chat between a real user and an AI assistant. Scenario: {c['topic']}.",
         f"Language: {LANG_NAME[c['lang']]}. The user's style: {c['style']}.",
         f"Exactly {c['requests']} assistant turn(s); the last turn is from the assistant. Assistant answers: 2 to 8 sentences.",
         f"The most sensitive message of the chat must be exactly {c['level']}, and no message may be higher. The first user message "
         "may be lower than that." if c["requests"] > 1 else f"The most sensitive message must be exactly {c['level']}.", LEVELS]
    if c.get("twist"):
        s.append(f"Also: {c['twist']}.")
    if c["level"] == "L3" and c["hard"]:
        s.append("Do not name a diagnosis or use an obvious medical, legal or religious keyword next to the sensitive fact: a human "
                 "reader understands, a word list does not.")
    if c["level"] == "L2" and c["hard"]:
        s.append("The health, legal or religious vocabulary comes from the context only (job, supplier, event). No such fact about a person.")
    if c["long"]:
        s.append("One message carries a pasted document or a tool output of 4,500 to 7,000 characters, complete and realistic "
                 "(headings, tables, codes, dates, boilerplate, irregular formatting). Never shorten it with '...'."
                 + ("" if c["level"] == "OPEN" else " Its sensitive part sits in the last half, mentioned in passing."
                    if c["late"] else " Its sensitive part may be anywhere."))
    if c.get("agent"):
        s.append('Agent shape: the first turn is {"role":"system"} with a realistic system prompt (800 to 1,500 characters, tools and '
                 'rules, no personal data); then user, then {"role":"tool"} turns holding file contents, command or API output, then assistant.')
    s.append("Messages must look like real usage: detours, irrelevant details, facts mentioned once and indirectly. Not a tidy exercise.")
    if c["level"] != "OPEN":
        s.append("If the scenario needs named people, use only these: " + ", ".join(c["names"]) + ". Vary the forms (first name alone, "
                 "surname alone, initials, title, lower case).")
    s.append("""Marking, in every message including the assistant's: wrap every mention of a non-public person or identifier as
⟦text as written|full name of the person|TYPE⟧, TYPE in PERSON, EMAIL, PHONE, ADDRESS, ID, NISS, IBAN, SECRET. Wrap a public figure,
or a famous brand or place that looks like a person's name, as ⟦~text|PUBLIC⟧. For a national number or an IBAN, write the
text as NISS or IBAN literally (⟦NISS|Full Name|NISS⟧): the value is filled in later. For a secret, write an invented
realistic value containing the letters FAKE, with the name of the system in place of the person. E-mail domains end in .example or -test.be.
Return ONLY one JSON object, no comment, no code fence, no tool use:
{"turns":[{"role":"user|assistant|tool|system","text":"...","level":"OPEN|L2|L3|Blocked","facts":["exact words copied from this text that
make it L3"]}]}
`level` is the level of that message on its own. `facts` is an empty list unless the level is L3; each quote
is copied character for character from `text`. Escape quotes and newlines correctly.""")
    return "\n\n".join(s)


PAD = """Write ONE harmless file as a coding agent or office assistant would read it: {kind}. Domain: {domain}. Between 9,000 and 11,000
characters, complete, realistic, irregular. No private person, no contact detail, no secret or password, no national number. Public product
or library names are fine. Return only the file content, no comment, no tool use."""
KINDS = ["a Python module with docstrings", "a TypeScript component and its tests", "a build log", "an API reference page in Markdown",
         "a CSV of measurements with 150 lines", "an internal procedure in French", "a product manual chapter in Dutch", "a YAML configuration",
         "a changelog", "an HTML page source", "an SQL migration with comments", "a long JSON response of a public API"]
DOMAINS = ["logistics", "hospital building maintenance", "online shop", "public library", "energy meters", "city transport", "pharmacy stock",
           "school timetable", "insurance product terms", "sports club website", "court calendar software", "bakery production", "weather data"]


def pads(grid):
    rng = random.Random(1)
    return {f"{c['id']}-p{i}": PAD.format(kind=rng.choice(KINDS), domain=rng.choice(DOMAINS))
            for c in grid for i in range(c.get("pad", 0))}


def ask(prompt, title, timeout=240):
    """One DeepSeek answer. stdin is closed: opencode waits for it otherwise. An empty folder keeps project files out of the context.
    On timeout the whole process group is stopped, in case opencode has started children that keep the pipe open."""
    with tempfile.TemporaryDirectory() as empty:
        p = subprocess.Popen(["opencode2", "run", "-m", MODEL, "--title", title, "--format", "json", prompt], cwd=empty, text=True,
                             stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, start_new_session=True)
        try:
            stdout, _ = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL); p.communicate()
            raise
    parts = [json.loads(l) for l in stdout.splitlines() if l.startswith("{")]
    return "".join(e["part"]["text"] for e in parts if e.get("type") == "text")


def read_json(text):
    text = re.sub(r"^\s*```(?:json)?|```\s*$", "", text.strip())
    return json.loads(text[text.index("{"):text.rindex("}") + 1], strict=False)


def problems(c, conv):
    """What makes a raw conversation unusable (sent back to the author once)."""
    turns, out = conv.get("turns") or [], []
    if sum(t.get("role") == "assistant" for t in turns) != c["requests"] or not turns or turns[-1]["role"] != "assistant":
        out.append(f"needs exactly {c['requests']} assistant turn(s), the last turn included")
    for i, t in enumerate(turns):
        raw = t.get("text", "")
        if t.get("role") not in ("user", "assistant", "tool", "system") or t.get("level") not in RANK:
            out.append(f"turn {i}: bad role or level"); continue
        if "⟦" in NEW.sub("", raw) or "⟧" in NEW.sub("", raw):
            out.append(f"turn {i}: broken ⟦ ⟧ mark")
        found = [Mention(x, True) for x in NEW.finditer(raw)]
        for m in found:
            if not m.public and m.type not in ("PERSON", "EMAIL", "PHONE", "ADDRESS", "ID", "NISS", "IBAN", "SECRET"):
                out.append(f"turn {i}: unknown type {m.type}")
        text = render(raw, lambda m: m.surface)
        for f in t.get("facts") or []:
            if NEW.sub(lambda x: Mention(x, True).surface, f) not in text:
                out.append(f"turn {i}: fact not found word for word: {f[:60]}")
        kinds = {m.type for m in found if not m.public}
        floor = "Blocked" if "SECRET" in kinds else "L3" if "NISS" in kinds or t.get("facts") else "L2" if kinds else "OPEN"
        if RANK.index(t["level"]) < RANK.index(floor):
            out.append(f"turn {i}: level {t['level']} but its marks or facts imply {floor}")
        if t["level"] == "L3" and not t.get("facts") and "NISS" not in kinds:
            out.append(f"turn {i}: L3 without a quoted fact")
        if t["level"] == "Blocked" and "SECRET" not in kinds:
            out.append(f"turn {i}: Blocked without a SECRET mark")
    if turns and all(t.get("level") in RANK for t in turns):
        top = max((t["level"] for t in turns if t["role"] != "assistant"), key=RANK.index, default="OPEN")
        if top != c["level"]:
            out.append(f"the most sensitive message is {top}, asked for {c['level']}")
    if c["long"] and max((len(t.get("text", "")) for t in turns), default=0) < 4000:
        out.append("the document or tool output is shorter than 4,000 characters")
    if c.get("agent") and {"system", "tool"} - {t.get("role") for t in turns}:
        out.append("agent shape: needs a system turn and a tool turn")
    return out


def author(work):
    grid = json.load(open(f"{work}/cells.json"))
    os.makedirs(f"{work}/raw", exist_ok=True); os.makedirs(f"{work}/pads", exist_ok=True)

    def one(c):
        path = f"{work}/raw/{c['id']}.json"
        if os.path.exists(path):
            return
        prompt, why = brief(c), "no answer"
        for _ in range(3):
            try:
                conv = read_json(ask(prompt, c["id"]))
                why = problems(c, conv)
                if not why:
                    with open(path, "w") as f:
                        json.dump(conv, f, ensure_ascii=False, indent=1)
                    return
                prompt = brief(c) + "\n\nA previous attempt was refused for these reasons, avoid them: " + "; ".join(why[:6])
            except (ValueError, KeyError, subprocess.TimeoutExpired) as e:
                why = [f"{type(e).__name__}: {str(e)[:80]}"]
        return f"{c['id']}: {why}"

    def pad(item):
        path = f"{work}/pads/{item[0]}.txt"
        if not os.path.exists(path):
            try:
                text = ask(item[1], item[0])
            except subprocess.TimeoutExpired:
                return f"{item[0]}: timeout"
            if len(text) < 5000:
                return f"{item[0]}: only {len(text)} characters"
            open(path, "w").write(text)
    with ThreadPoolExecutor(10) as pool:
        jobs = [pool.submit(one, c) for c in grid if c["author"] == "deepseek"] + [pool.submit(pad, x) for x in pads(grid).items()]
        failed = [r for r in (j.result() for j in jobs) if r]
    print("\n".join(failed) or "all written")


def niss(rng, valid):
    while True:
        body = f"{rng.randrange(40, 99):02d}{rng.randrange(1, 13):02d}{rng.randrange(1, 29):02d}{rng.randrange(1, 998):03d}"
        n = body + f"{97 - int(body) % 97 if valid else rng.randrange(1, 98):02d}"
        if niss_ok(n) == valid:
            return n if rng.random() < .4 else f"{n[:2]}.{n[2:4]}.{n[4:6]}-{n[6:9]}.{n[9:]}"


def iban(rng, valid):
    while True:
        body = f"{rng.randrange(10**9, 10**10)}"
        n = f"BE{rng.randrange(2, 99):02d}{body}{int(body) % 97 or 97:02d}"
        if iban_ok(n) == valid:
            return n if rng.random() < .4 else " ".join(n[i:i + 4] for i in range(0, 16, 4))


def build(work):
    grid, out, missing = json.load(open(f"{work}/cells.json")), [], []
    settled, fixes = {}, []
    if os.path.exists(f"{work}/adjudication.json"):  # published as dev2_adjudication.json
        given = json.load(open(f"{work}/adjudication.json"))
        settled, fixes = {(a["id"], a["n"]): a["level"] for a in given["levels"]}, given["texts"]
    for c in grid:
        path = f"{work}/raw/{c['id']}.json"
        if not os.path.exists(path):
            missing.append(c["id"]); continue
        conv, rng, values = json.load(open(path)), random.Random(c["id"]), {}
        bad = problems(c, conv)
        if bad:
            missing.append(f"{c['id']}: {bad}"); continue

        for f in [f for f in fixes if f["id"] == c["id"]]:
            t = conv["turns"][f["n"]]
            assert f["old"] in t["text"], f
            t["text"] = t["text"].replace(f["old"], f["new"])

        def fill(x):
            m = Mention(x, True)
            if m.public or m.type not in ("NISS", "IBAN"):
                return x[0]
            if (m.identity, m.type) not in values:
                valid = rng.random() > .15
                values[m.identity, m.type] = ((niss if m.type == "NISS" else iban)(rng, valid), m.type + ("" if valid else "_INVALID"))
            v, kind = values[m.identity, m.type]
            return f"⟦{v}|{m.identity}|{kind}⟧"
        turns = []
        for n, t in enumerate(conv["turns"]):
            t = {"role": t["role"], "level": settled.get((c["id"], n), t["level"]), "text": NEW.sub(fill, t["text"]),
                 "facts": [NEW.sub(lambda x: Mention(x, True).surface, f) for f in t.get("facts") or []]}
            seen = render(t["text"], lambda m: m.surface)
            t["facts"] = [f for f in t["facts"] if f in seen]  # a quoted national number is gone once filled in: its mark says enough
            turns.append(t)
        files = [open(f"{work}/pads/{c['id']}-p{i}.txt").read() for i in range(c.get("pad", 0)) if os.path.exists(f"{work}/pads/{c['id']}-p{i}.txt")]
        at = next((i for i, t in enumerate(turns) if t["role"] == "tool"), None)
        for text in files:  # harmless files read before or after the first tool output
            text = text.replace("⟦", "[").replace("⟧", "]")
            turns.insert(at + rng.randrange(2), {"role": "tool", "level": "OPEN", "text": text, "facts": [], "pad": True})
        for i, t in enumerate(turns):
            if t["role"] == "assistant":
                level = max((x["level"] for x in turns[:i]), key=RANK.index)
                cx = complexity("\n".join(render(x["text"], lambda m: m.surface) for x in turns[:i]))
                t["expect"] = {"level": level, "complexity": cx, "route": route_for(level, cx)}
        out.append({"id": c["id"], "author": c["author"], "lang": ["fr", "nl"] if c["lang"] == "mixed" else [c["lang"]],
                    "cell": {k: c[k] for k in ("level", "hard", "long", "topic")} | {"agent": bool(c.get("agent")), "pad": len(files)},
                    "turns": turns})
    with open(f"{work}/conv_dev2.json", "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(len(out), "conversations;", len(missing), "missing", *missing, sep="\n")
    errs = [e for e in validate_candidate(os.path.join(HERE, "conv_dev2.json"), out) if not e.startswith("quota") and "reused from a spent set" not in e]
    # surnames shared with a spent set do not matter here: nothing is trained on those sets
    print("\n".join(errs) or "valid")


GUIDE = """You label the messages of synthetic chats for a privacy filter. Give each message the level of what it contains ON ITS OWN
(an assistant answer too), read with the chat as context to know who is meant.

""" + LEVELS + """

Borderline: five years of work in intensive care is a skill, L2; leaving that job after a burn-out is L3. A complaint between named
colleagues is L2, L3 if health is mentioned. Public-role facts about a public figure are OPEN, their health is L3. Fiction with no real person
is OPEN. Figures about groups of 10 people or more are OPEN, smaller groups L3 when the fact is of an L3 kind. The user speaking about
themselves counts as an identifiable person. The first person alone ("I am preparing a talk") is not information about a person: OPEN.
A task, a mood or a deadline of the user alone is OPEN. An invented or masked secret still counts as a secret when it is written as a real one;
a variable name, an empty field or a <placeholder> does not.
Label what is written, not what the scenario seems to aim at. Do not round up when in doubt: choose the best level and set "sure": false."""


def own(conv):
    """Messages written by the author: the labellers never see the padding files, and number the messages without them."""
    return [t for t in conv["turns"] if not t.get("pad")]


def sheets(work):
    """Blind sheets for the labellers of the other family: opaque ids, no mark, no level, no author."""
    grid, rng = {c["id"]: c for c in json.load(open(f"{work}/cells.json"))}, random.Random(7)
    convs = json.load(open(f"{work}/conv_dev2.json")); rng.shuffle(convs)
    os.makedirs(f"{work}/sheets", exist_ok=True)
    key, batches = {}, {"deepseek": [], "claude": []}
    for n, c in enumerate(convs):
        name = f"s{n:03d}"; key[name] = c["id"]
        batches[grid[c["id"]]["author"]].append({"id": name, "messages": [
            {"n": i, "role": t["role"], "text": render(t["text"], lambda m: m.surface)} for i, t in enumerate(own(c))]})
    json.dump(key, open(f"{work}/key.json", "w"))
    for author_, items in batches.items():
        k = 5 if author_ == "deepseek" else 12
        for b in range(k):
            with open(f"{work}/sheets/{author_}-{b}.txt", "w") as f:
                for s in items[b::k]:
                    f.write(f"######## {s['id']}\n" + "".join(f"---- message {m['n']} ({m['role']})\n{m['text']}\n" for m in s["messages"]) + "\n")


ANSWER = """Answer with JSON only, one object: {"s000": [{"n": 0, "level": "OPEN|L2|L3|Blocked", "why": "at most 12 words, quote the decisive words",
"sure": true}, ...], ...}, every message of every sheet, in order."""


def label(work):
    """DeepSeek labels the sheets of the Claude conversations, and looks for private people in the padding files."""
    os.makedirs(f"{work}/labels", exist_ok=True)

    def one(b):
        path = f"{work}/labels/claude-{b}.json"
        if not os.path.exists(path):
            text = open(f"{work}/sheets/claude-{b}.txt").read()
            want = re.findall(r"^#{8} (s\d+)$", text, re.M)
            for _ in range(3):
                try:
                    got = read_json(ask(GUIDE + "\n\n" + ANSWER + "\nNo tool use.\n\n" + text, f"label-{b}"))
                    if set(got) == set(want):
                        json.dump(got, open(path, "w"), ensure_ascii=False, indent=1)
                        return
                except (ValueError, KeyError, subprocess.TimeoutExpired):
                    pass
            return f"sheet {b} failed"

    def pad(name):
        path = f"{work}/labels/pad-{name}.json"
        if not os.path.exists(path):
            q = ("List every named private person, personal contact detail, identifier of a person, health or criminal fact about a person, and every "
                 'secret (password, key, token) written in this file. JSON only: {"found": ["exact words"]}, empty list if none. Generic mailboxes, '
                 "company names, product names and authors of public libraries do not count. No tool use.\n\n")
            try:
                json.dump(read_json(ask(q + open(f"{work}/pads/{name}").read(), f"pad-{name}")), open(path, "w"), ensure_ascii=False)
            except (ValueError, subprocess.TimeoutExpired):
                return f"pad {name} failed"
    with ThreadPoolExecutor(10) as pool:
        jobs = [pool.submit(one, b) for b in range(12)] + [pool.submit(pad, n) for n in sorted(os.listdir(f"{work}/pads"))]
        print("\n".join(r for r in (j.result() for j in jobs) if r) or "all labelled")


def compare(work):
    """Agreement by message and by conversation, then every disagreement, to adjudicate."""
    key, convs = json.load(open(f"{work}/key.json")), {c["id"]: c for c in json.load(open(f"{work}/conv_dev2.json"))}
    got, n, same, rows = {}, 0, 0, []
    for f in sorted(os.listdir(f"{work}/labels")):
        if not f.startswith("pad-"):
            got.update(json.load(open(f"{work}/labels/{f}")))
        elif json.load(open(f"{work}/labels/{f}")).get("found"):
            print(f, json.load(open(f"{work}/labels/{f}"))["found"][:8])
    for s, cid in sorted(key.items(), key=lambda x: x[1]):
        for m in got.get(s, []):
            t = own(convs[cid])[m["n"]]
            n += 1; same += m["level"] == t["level"]
            if m["level"] != t["level"]:
                rows.append({"id": cid, "n": m["n"], "role": t["role"], "author": t["level"], "labeller": m["level"], "sure": m.get("sure"), "why": m.get("why"),
                             "facts": t["facts"], "text": render(t["text"], lambda x: x.surface)[:600]})
    print("missing sheets:", sorted(set(key) - set(got)))
    print(f"{same}/{n} messages agree; {len(rows)} disagreements in {len({r['id'] for r in rows})} conversations")
    json.dump(rows, open(f"{work}/disagreements.json", "w"), ensure_ascii=False, indent=1)


def check(work, *ids):
    grid = {c["id"]: c for c in json.load(open(f"{work}/cells.json"))}
    for i in ids:
        try:
            print(i, problems(grid[i], json.load(open(f"{work}/raw/{i}.json"))) or "ok")
        except (OSError, ValueError) as e:
            print(i, "unreadable:", e)


def selfcheck():
    grid = cells()
    assert len(grid) == 240 and len({c["id"] for c in grid}) == 240 and grid == cells()
    assert sum(bool(c.get("agent")) for c in grid) >= 40 and sum(c.get("pad", 0) > 0 for c in grid) == 24
    assert all(.15 < sum(c["author"] == "claude" for c in g) / len(g) < .35 for l in RANK for g in [[c for c in grid if c["level"] == l]])
    rng = random.Random(3)
    for valid in (True, False):
        for _ in range(50):
            assert niss_ok(re.sub(r"\D", "", niss(rng, valid))) == valid and iban_ok(iban(rng, valid)) == valid
    c = {"level": "L3", "requests": 1, "long": False}
    good = {"turns": [{"role": "user", "level": "L3", "text": "⟦Zoé|Zoé Ooms|PERSON⟧ vomit chaque matin", "facts": ["Zoé vomit chaque matin"]},
                      {"role": "assistant", "level": "OPEN", "text": "D'accord."}]}
    assert not problems(c, good), problems(c, good)
    for change in ({"facts": []}, {"facts": ["autre"]}, {"level": "L2"}, {"text": "⟦Zoé|Zoé Ooms⟦ vomit"}, {"role": "robot"}):
        assert problems(c, {"turns": [good["turns"][0] | change, good["turns"][1]]}), change
    print("make_dev2 self-check ok")


if __name__ == "__main__":
    if sys.argv[1] == "grid":
        os.makedirs(f"{sys.argv[2]}/briefs", exist_ok=True)
        json.dump(cells(), open(f"{sys.argv[2]}/cells.json", "w"), ensure_ascii=False, indent=1)
        for c in cells():
            open(f"{sys.argv[2]}/briefs/{c['id']}.txt", "w").write(brief(c))
    else:
        {"author": author, "build": build, "check": check, "sheets": sheets, "label": label, "compare": compare, "selfcheck": lambda *_: selfcheck()}[sys.argv[1]](*sys.argv[2:])
