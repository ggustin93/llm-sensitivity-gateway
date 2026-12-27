"""Rebuild the mapping per call. Keep only the random salt across a conversation.

detect(text) -> [(start, end, entity_type)] is injected (Presidio in the gateway, a fake in the self-check).
Usage: .venv/bin/python mapping.py   (self-check, run by check.py)
"""
import html
import re
import secrets
import unicodedata

EDGE = " \t\n'’\".,;:!?()"  # NER spans sometimes swallow these; one value must give one placeholder


def fold(text):
    """Comparison form (NFC, case-folded, single spaces, no invisible character) and, per character, its source range."""
    out, where, i = [], [], 0
    while i < len(text):
        j = i + 1
        while j < len(text) and unicodedata.combining(text[j]):
            j += 1
        cluster = text[i:j]
        if cluster.isspace():
            piece = " " if out and out[-1] != " " else ""
            if not piece and out:
                where[-1] = where[-1][0], j
        elif unicodedata.category(text[i]) == "Cf":  # soft hyphen, zero-width space
            piece = ""
        else:
            piece = unicodedata.normalize("NFC", unicodedata.normalize("NFC", cluster).casefold())
            piece = piece.replace("i\u0307", "i")  # Turkish capital I with a dot
        out.extend(piece)
        where.extend([(i, j)] * len(piece))
        i = j
    return "".join(out), where


def same_text(value):
    return fold(value)[0].strip()


def occurrences(folded, value, edges=()):
    """Every occurrence of a folded value, overlapping ones included, not inside a longer word ("_" separates).

    `edges` are source offsets where a masked value starts or ends: a name glued to it stands alone once it is masked.
    """
    text, where = folded
    i = text.find(value) if value else -1
    while i >= 0:
        j = i + len(value)
        start, end = where[i][0], where[j - 1][1]
        if not (i and value[0].isalnum() and text[i - 1].isalnum() and start not in edges
                or j < len(text) and value[-1].isalnum() and text[j].isalnum() and end not in edges):
            yield start, end
        i = text.find(value, i + 1)


def within(a, b):  # b appears in a as whole words
    return re.search(rf"(?<!\w){re.escape(b)}(?!\w)", a) is not None


# ponytail: fixed FR/NL/EN title list; extend it when a missed title shows up in a test set
TITLE = re.compile(r"^(?:(?:M|Mme|Mlle|Me|Dr|Pr|Dhr|Mevr|Mr|Mrs|Ms|Miss)\.?|Monsieur|Madame|Mademoiselle|Meneer|Mevrouw|"
                   r"Docteur|Maître|Doctor)\s+", re.I)


def same_person(a, b):
    """Containment is a heuristic. Never infer a title from a given name."""
    a, b = same_text(a), same_text(b)
    left, right = TITLE.match(a), TITLE.match(b)
    if left and right and left[0].rstrip(". ") != right[0].rstrip(". "):
        return False
    a, b = TITLE.sub("", a), TITLE.sub("", b)
    if bool(left) != bool(right):
        return bool(a) and a == b
    return bool(a and b) and (within(a, b) or within(b, a))


def new_salt():
    return secrets.token_hex(8)


# Legacy labels are recognised in inputs and historical diagnostics, never restored.
LABEL = r"[A-Z]+(?:_[A-Z]+)*"
PLACEHOLDER = re.compile(rf"\[{LABEL}_\d+(?:_[0-9a-f]{{16}})?\]")
ISSUED = re.compile(rf"\[{LABEL}_\d+_[0-9a-f]{{16}}\]")
KNOWN = r"(?:person|location|email|phone|iban|be|niss|address|plate|ip|id|span)"
# A damaged token: any bracketed upper-case label, a known label in brackets in any case, or no brackets at all.
LOOSE = re.compile(rf"\[\s*{LABEL}\s*\\?_\s*\d|(?i:\[\s*{KNOWN}(?:_[a-z]+)*[\s_\\-]+\d)"
                   rf"|(?<![A-Za-z0-9])(?i:{KNOWN})(?:_[A-Za-z]+)*\\?_\d+\\?_[0-9A-Fa-f]{{4}}"
                   rf"|(?<![A-Za-z0-9])(?-i:{KNOWN.upper()})(?:_[A-Z]+)*\\?_\d")
MARK = "\ue000"  # stands for an issued token while its surroundings are checked
# Markup that can carry a URL anywhere in the answer: links, images, reference definitions, tags. The whole answer is
# withheld, because parsing a client's dialect is not reliable. "x<y" without a closing ">" or an "=" is not a tag.
MARKUP = re.compile(r"(?i)\]\s*\(\s*\S*(?://|www\.)|\]\(|\]\[|<[!?]|</?[a-z][^<>]*>|<[a-z][a-z0-9:-]*[\s/][^<>]*="
                    r"|(?:^|[\n\r])[ \t>*+\-\d.)]*\[(?:\\.|[^\[\]\\])*\]:"
                    r"|\\(?:href|url|html|includegraphics)")
WRAPPED = re.compile(rf"<(?=\S)[^<>]*{MARK}[^<>]*>")
# A word (no white space) that a client may turn into a link, or that names a host, a path or an address.
# A file name such as "cv_<name>.pdf" is not a host; every other "<name>.xx" may be one.
FILE = r"(?:pdf|docx?|xlsx?|pptx?|csv|txt|jpe?g|png)(?![\w/?#:@]|\.\w)"
LINKED = re.compile(r"(?i)//|:/|\\|@|\?(?=[\w\ue000])|www\.|(?<![a-z0-9])(?:mailto|data|tel|sms|javascript|file):"
                    rf"|\w[.\u3002\uff0e\uff61][^\W\d_]|{MARK}[.\u3002\uff0e\uff61](?!{FILE})\w"
                    rf"|\w[.\u3002\uff0e\uff61]{MARK}|\d\.\d+/|:\d+/")
WORD = re.compile(r"[^ \t\n\r\f\v]+")  # ASCII white space only: some Markdown engines keep a no-break space in a link
JOINED = re.compile(r"[\w/%@]|[.:-]\w")  # right after a restored address, these would change its host or add a path


def _decoded(text):
    """What a renderer sees: HTML entities decoded (also nested ones), invisible characters removed."""
    for _ in range(3):
        text = html.unescape(text)
    return "".join(c for c in text if unicodedata.category(c) != "Cf")


def _unsafe(text, mapping):
    """True when restoring could put a value into a link, an image, a tag or an address."""
    if MARK in _decoded(text):
        return True
    marked = ISSUED.sub(MARK, text)
    final = ISSUED.sub(lambda x: mapping[x[0]], text)  # a value can bring markup of its own
    for view in (marked, _decoded(marked), final, _decoded(final)):
        if MARKUP.search(view) or WRAPPED.search(view):
            return True
    if any(MARK in word and LINKED.search(word) for view in (marked, _decoded(marked)) for word in WORD.findall(view)):
        return True
    if any("@" in mapping[x[0]] and JOINED.match(_decoded(text[x.end():])) for x in ISSUED.finditer(text)):
        return True
    # Two values in one word can build a link together, e.g. a restored URL followed by a restored name.
    return any(len(ISSUED.findall(word)) > 1 and LINKED.search(_decoded(ISSUED.sub(lambda x: mapping[x[0]], word)))
               for word in WORD.findall(text))


def _trimmed(text, detections):
    """Detections without the punctuation at their edges, in reading order."""
    for start, end, kind in sorted(detections, key=lambda x: (x[0], -x[1], x[2])):
        if not 0 <= start < end <= len(text):
            raise ValueError("invalid detection offsets")
        raw = text[start:end]
        start += len(raw) - len(raw.lstrip(EDGE))
        end -= len(raw) - len(raw.rstrip(EDGE))
        if start < end:
            yield start, end, kind.split("_")[0]


def _spans(text, detections):
    """Disjoint spans. If detections partially overlap, protect their entire union."""
    spans = []
    for start, end, kind in sorted(_trimmed(text, detections), key=lambda x: (x[0], -x[1], x[2])):
        if spans and start < spans[-1][1]:
            left, right, label = spans[-1]
            spans[-1] = (min(left, start), max(right, end), label if end <= right else "SPAN")
        else:
            spans.append((start, end, kind))
    return spans


def mask_history(messages, detect, forms=None, *, salt=None):
    """Pass the same conversation salt on each turn. Rebuild the table from history.

    Messages are processed in order and a token is issued at the first message that requires it, inferred spellings
    included, so the tokens of a history never change when the conversation gets longer.
    """
    salt = new_salt() if salt is None else salt
    if not re.fullmatch(r"[0-9a-f]{16}", salt):
        raise ValueError("invalid placeholder salt")
    clean = [PLACEHOLDER.sub("[literal]", msg) for msg in messages]
    folded = [fold(msg) for msg in clean]
    known, canon, count, labels, names = {}, {}, {}, {}, {}
    ranges, merged = [], []

    def issue(value, label):
        # Two spellings of a name are one person; two spellings of an identifier may be two identifiers.
        key = (label, same_text(value) if label == "PERSON" else value)
        if key in labels:
            return labels[key]
        candidates = []
        if label == "PERSON":
            candidates = [p for p, variants in names.items() if all(same_person(value, v) for v in variants)]
        if len(candidates) == 1:
            token = candidates[0]
        else:
            count[label] = count.get(label, 0) + 1
            token = f"[{label}_{count[label]}_{salt}]"
            canon[token] = value
        if label == "PERSON":
            names.setdefault(token, []).append(value)
        labels[key] = token
        return token

    for n, msg in enumerate(clean):
        raw = list(_trimmed(msg, detect(msg)))
        found = _spans(msg, raw)
        ranges.append({(a, b): label for a, b, label in found})
        merged.append(found)
        fresh = {}
        for a, b, label in found:
            issue(msg[a:b], label)
        for a, b, label in found + raw:  # each overlapping detection is a value of its own in the other messages
            value = same_text(msg[a:b])
            if value not in known:
                known[value] = fresh[value] = label
        # This message is searched for every known value, the earlier ones for the values it has just revealed.
        for i in range(n + 1):
            wanted, changed = (known, True) if i == n else (fresh, False)
            while wanted:
                before, edges = len(ranges[i]), {x for a, b, _ in merged[i] for x in (a, b)}
                for value, label in wanted.items():
                    for span in occurrences(folded[i], value, edges):
                        ranges[i].setdefault(span, label)
                grown = len(ranges[i]) > before
                if grown or not merged[i]:
                    merged[i] = _spans(clean[i], [(a, b, label) for (a, b), label in ranges[i].items()])
                changed |= grown
                wanted = known if grown else {}  # new edges can free a name that was glued to the masked one
            if changed:
                for a, b, label in merged[i]:
                    issue(clean[i][a:b], label)
    masked, emitted = [], set()
    for msg, spans in zip(clean, merged):
        parts, pos = [], 0
        for start, end, label in spans:
            value = msg[start:end]
            token = issue(value, label)
            emitted.add(token)
            if forms is not None:
                forms[value] = token
            parts.extend((msg[pos:start], token))
            pos = end
        parts.append(msg[pos:])
        masked.append("".join(parts))
    return masked, {p: v for p, v in canon.items() if p in emitted}


def restore(text, mapping):
    """Restore only exact issued tokens in a complete plain-text answer; raise when it must be withheld."""
    rest = ISSUED.sub(" ", text)
    if LOOSE.search(rest):
        raise ValueError("malformed placeholder")
    if any(token not in mapping for token in ISSUED.findall(text)):
        raise ValueError("unknown placeholder")
    # Half a salt is enough to recognise a damaged token, whatever was done to its label, case or separators.
    squeezed = re.sub(r"[\W_]", "", rest).lower()
    if any(token[-17:-9] in squeezed for token in mapping):
        raise ValueError("malformed placeholder")
    if ISSUED.search(text) and _unsafe(text, mapping):
        raise ValueError("unsafe restoration context")
    return ISSUED.sub(lambda x: mapping[x[0]], text)


if __name__ == "__main__":
    def fake(names):  # like NER: listed literals as whole words, longest first, no overlap
        def detect(text):
            spans = []
            for n, t in sorted(names, key=lambda x: -len(x[0])):
                for x in re.finditer(rf"(?<!\w){re.escape(n)}(?!\w)", text):
                    if all(x.end() <= s or x.start() >= e for s, e, _ in spans):
                        spans.append((x.start(), x.end(), t))
            return spans
        return detect

    from functools import partial
    mask = partial(mask_history, salt="0123456789abcdef")
    # numbering follows first detection, message by message
    masked, m = mask(["Mail de Léa à bob@x.be", "Et Marc ?"],
                             fake([("Léa", "PERSON"), ("bob@x.be", "EMAIL_ADDRESS"), ("Marc", "PERSON")]))
    assert masked == ["Mail de [PERSON_1_0123456789abcdef] à [EMAIL_1_0123456789abcdef]", "Et [PERSON_2_0123456789abcdef] ?"], masked
    assert m == {"[PERSON_1_0123456789abcdef]": "Léa", "[EMAIL_1_0123456789abcdef]": "bob@x.be", "[PERSON_2_0123456789abcdef]": "Marc"}, m
    # a longer history keeps earlier placeholders; a span inside or around a known one of the same type is the same
    # value (Presidio: "Claire" then "Claire Fontaine"); the placeholder restores to its first form, frozen
    det = fake([("Léa Dubois", "PERSON"), ("Léa", "PERSON"), ("Marc", "PERSON")])
    t1 = ["Dossier de Léa", "Vu."]
    t2 = t1 + ["Marc et Léa Dubois"]
    (m1, map1), (m2, map2) = mask(t1, det), mask(t2, det)
    assert m2[:2] == m1 and map2.keys() >= map1.keys(), (m1, m2)
    assert m2[2] == "[PERSON_2_0123456789abcdef] et [PERSON_1_0123456789abcdef]" and map2["[PERSON_1_0123456789abcdef]"] == "Léa", (m2, map2)
    # an overreaching span joins the placeholder but never becomes its restore form (Presidio: "klacht van Pieter Claes")
    masked, m = mask(["Dossier van Pieter Claes", "de klacht van Pieter Claes"],
                             fake([("klacht van Pieter Claes", "PERSON"), ("Pieter Claes", "PERSON")]))
    assert masked == ["Dossier van [PERSON_1_0123456789abcdef]", "de [PERSON_1_0123456789abcdef]"] and m == {"[PERSON_1_0123456789abcdef]": "Pieter Claes"}, (masked, m)
    # A title and a shared surname are insufficient to establish the same person.
    for first, then in (("Julie Masson", "Mme Masson"), ("Bruno Collet", "M. Collet"), ("Pieter Claes", "Dhr. Claes"),
                        ("Oliver Bennett", "Mr Bennett")):
        masked, m = mask([f"{first} est là", f"{then} signe"], fake([(first, "PERSON"), (then, "PERSON")]))
        assert masked == ["[PERSON_1_0123456789abcdef] est là", "[PERSON_2_0123456789abcdef] signe"] and len(m) == 2, (masked, m)
    masked, m = mask(["Sarah Benali et Fatima Benali", "Mme Benali vient"],
                             fake([("Sarah Benali", "PERSON"), ("Fatima Benali", "PERSON"), ("Mme Benali", "PERSON")]))
    assert masked[1] == "[PERSON_3_0123456789abcdef] vient", masked  # two Benalis: ambiguous, kept apart
    masked, m = mask(["Dossier de Claire Fontaine.", "Claire a appelé."],
                             fake([("Claire Fontaine", "PERSON"), ("Claire", "PERSON")]))
    assert masked == ["Dossier de [PERSON_1_0123456789abcdef].", "[PERSON_1_0123456789abcdef] a appelé."] and m == {"[PERSON_1_0123456789abcdef]": "Claire Fontaine"}, m
    # no merge when two known values contain it (two Jans), nor across types
    masked, m = mask(["Jan Peeters et Jan De Smet", "Jan rappelle", "IBAN BE68 5390 0754 7034, BE68"],
                             fake([("Jan Peeters", "PERSON"), ("Jan De Smet", "PERSON"), ("Jan", "PERSON"),
                                   ("BE68 5390 0754 7034", "IBAN_CODE"), ("BE68", "LOCATION")]))
    assert masked[1:] == ["[PERSON_3_0123456789abcdef] rappelle", "IBAN [IBAN_1_0123456789abcdef], [LOCATION_1_0123456789abcdef]"], masked
    # a short form seen first does not absorb two different full names
    masked, m = mask(["Jan rappelle", "Jan Peeters et Jan De Smet"],
                             fake([("Jan Peeters", "PERSON"), ("Jan De Smet", "PERSON"), ("Jan", "PERSON")]))
    assert masked == ["[PERSON_1_0123456789abcdef] rappelle", "[PERSON_1_0123456789abcdef] et [PERSON_2_0123456789abcdef]"], masked

    # a span that swallows an apostrophe or punctuation is the same person (Presidio: "Emma Wilson'" in "Emma Wilson's")
    def greedy(text):  # the span runs one character past the name, as Presidio did
        i = text.find("Emma Wilson")
        return [(i, i + len("Emma Wilson") + 1, "PERSON")]
    masked, m = mask(["Write to Emma Wilson.", "cc Emma Wilson's team"], greedy)
    assert masked == ["Write to [PERSON_1_0123456789abcdef].", "cc [PERSON_1_0123456789abcdef]'s team"] and len(m) == 1, (masked, m)

    masked, _ = mask(["Alina Sorel", "ref_Alina Sorel_final"], fake([("Alina Sorel", "PERSON")]))
    assert masked[1] == "ref_[PERSON_1_0123456789abcdef]_final"

    # round trip; an unknown or invented placeholder is refused, never passed through
    t = ["Mail de Léa à bob@x.be", "Et Marc ?"]
    masked, m = mask(t, fake([("Léa", "PERSON"), ("bob@x.be", "EMAIL_ADDRESS"), ("Marc", "PERSON")]))
    assert [restore(x, m) for x in masked] == t
    # a value is replaced as a whole word only ("Marc" must not hit "Marchand")
    masked, _ = mask(["Marc et M. Marchand"], fake([("Marc", "PERSON")]))
    assert masked == ["[PERSON_1_0123456789abcdef] et M. Marchand"], masked

    for bad in ("Voir [PERSON_9].", "Voir [PERSONNE_1].", "Voir [PERSON 1].", "Voir [person_1].", "Voir PERSON_1]."):
        try:
            restore(bad, m); raise AssertionError(bad)
        except ValueError:
            pass
    # New conversations receive unrelated salts. Only tokens in this call's table may be restored.
    salt = new_salt()
    detect = fake([("Mila", "PERSON"), ("Kerkstraat 12", "ADDRESS"), ("Kerkstraat 12 bus 3", "ADDRESS")])
    history = ["Mila écrit à [PERSON_1]."]
    masked, table = mask_history(history, detect, salt=salt)
    token, = table
    assert masked == [f"{token} écrit à [literal]."]
    assert token not in mask_history(history, detect)[1]
    follow, current = mask_history(history + [token, "MILA, ref_mila"], detect, salt=salt)
    assert follow == [masked[0], "[literal]", f"{token}, ref_{token}"] and current == table
    assert restore(f"Voir {token}. [Article 9] [section 2]", table) == "Voir Mila. [Article 9] [section 2]"
    late = lambda t: [(5, 9, "PERSON")] if t == "Romy Mila" else [(0, 4, "PERSON")]
    early = mask_history(["Romy Mila"], late, salt=salt)[1]
    later = mask_history(["Romy Mila", "Romy"], late, salt=salt)[1]
    assert early.items() <= later.items()
    partial_name = lambda t: [(0, 10 if t[0].isupper() else 4, "PERSON")]
    twice, _ = mask_history(["Mila Rouge", "mila rouge"], partial_name)
    assert twice[0] == twice[1] and "rouge" not in twice[1]
    wrapped, _ = mask_history(["Zo\u00e9 Rouge", "Zo\u00e9\nRouge, ZO\u00c9\u00a0ROUGE, Zoe\u0301 Rouge"],
                              lambda t: [(0, 9, "PERSON")], salt=salt)  # only the first form of each message is detected
    assert wrapped == [token, f"{token}, {token}, {token}"], wrapped
    # tokens issued for inferred spellings keep their number when the conversation gets longer
    plate = lambda t: [(x.start(), x.end(), "PLATE") for x in re.finditer(r"(?<= )1-[A-Z]{3}-\d{3}", t)]
    turns = ["ref_1-xyz-987", "Plaque 1-ABC-234", "ref_1-abc-234", "Plaque 1-XYZ-987", "Plaque 1-DEF-111"]
    steps = [mask_history(turns[:n], plate, salt=salt) for n in range(1, 6)]
    seen = {}
    for _, step in steps:
        assert all(seen.setdefault(t, v) == v for t, v in step.items()), steps
    assert steps[1][0][1:] == steps[2][0][1:2] == steps[4][0][1:2] and "xyz" not in steps[4][0][0]
    glued = mask_history(["Zo\u00e9 Rouge", "M. Masson", "Zo\u00e9 RougeM. Masson"],
                         lambda t: [(x.start(), x.end(), "PERSON") for x in re.finditer(r"^Zo\u00e9 Rouge$|M\. Masson", t)])[0]
    assert glued[2] == glued[0] + glued[1], glued
    # overlapping known values, folding that changes the length, decomposed accents
    trio = lambda t: [(0, len(t), "PERSON")] if t in ("Anne Marie", "Marie Claire") else []
    assert re.fullmatch(r"\[SPAN_1_\w+\]", mask_history(["Anne Marie", "Marie Claire", "anne marie claire"], trio)[0][2])
    parts = lambda t: [(0, 10, "PERSON"), (5, 17, "PERSON")] if t == "Anne Marie Claire" else []
    apart = mask_history(["Anne Marie Claire", "ANNE MARIE", "Marie Claire"], parts)[0]
    assert all(ISSUED.fullmatch(x) for x in apart), apart
    street = mask_history(["Stra\u00dfe", "x STRASSE."], lambda t: [(0, 6, "LOCATION")] if t[0] == "S" else [])[0][1]
    assert re.fullmatch(r"x \[LOCATION_2_\w+\]\.", street), street
    assert len(mask_history(["Kerkstraat 12", "Kerkstraat 12 bus 3"], detect)[1]) == 2
    assert len(mask_history(["abc", "ABC"], lambda t: [(0, 3, "ID")])[1]) == 2
    assert not same_person("Julie Masson", "M. Masson")
    assert not same_person("M. Masson", "Mme Masson")
    assert same_person("Mme Julie Masson", "Mme Masson")
    assert mask_history(["xxMilayy"], lambda t: [(2, 6, "PERSON")], salt=salt)[0] == [f"xx{token}yy"]
    union, combined = mask_history(["abcDEFghi"], lambda t: [(0, 6, "PERSON"), (3, 9, "ID")])
    assert combined == {union[0]: "abcDEFghi"} and ISSUED.fullmatch(union[0])
    for bad in (token.lower(), token[:-4] + "]", token[1:-1], token.replace("_", " "),
                token.replace("_", r"\_"), token.replace("_", " _ "), "[PERSON_1]", "PERSON_1",
                r"[PERSON\_1]", f"https://example.org?q={token}", f"![x](/img?q={token})",
                f"[{token}](page)", f"[x][{token}]", f'<a href="{token}">click</a>', f"[a]: /p?{token}",
                f'<img src="a{token}">', f"www.example.org/{token}", f"mailto:{token}", f"{token}.example.org",
                f"example.org/{token}", f"//example.org/{token}", f"{token}@example.org", f"/img?{token}",
                f"192.0.2.1/{token}", f"localhost:80/{token}", f"example\u3002org/{token}",
                f"https:&#47;&#47;example.org/{token}", rf"\\href{{https://example.org/ {token}}}{{x}}"):
        try:
            restore(bad, table)
            raise AssertionError(bad)
        except ValueError:
            pass
    for bad in (f"![a]\n\n1. [a]: https:&#47;&#47;example&#46;org/p/{token}", f"[a]\n\n1. [a]: /get/{token}", f"<{token}>",
                f"{token}.be", f"example.{token}", f"example&period;{token}", f"example.\u0440\u0444/{token}",
                f"example&period;\u0440\u0444/{token}", f"< a href=x>{token}" .replace("< a", "<a"), f"<iframe src='https://example.org/?q= {token}",
                f"ref_{token[1:-1]}", token[1:-1].replace("_", " "), token.replace("PERSON", "P E R S O N"),
                token[1:-1].replace("PERSON", "**PERSON**"), f"example.\u200borg/{token}"):
        try:
            restore(bad, table)
            raise AssertionError(bad)
        except ValueError:
            pass
    # Ordinary prose around a token is restored: punctuation, dates, slashes and a separate URL are not a link context.
    for text in ("{} : bonjour", "{}: bonjour", "{} (avocate) signe", "{} viendra le 12/03/2026", "{}, et/ou son avocat",
                 "The total will be 3 for {}", "As-tu écrit à {}?", "**{}**", "- {} > 3 ans", "{}/{}", "« {} »", "{}'s file",
                 "Voir https://example.org puis {}", "Voir [1] pour {}.", "Call at address 12, {}", "| {} | 3 |", "Pour {}, si x<y, utiliser x.",
                 "For {}, use x if x<y.", "3 < 4 pour {}", "cv_{}.pdf", "[Article 9] (loi) pour {}", "R&D : {}", "Voir [Article 9]: {}",
                 "Pour {}, si x<y, prendre y=3", "[ISO-9001] pour {}"):
        assert restore(text.replace("{}", token), table) == text.replace("{}", "Mila"), text
    for text in ("The total will be 3.", "arr[idx_1] = 2", "[Article 9](https://example.org)", "id_1 = ip_2"):
        assert restore(text, table) == text, text
    # two restored values must not build a link together; one restored address alone is the user's own text
    url, mail = "[URL_1_0123456789abcdef]", "[EMAIL_1_0123456789abcdef]"
    pair = {url: "https://example.org/", mail: "mila@example.org"}
    for bad in (f"{mail}uk", f"{mail}/upload", f"{mail}.pdf", f"{mail}-x", f"https://example.org/\u00a0{mail}"):
        try:
            restore(bad, pair)
            raise AssertionError(bad)
        except ValueError:
            pass
    assert restore(f"Écris à {mail}: ok, voir {url}", pair) == "Écris à mila@example.org: ok, voir https://example.org/"
    try:
        restore(url + mail, pair)
        raise AssertionError("two values built a link")
    except ValueError:
        pass
    print("mapping self-check ok")
