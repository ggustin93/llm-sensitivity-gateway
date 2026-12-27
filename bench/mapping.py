"""Stateless placeholder mapping for v0.3: the whole history is re-masked from scratch on every call.

detect(text) -> [(start, end, entity_type)] is injected (Presidio in the gateway, a fake in the self-check).
Usage: .venv/bin/python mapping.py   (self-check, run by check.py)
"""


import re

EDGE = " \t\n'’\".,;:!?()"  # NER spans sometimes swallow these; one value must give one placeholder


def within(a, b):  # b appears in a as whole words
    return re.search(rf"(?<!\w){re.escape(b)}(?!\w)", a) is not None


# ponytail: fixed FR/NL/EN title list; extend it when a missed title shows up in a test set
TITLE = re.compile(r"^(?:(?:M|Mme|Mlle|Me|Dr|Pr|Dhr|Mevr|Mr|Mrs|Ms|Miss)\.?|Monsieur|Madame|Mademoiselle|Meneer|Mevrouw|"
                   r"Docteur|Maître|Doctor)\s+", re.I)


def same_person(a, b):
    """Same-type forms that may name one person: one inside the other as whole words, titles ignored."""
    a, b = TITLE.sub("", a), TITLE.sub("", b)
    return bool(a and b) and (within(a, b) or within(b, a))


def mask_history(messages, detect, forms=None):
    """Returns (masked messages, {placeholder: value}). Numbers follow first detection, message by message.

    A new form joins a placeholder of the same type when it may name the same person as every form of it
    (same_person: "Claire" and "Claire Fontaine", "Mme Masson" and "Julie Masson") and no other placeholder
    qualifies; the placeholder restores to its first form, never changed afterwards.
    ponytail: two people sharing a name form merge when only one of them was seen in full; ambiguity is kept apart.
    If forms is a dict, it receives {form: placeholder} (for evaluation).
    """
    ph, canon, count = {}, {}, {}  # form -> placeholder; placeholder -> first form; label -> last number
    for msg in messages:
        for s, e, etype in sorted(detect(msg)):
            v, label = msg[s:e].strip(EDGE), etype.split("_")[0]  # ponytail: US_SSN/US_BANK_NUMBER share "US"; fine for our 5 entities
            if not v or v in ph:
                continue
            # ponytail: O(forms²) per call over the whole history; fine for chat-sized histories, index by word if not
            same = [p for p in canon if p.startswith(f"[{label}_")
                    and all(same_person(u, v) for u, q in ph.items() if q == p)]
            if len(same) == 1:
                p = same[0]  # the restore form stays the first one: a later, overreaching span cannot rewrite it
            else:
                count[label] = count.get(label, 0) + 1
                p = f"[{label}_{count[label]}]"
                canon[p] = v
            ph[v] = p
    if forms is not None:
        forms.update(ph)
    if not ph:
        return list(messages), {}
    # Treat underscores as separators in pasted fields and model-generated labels.
    pat = re.compile(r"(?<![^\W_])(?:" + "|".join(map(re.escape, sorted(ph, key=len, reverse=True))) + r")(?![^\W_])")
    return [pat.sub(lambda x: ph[x.group()], msg) for msg in messages], canon


PLACEHOLDER = re.compile(r"\[[A-Z]+_\d+\]")
LOOSE = re.compile(r"(?i)\[\s*[a-z]+[\s_-]*\d+\s*\]?|\b[A-Z]+_\d+\]")  # reformatted or broken placeholders


def restore(text, mapping):
    """Puts real values back; any placeholder not in mapping raises ValueError (fail closed)."""
    def put(x):
        if x.group() not in mapping:
            raise ValueError("unknown placeholder")
        return mapping[x.group()]
    if LOOSE.search(PLACEHOLDER.sub("", text)):
        raise ValueError("malformed placeholder")
    return PLACEHOLDER.sub(put, text)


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

    # numbering follows first detection, message by message
    masked, m = mask_history(["Mail de Léa à bob@x.be", "Et Marc ?"],
                             fake([("Léa", "PERSON"), ("bob@x.be", "EMAIL_ADDRESS"), ("Marc", "PERSON")]))
    assert masked == ["Mail de [PERSON_1] à [EMAIL_1]", "Et [PERSON_2] ?"], masked
    assert m == {"[PERSON_1]": "Léa", "[EMAIL_1]": "bob@x.be", "[PERSON_2]": "Marc"}, m
    # a longer history keeps earlier placeholders; a span inside or around a known one of the same type is the same
    # value (Presidio: "Claire" then "Claire Fontaine"); the placeholder restores to its first form, frozen
    det = fake([("Léa Dubois", "PERSON"), ("Léa", "PERSON"), ("Marc", "PERSON")])
    t1 = ["Dossier de Léa", "Vu."]
    t2 = t1 + ["Marc et Léa Dubois"]
    (m1, map1), (m2, map2) = mask_history(t1, det), mask_history(t2, det)
    assert m2[:2] == m1 and map2.keys() >= map1.keys(), (m1, m2)
    assert m2[2] == "[PERSON_2] et [PERSON_1]" and map2["[PERSON_1]"] == "Léa", (m2, map2)
    # an overreaching span joins the placeholder but never becomes its restore form (Presidio: "klacht van Pieter Claes")
    masked, m = mask_history(["Dossier van Pieter Claes", "de klacht van Pieter Claes"],
                             fake([("klacht van Pieter Claes", "PERSON"), ("Pieter Claes", "PERSON")]))
    assert masked == ["Dossier van [PERSON_1]", "de [PERSON_1]"] and m == {"[PERSON_1]": "Pieter Claes"}, (masked, m)
    # title + surname joins the full name when only one person has that surname; FR, NL and EN titles
    for first, then in (("Julie Masson", "Mme Masson"), ("Bruno Collet", "M. Collet"), ("Pieter Claes", "Dhr. Claes"),
                        ("Oliver Bennett", "Mr Bennett")):
        masked, m = mask_history([f"{first} est là", f"{then} signe"], fake([(first, "PERSON"), (then, "PERSON")]))
        assert masked == ["[PERSON_1] est là", "[PERSON_1] signe"] and m == {"[PERSON_1]": first}, (masked, m)
    masked, m = mask_history(["Sarah Benali et Fatima Benali", "Mme Benali vient"],
                             fake([("Sarah Benali", "PERSON"), ("Fatima Benali", "PERSON"), ("Mme Benali", "PERSON")]))
    assert masked[1] == "[PERSON_3] vient", masked  # two Benalis: ambiguous, kept apart
    masked, m = mask_history(["Dossier de Claire Fontaine.", "Claire a appelé."],
                             fake([("Claire Fontaine", "PERSON"), ("Claire", "PERSON")]))
    assert masked == ["Dossier de [PERSON_1].", "[PERSON_1] a appelé."] and m == {"[PERSON_1]": "Claire Fontaine"}, m
    # no merge when two known values contain it (two Jans), nor across types
    masked, m = mask_history(["Jan Peeters et Jan De Smet", "Jan rappelle", "IBAN BE68 5390 0754 7034, BE68"],
                             fake([("Jan Peeters", "PERSON"), ("Jan De Smet", "PERSON"), ("Jan", "PERSON"),
                                   ("BE68 5390 0754 7034", "IBAN_CODE"), ("BE68", "LOCATION")]))
    assert masked[1:] == ["[PERSON_3] rappelle", "IBAN [IBAN_1], [LOCATION_1]"], masked
    # a short form seen first does not absorb two different full names
    masked, m = mask_history(["Jan rappelle", "Jan Peeters et Jan De Smet"],
                             fake([("Jan Peeters", "PERSON"), ("Jan De Smet", "PERSON"), ("Jan", "PERSON")]))
    assert masked == ["[PERSON_1] rappelle", "[PERSON_1] et [PERSON_2]"], masked

    # a span that swallows an apostrophe or punctuation is the same person (Presidio: "Emma Wilson'" in "Emma Wilson's")
    def greedy(text):  # the span runs one character past the name, as Presidio did
        i = text.find("Emma Wilson")
        return [(i, i + len("Emma Wilson") + 1, "PERSON")]
    masked, m = mask_history(["Write to Emma Wilson.", "cc Emma Wilson's team"], greedy)
    assert masked == ["Write to [PERSON_1].", "cc [PERSON_1]'s team"] and len(m) == 1, (masked, m)

    masked, _ = mask_history(["Alina Sorel", "ref_Alina Sorel_final"], fake([("Alina Sorel", "PERSON")]))
    assert masked[1] == "ref_[PERSON_1]_final"

    # round trip; an unknown or invented placeholder is refused, never passed through
    t = ["Mail de Léa à bob@x.be", "Et Marc ?"]
    masked, m = mask_history(t, fake([("Léa", "PERSON"), ("bob@x.be", "EMAIL_ADDRESS"), ("Marc", "PERSON")]))
    assert [restore(x, m) for x in masked] == t
    # a value is replaced as a whole word only ("Marc" must not hit "Marchand")
    masked, _ = mask_history(["Marc et M. Marchand"], fake([("Marc", "PERSON")]))
    assert masked == ["[PERSON_1] et M. Marchand"], masked

    for bad in ("Voir [PERSON_9].", "Voir [PERSONNE_1].", "Voir [PERSON 1].", "Voir [person_1].", "Voir PERSON_1]."):
        try:
            restore(bad, m); raise AssertionError(bad)
        except ValueError:
            pass
    print("mapping self-check ok")
