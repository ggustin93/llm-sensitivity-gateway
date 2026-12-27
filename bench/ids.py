"""Identifiers Presidio does not cover: labelled numbers (patient, employee, client, mutuality), Belgian
plates, IP addresses, Belgian postal addresses; and the fail-closed check for digit-bearing identifiers left in clear.

find(text) -> [(start, end, entity_type)], same shape as presidio_setup's detect, merged there when ids=True.
leftover(masked) -> identifier-like tokens still in clear; the gateway refuses an external call when not empty.
Usage: .venv/bin/python ids.py   (self-check, run by check.py)
"""
import ipaddress, re
from mapping import PLACEHOLDER


def _ip_ok(v):
    try:
        return bool(ipaddress.ip_address(v))
    except ValueError:
        return False


def _digits(v):
    return sum(c.isdigit() for c in v)


# A label word (fr/nl/en/de), up to 25 non-digit characters ("nr.", "est", "ziekenfonds"), then the value.
# ponytail: a label-free number ("2024-00417" alone) is left to leftover(), which refuses it on an external route.
_LABEL = (r"patient|patiënt|patiente|patientin|dossier|matricule|employé|employee|personeelsnummer|personeelnummer|"
          r"personalnummer|klantnummer|klantennummer|kundennummer|client|customer|mutuelle|mutualité|ziekenfonds|"
          r"krankenkasse|lidnummer|mitgliedsnummer|affiliation|membership|member|klant|kunde|patientennummer|"
          r"mitarbeiternummer|werknemersnummer|personnel")
_STREET_FR = r"rue|avenue|av\.|chaussée|boulevard|bd|place|chemin|allée|clos|square|quai|impasse|drève|sentier"
_STREET_SUFFIX = (r"straat|laan|weg|plein|steenweg|lei|dreef|kaai|baan|markt|hof|straße|strasse|gasse|platz|allee")
_TAIL = r"(?:\s*(?:bte|boîte|bus|box)\s*\d+)?(?:,?\s*[1-9]\d{3}\s+[A-ZÉ][\w'’-]+)?"
_CAP = r"[A-ZÉÈ][\w'’-]*"
PATTERNS = [  # (entity_type, regex, group holding the value, validator)
    ("ID_NUMBER", re.compile(rf"(?i:\b(?:{_LABEL})\b)[^\n\d]{{0,25}}?\b((?:[A-Z]{{1,4}}-?)?\d[\d/-]*\d[A-Z]?)\b"), 1,
     lambda v: _digits(v) >= 3 and not (v.isdigit() and len(v) <= 4)),
    ("PLATE", re.compile(r"\b([1-9]-?[A-Z]{3}-?\d{3})\b"), 1, None),
    ("IP_ADDRESS", re.compile(r"(?<![\w.:])(\d{1,3}(?:\.\d{1,3}){3}|[0-9a-fA-F]{0,4}(?::[0-9a-fA-F]{0,4}){2,7})(?![\w.:])"),
     1, _ip_ok),
    ("ADDRESS", re.compile(rf"(?i:\b(?:{_STREET_FR}))\s+(?:(?:de la|de l'|du|des|de|d')\s*)?{_CAP}"
                           rf"(?:\s+(?:(?:de|du|des|la|le)\s+)?{_CAP}){{0,3}}\s+\d{{1,4}}[a-z]?\b{_TAIL}"), 0, None),
    ("ADDRESS", re.compile(rf"\b[A-ZÄÖÜ][\wäöüß-]*(?:{_STREET_SUFFIX})\s+\d{{1,4}}[a-z]?\b{_TAIL}"), 0, None),
    ("ADDRESS", re.compile(r"\b\d{1,4}\s+[A-Z][a-z]+(?:\s[A-Z][a-z]+)?\s+(?:Street|St|Road|Rd|Avenue|Ave|Lane|Drive)\b"),
     0, None),
]


def find(text):
    return sorted({(m.start(g), m.end(g), t) for t, p, g, ok in PATTERNS for m in p.finditer(text)
                   if ok is None or ok(m.group(g))})


TOKEN = re.compile(r"(?<![\w])[A-Za-z0-9]+(?:[-/_.][A-Za-z0-9]+)*")
NORM = re.compile(r"(?:ISO|RFC|CVE|ISBN|IEC|NBN|DIN)\W*$")  # "ISO 27001", "ISBN 978-…": a norm, not a person
AMOUNT = re.compile(r"\s*(?:€|EUR\b|euros?\b|%|USD\b|\$)")  # "1250000 €": an amount, not an identifier
SAFE = re.compile(r"\d{4}([-/.])\d{1,2}\1\d{1,2}(?:T\d{1,2})?"   # dates: 2026-11-04T10
                  r"|\d{1,2}([-/.])\d{1,2}\2(?:\d{4}|\d{2})"           # dates: 04/11/2026, 04.11.26
                  r"|\d{1,2}[/.]\d{1,2}"                           # day and month: 28/10
                  r"|[\w./-]*\.(?-i:[a-z]{1,5})"                   # file names and paths: app-2026-11-02.log
                  r"|v\d+(?:\.\d+)+|\d{1,2}(?:\.\d{1,5}){1,3}"          # versions, decimals, "1.200" (not 0123.456.789)
                  r"|\d{1,5}"                                      # years, small numbers, postal codes, norms
                  r"|\d{1,4}(?:[.,]\d+)?[A-Za-z]{1,5}"             # units: 128GB, 4.2M (not 12345678AB)
                  r"|\d{1,2}[h:]\d{2}"                             # times
                  r"|(?-i:(?=[0-9a-f]*[a-f])[0-9a-f]{7,40})"       # commit hashes (lowercase)
                  r"|(?:CVE|ISO|RFC)-[\d-]+", re.I)


def leftover(masked):
    """Digit-bearing tokens that look like an identifier (4+ digits, not a date, amount, version, unit or hash).
    ponytail: product codes such as RTX4090 are refused too, and a number inside a file name passes
    (facture-00417.pdf); add to SAFE or tighten if false refusals or leaks show up."""
    text = PLACEHOLDER.sub(" ", masked)
    out = [m.group(1) for m in PATTERNS[2][1].finditer(text) if ":" in m.group(1) and _ip_ok(m.group(1))]  # IPv6
    for m in TOKEN.finditer(text):
        v = m.group()
        if _digits(v) < 4 or NORM.search(text[max(0, m.start() - 8):m.start()]) or AMOUNT.match(text, m.end()):
            continue
        if (v.count(".") == 3 and _ip_ok(v)) or not SAFE.fullmatch(v):
            out.append(v)
    return out


if __name__ == "__main__":
    def spans(t):
        return [(t[s:e], k) for s, e, k in find(t)]

    found = {  # one example per type and language, written for this check (none copied from a blind set)
        "Patient n° 2024-00417 admis hier.": [("2024-00417", "ID_NUMBER")],
        "Dossier patiënt nr. P-88213 afgesloten.": [("P-88213", "ID_NUMBER")],
        "Personeelsnummer: 004512": [("004512", "ID_NUMBER")],
        "Son matricule est EMP4471.": [("EMP4471", "ID_NUMBER")],
        "Kundennummer 778-2231 bitte prüfen.": [("778-2231", "ID_NUMBER")],
        "client ID: CL-009812": [("CL-009812", "ID_NUMBER")],
        "numéro de mutuelle 123/456789": [("123/456789", "ID_NUMBER")],
        "lidnummer ziekenfonds 4455667": [("4455667", "ID_NUMBER")],
        "Plaque 1-ABC-234, garée devant.": [("1-ABC-234", "PLATE")],
        "nummerplaat 2XYZ987": [("2XYZ987", "PLATE")],
        "Login depuis 192.168.1.24 ce matin.": [("192.168.1.24", "IP_ADDRESS")],
        "ip=2a02:1810:4d02:9f00::1 refused": [("2a02:1810:4d02:9f00::1", "IP_ADDRESS")],
        "Elle habite rue de la Loi 16, 1000 Bruxelles.": [("rue de la Loi 16, 1000 Bruxelles", "ADDRESS")],
        "Adres: Kerkstraat 12 bus 3, 9000 Gent": [("Kerkstraat 12 bus 3, 9000 Gent", "ADDRESS")],
        "Livraison avenue Louise 54 bte 2.": [("avenue Louise 54 bte 2", "ADDRESS")],
        "Wohnt in der Hauptstraße 5, 4700 Eupen.": [("Hauptstraße 5, 4700 Eupen", "ADDRESS")],
        "Chaussée de Waterloo 1023": [("Chaussée de Waterloo 1023", "ADDRESS")],
        "He lives at 12 Baker Street.": [("12 Baker Street", "ADDRESS")],
        # negatives: dates, versions, amounts, norms, streets without a number
        "Réunion le 04/11/2026 à 14:00.": [], "Python 3.12.1 est requis.": [], "Montant : 1 200,50 €.": [],
        "Conforme ISO 27001.": [], "La rue est calme le dimanche.": [], "Le patient doit revenir dans 3 semaines.": [],
        "En 2026, le budget client a doublé.": [], "Version 10.0.19045.3693 de Windows.": [],
        "Spring 2026 release, String 5.": [],
        "klant 44556 belde": [("44556", "ID_NUMBER")], "Patientennummer 88-1204": [("88-1204", "ID_NUMBER")],
    }
    for t, want in found.items():
        assert spans(t) == want, (t, spans(t), want)

    clear = {  # identifiers left in clear in a masked text are refused ...
        "Objet [ID_21_1234567890123456]": [],
        "Voir le dossier PAT-2024-0042 de [PERSON_1].": ["PAT-2024-0042"], "réf AB123456": ["AB123456"],
        "dossier 2024/00417": ["2024/00417"], "klant 778-2231": ["778-2231"], "numéro 4455667": ["4455667"],
        "plaque 1-ABC-234": ["1-ABC-234"], "bel 0475/66.77.88": ["0475/66.77.88"], "IP 10.20.30.40": ["10.20.30.40"],
        # ... dates, times, amounts, versions, years, units, hashes, norms and placeholders are not
        "[PERSON_1] ([ID_NUMBER_12]) vient le 2026-11-04T10:00 ou le 04.11.26 à 10h30.": [],
        "Budget 1.200,50 € ou 4.2M EUR, 38 %, en 2026, Python 3.12, v1.2.3, 128GB, commit a151931.": [],
        "Conforme ISO 27001 et RFC 9110, voir CVE-2024-3094, ISBN 978-2-07-036822-8.": [],
        "Use e5-small-int8 on an M1 with GPT-4o, COVID-19 and B2B.": [],
        "Voir build/static/main-8f2a91c4.css et journal/srv-2025-03-14.txt du 14/03.": [],
        "ticket SUP-448812 ouvert": ["SUP-448812"],
        "Prix 1250000 € ou 125000 EUR, hausse de 12000 %.": [],
        "TVA 0123.456.789, dossier 2024.004417": ["0123.456.789", "2024.004417"],
        "dossiers 2024/00417 en 2024/00418": ["2024/00417", "2024/00418"],
        "ref 12345678AB et 1234-12-1234": ["12345678AB", "1234-12-1234"],
        "client vu depuis 2a02:1810:4d02:9f00::1": ["2a02:1810:4d02:9f00::1"],
    }
    clear[("Résume ce rapport : en 2025, le chiffre d'affaires a atteint 4,2 M€ (+12 %), contre 3 750 000 € en 2024. "
           "La migration vers PostgreSQL 16.4 et Node 20.11.1 est prévue le 15/01/2026 à 9h00 ; le ticket JIRA-482 "
           "suit le correctif de la CVE-2024-6387. Budget serveur : 2 x 64GB, 1.250,00 € HTVA. Réunion au 3e étage.")] = []
    for t, want in clear.items():
        assert leftover(t) == want, (t, leftover(t), want)
    print("ids ok", len(found) + len(clear))
