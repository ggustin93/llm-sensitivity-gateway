"""Presidio as the gateway configures it: one spaCy model per language, a Belgian NISS recognizer, cached detection,
and a fail-closed check that reuses rules.py on the masked text.

Usage: .venv/bin/python presidio_setup.py   (self-check of the parts that need no spaCy model, run by check.py)
"""
import hashlib, os, re, sys
from collections import OrderedDict

from presidio_analyzer import Pattern, PatternRecognizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mapping import ISSUED  # noqa: E402
from ids import find as ids_find, leftover as ids_leftover  # noqa: E402
from rules import DIGITS11, EMAIL, IBAN, NISS_FMT, PHONE, iban_ok, niss_ok, phone_ok  # noqa: E402

MODELS = {"fr": "fr_core_news_lg", "nl": "nl_core_news_md", "en": "en_core_web_md"}
ENTITIES = ["PERSON", "LOCATION", "EMAIL_ADDRESS", "PHONE_NUMBER", "IBAN_CODE", "BE_NISS"]
# ponytail: stopword vote, words shared across fr/nl/en left out ("de", "a", "on", "is"); leaving French needs a lead
# of 2 votes, so very short Dutch or English falls back to the French model. A language model if that misroutes.
STOP = {"fr": "le la les des du et est une un pour pas que qui dans sur avec elle il au aux".split(),
        "nl": "het een van op te voor met niet zijn dat die er naar bij ook haar ik wordt heeft".split(),
        "en": "the an and of to for with not that this are be at his her from".split()}
NISS_CONTEXT = ["niss", "numéro national", "registre national", "rijksregisternummer", "insz", "national number"]


def guess_lang(text):
    words = re.findall(r"\w+", text.lower())
    votes = {lang: sum(w in stop for w in words) for lang, stop in STOP.items()}
    best = max(votes, key=votes.get)
    return best if votes[best] >= votes["fr"] + 2 else "fr"


class NissRecognizer(PatternRecognizer):
    """Belgian national number: formatted (always) or 11 bare digits with a valid mod-97 checksum (rules.py)."""

    def __init__(self, supported_language="fr"):
        super().__init__(supported_entity="BE_NISS", supported_language=supported_language, context=NISS_CONTEXT,
                         patterns=[Pattern("NISS formatted", NISS_FMT.pattern, 0.85),
                                   Pattern("NISS bare", DIGITS11.pattern, 0.5)])

    def validate_result(self, pattern_text):
        return "." in pattern_text or niss_ok(pattern_text)


def leftover(masked, ids=False):
    """Kinds rules.py still finds in masked text; the gateway refuses the call when this is not empty.
    ids=True adds any identifier-like token left in clear (ids.leftover)."""
    masked = ISSUED.sub(" ", masked)
    hits = ["ID"] if ids and ids_leftover(masked) else []
    if NISS_FMT.search(masked) or any(niss_ok(d) for d in DIGITS11.findall(masked)):
        hits.append("NISS")
    if EMAIL.search(masked):
        hits.append("EMAIL")
    if any(phone_ok(m) for m in PHONE.findall(masked)):
        hits.append("PHONE")
    if any(iban_ok(m) for m in IBAN.findall(masked)):
        hits.append("IBAN")
    return hits


def cached(analyze, size=4096):
    """Memoise a deterministic detector; keys are sha256 digests and values offsets, so no text is kept."""
    cache = OrderedDict()

    def detect(text):
        k = hashlib.sha256(text.encode()).hexdigest()
        if k not in cache:
            cache[k] = analyze(text)
            if len(cache) > size:
                cache.popitem(last=False)
        cache.move_to_end(k)
        return cache[k]

    detect.cache = cache
    return detect


def build(multilang=True, niss=True, ids=False):
    """Returns detect(text) -> [(start, end, entity_type)]. multilang=False is the v0.1 config (French model for all).
    ids=True adds the ids.py detectors (labelled numbers, plates, IP, postal addresses)."""
    from presidio_analyzer import AnalyzerEngine
    from presidio_analyzer.nlp_engine import NlpEngineProvider
    from presidio_analyzer.predefined_recognizers import PhoneRecognizer
    langs = list(MODELS) if multilang else ["fr"]
    nlp = NlpEngineProvider(nlp_configuration={
        "nlp_engine_name": "spacy", "models": [{"lang_code": l, "model_name": MODELS[l]} for l in langs]}).create_engine()
    an = AnalyzerEngine(nlp_engine=nlp, supported_languages=langs)
    for l in langs:
        an.registry.add_recognizer(PhoneRecognizer(supported_language=l, supported_regions=("BE", "FR", "NL")))
        if niss:
            an.registry.add_recognizer(NissRecognizer(supported_language=l))

    def analyze(text):
        lang = guess_lang(text) if multilang else "fr"
        found = [(r.start, r.end, r.entity_type) for r in an.analyze(text=text, language=lang, entities=ENTITIES)]
        return sorted(found + (ids_find(text) if ids else []))
    return cached(analyze)


if __name__ == "__main__":
    # language per message, French when unsure (the French model is the largest)
    assert guess_lang("Résume le dossier de la patiente, elle est suivie au CHU.") == "fr"
    assert guess_lang("Maak een samenvatting voor de dokter: patiënte is thuis gevallen.") == "nl"
    assert guess_lang("Please summarise the referral for the patient with chest pain.") == "en"
    assert guess_lang("OK 42") == "fr"
    assert guess_lang("Afgesproken, ik bevestig het per mail.") == "nl"
    # short French with words other languages share ("on", "a", "de", "is") stays French
    for t in ("On a vu Julie Masson hier.", "Jan Peeters a appelé.", "Marc Dupont is malade."):
        assert guess_lang(t) == "fr", (t, guess_lang(t))

    # NISS: formatted is always masked; 11 bare digits only with a valid mod-97 checksum
    rec = NissRecognizer(supported_language="fr")
    found = lambda t: [t[r.start:r.end] for r in rec.analyze(t, ["BE_NISS"])]
    assert found("NISS 51.03.12-148.37, suivi cardio") == ["51.03.12-148.37"]
    assert found("rijksregisternummer 85073003328") == ["85073003328"]
    assert found("commande 85073003329 livrée") == []

    # fail-closed check on masked text: what rules.py still sees
    assert leftover("[ID_1_0123456789012345]", ids=True) == []
    assert leftover("[PERSON_1] ([BE_NISS_1]) écrit à [EMAIL_1]") == []
    assert sorted(leftover("NISS 85.07.30-033.28, mail a@b.be, tel 0475 66 77 88")) == ["EMAIL", "NISS", "PHONE"]
    assert leftover("dossier PAT-2024-0042") == [] and leftover("dossier PAT-2024-0042", ids=True) == ["ID"]
    assert leftover("[ID_NUMBER_1] vient le 04/11/2026", ids=True) == []

    # detection is deterministic, so one analysis per distinct text; the cache key is a hash, never the text
    calls = []
    detect = cached(lambda t: calls.append(t) or [(0, 1, "PERSON")])
    assert detect("Léa") == detect("Léa") == [(0, 1, "PERSON")] and calls == ["Léa"]
    assert list(detect.cache) == [hashlib.sha256("Léa".encode()).hexdigest()], detect.cache
    print("presidio_setup self-check ok")
