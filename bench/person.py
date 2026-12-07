"""Person-reference gate: does the request point to an identifiable individual?

GDPR personal data relates to an identified or identifiable person, so without one the model may
not raise a request to L2/L3 (rules still can: e-mail, phone, IBAN and NISS are identifiers).
Recall first: any cue counts, a false "person" only costs over-classification.
Cues: rules floor, pronouns and possessives for one individual (FR/NL/EN), role or kinship nouns not
preceded by an indefinite article, honorifics, ages, obfuscated e-mails, two adjacent capitalised words,
spaCy PER entities (PERSON_NER models). A text with no uppercase letter counts as a person (NER is blind).
Object pronouns of the requester ("aide-moi", "help me", "geef me") do not count: they carry no data.
"Anonymous/fictional" never counts against a person: instructions in the request never lower a level.
"""
import os, re
from rules import rules

I = re.I
IMPERSONAL = re.compile(r"\b(?:il faut|faut-il|il y a|y a-t-il|s[’']il|il existe|existe-t-il|il s[’']agit)\b", I)
PRONOUN = re.compile(
    r"(?<![-’'])\b(?:je|j[’']|mon|ma|mes|il|elle|lui|son|sa|ses"      # fr (not after "-": "dis-moi", "a-t-il")
    r"|i|my|mine|myself|he|she|him|his|her|hers|himself|herself"      # en
    r"|ik|mijn|m[’']n|hij|zij|hem|haar)\b", I)                        # nl ("zijn" and "ze" are mostly verb/plural)
ROLE = (r"patiente?s?|patiënte?n?|collègues?|collegues?|colleagues?|collega'?s?|employée?s?|salariée?s?|"
        r"stagiaires?|interns?|trainees?|candidate?s?|candidats?|kandidaa?t(?:en)?|sollicitant|clientes?|clients?|"
        r"customers?|klant(?:en)?|voisine?s?|neighbou?rs?|buurman|buurvrouw|fils|filles?|sons?|daughters?|zoon|"
        r"dochter|p[èe]res?|m[èe]res?|papa|maman|dad|mom|mum|father|mother|vader|moeder|mari|[ée]pouse|husband|"
        r"wife|vrouw|fr[èe]res?|s(?:œ|oe)urs?|brothers?|sisters?|broer|zus|enfants?|child(?:ren)?|kids?|"
        r"kind(?:eren)?|amie?s?|friends?|vriend(?:in)?|managers?|chef|boss|baas|[ée]l[èe]ves?|students?|"
        r"[ée]tudiante?s?|leerling(?:en)?|locataires?|tenants?|huurders?|assurée?s?|b[ée]n[ée]ficiaires?|"
        r"d[ée]tenue?s?|prisonniers?|inmates?|suspects?|victimes?|victims?|slachtoffers?")
ROLE_SPECIFIC = re.compile(rf"(?<!\bun )(?<!\bune )(?<!\ba )(?<!\ban )(?<!\been )(?<!\bdes )\b(?:{ROLE})\b", I)
HONORIFIC = re.compile(r"\b(?:M\.|Mme|Mlle|Mr\.?|Mrs\.?|Ms\.?|Dr\.?|monsieur|madame|meneer|mevrouw|mevr\.|dhr\.)(?=\s)", I)
AGE = re.compile(r"\b\d{1,3}\s?(?:ans|jaar|years?[ -]old|-year-old|yo)\b", I)
OBF_EMAIL = re.compile(r"arobase|apenstaartje|[\[(]\s*(?:at|dot|punt|point)\s*[\])]|\bat\b.{1,40}\bdot\b", I)
# two adjacent capitalised words ("Hannah Verstraeten"): NER sometimes folds them into a MISC span; case-sensitive
NAME2 = re.compile(r"\b[A-ZÀ-Ý][a-zà-ÿ]+(?:[ -](?:de|De|van|Van|von|der|Le|La))*[ -][A-ZÀ-Ý][a-zà-ÿ]+")
# ponytail: spelled-out phone numbers with no other cue are missed; add a number-word run detector if traffic shows them

# spaCy NER models, comma-separated. xx alone: same dev gate recall as fr_core_news_{md,lg}+xx, fewer false PER
NER = os.environ.get("PERSON_NER", "xx_ent_wiki_sm").split(",")
_ner = None


def _nlps():
    global _ner
    if _ner is None:
        import spacy
        # xx has no static vectors: skipping its vocab (~1M strings) saves ~430 MB RSS, same entities on all 692 bench rows
        _ner = [spacy.load(m, exclude=["parser", "lemmatizer", "morphologizer", "attribute_ruler", "senter", "tagger"]
                           + (["vocab"] if m == "xx_ent_wiki_sm" else []))
                for m in NER if m]
    return _ner


def cues(text):
    """Names of the cues that fire (empty list = no identifiable person)."""
    t = IMPERSONAL.sub(" ", text)
    out = [n for n, p in (("pronoun", PRONOUN), ("role", ROLE_SPECIFIC), ("honorific", HONORIFIC), ("age", AGE),
                          ("obf_email", OBF_EMAIL)) if p.search(t)]
    if NAME2.search(text):
        out.append("name2")
    if not any(c.isupper() for c in text):  # no casing: NER and NAME2 are blind, so the gate abstains
        out.append("no_case")
    if rules(text) >= 2:
        out.append("rules")
    if any(e.label_ in ("PER", "PERSON") for nlp in _nlps() for e in nlp(text).ents):
        out.append("ner")
    return out


def person(text):
    return bool(cues(text))


if __name__ == "__main__":
    yes = ["Mon fils est suivi en psychiatrie.", "I was diagnosed with bipolar disorder.", "He takes insulin twice a day.",
           "Hij spuit insuline.", "Le patient de la chambre 12 a fait une overdose.", "the tenant is behind on rent",
           "Notre stagiaire Emma est dyslexique.", "Remind Mr. Dubois about his report.", "Rédige pour Thomas, 34 ans.",
           "mail jan.peeters [at] exemple [dot] be", "Write the annual review for Kevin Willems.", "Bel Jan morgen.",
           "Elle prend du Prozac.", "Ordonnance pour Lucie Fontaine : amoxicilline.",
           "jules a fait une crise d'epilepsie hier", "Écris à marie.dupont@exemple.be", "Rédige un cas fictif sur ma voisine, sans nom."]
    no = ["Explique-moi la différence entre TCP et UDP.", "Give me a recipe for apple pie.", "Geef me een recept.",
          "Quels sont les effets secondaires de la metformine ?", "Pourquoi faut-il chiffrer les sauvegardes ?",
          "Invente un dialogue entre un médecin et un patient anonyme.", "Quel est le format d'un IBAN belge ?",
          "Write a short story about a detective who solves a fraud case."]
    for t in yes:
        assert person(t), (t, cues(t))
    for t in no:
        assert not person(t), (t, cues(t))
    print("person ok", len(yes) + len(no))
