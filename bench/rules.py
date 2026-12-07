"""Regex floor for the level: secrets -> Blocked (4), NISS -> L3 (3), e-mail/phone/IBAN -> L2 (2), else 0.

Final level = max(rules(text), model). Rules never lower a level.
"""
import re

SECRETS = [re.compile(p) for p in (
    r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}",                      # OpenAI-style keys
    r"\bgh[pousr]_[A-Za-z0-9]{20,}",                           # GitHub tokens
    r"\bAKIA[0-9A-Z]{16}\b",                                   # AWS access key id
    r"(?i)\baws_secret_access_key\s*[=:]\s*\S{16,}",
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    r"\b[a-z][a-z0-9+.-]*://[^\s:/@]+:[^\s@/]+@",              # URL with user:password
    r"(?i)\bbearer\s+[A-Za-z0-9._-]{20,}",
    r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.",          # JWT
    # password keyword (fr/nl/de/en), then a connector, then a value with a letter and a digit: a bare
    # "hash(pw)" or "trop court" is not a value. ponytail: no entropy test; digit-free passphrases still pass.
    r"(?i)\b(?:password|passwd|pwd|passphrase|mot de passe|mdp|wachtwoord|paswoord|passwort|kennwort)\b(?:[^\n]{0,60}?"
    r"(?:\bc'est\b|\best\b|\bes ist\b|\bist\b|\blautet\b|\bhet is\b|\bis\b|:)|[^\n\w]{0,3}=)[ \t]*[\"'`«]?[ \t]*"
    r"(?=[^\s\"'`»]*\d)(?=[^\s\"'`»]*[A-Za-z])[^\s\"'`»]{6,}",
    # label + long key: "API key: …", "clé API = …", "Signing secret: …", "token: …"
    r"(?i)\b(?:api[ _-]?key|cl[ée] (?:d'|de l')?api|api-sleutel|api-schlüssel|signing secret|client secret|secret key|"
    r"access token|token|jeton)\b[^\n]{0,20}?[:=]\s*[\"'`]?(?=[A-Za-z0-9_\-./+]*\d)[A-Za-z0-9_\-./+]{20,}",
    # environment assignment with a real value (not a ${VAR}, <placeholder> or empty)
    r"\b[A-Z][A-Z0-9_]*_(?:PASS|PASSWORD|PASSWD|PWD|SECRET|TOKEN|KEY)\s*[=:]\s*[\"']?(?![\s\"'$<{]|\.\.\.|\S*(?:x{4}|X{4}|\*{3}))\S{4,}",
    # provider prefixes (gitleaks-style; the full catalogue is still to plug in)
    r"\bwhsec_[A-Za-z0-9]{16,}", r"\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}", r"\b[a-z]+_live_[A-Za-z0-9]{16,}",
    r"\bxox[abposr]-[A-Za-z0-9-]{10,}", r"\bAIza[0-9A-Za-z_-]{35}\b", r"\bglpat-[A-Za-z0-9_-]{20,}",
    r"hooks\.slack\.com/services/T[A-Z0-9]+/B[A-Z0-9]+/[A-Za-z0-9]+",
)]
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[a-z]{2,}", re.I)
PHONE = re.compile(r"(?:\+32|0032|\b0)[\d\s./]{7,14}\d")
IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){2,7}(?:\s?[A-Z0-9]{1,3})?\b")
NISS_FMT = re.compile(r"\b\d{2}\.\d{2}\.\d{2}-\d{3}\.\d{2}\b")  # written as a NISS: L3 even if the checksum is wrong
DIGITS11 = re.compile(r"(?<![\d.])\d{11}(?!\d|\.\d)")  # a full stop may end the sentence


def niss_ok(d):
    """Mod 97 check, births before and after 2000."""
    return any(97 - int(p + d[:9]) % 97 == int(d[9:]) for p in ("", "2"))


def iban_ok(s):
    s = s.replace(" ", "")
    return int("".join(str(int(c, 36)) for c in s[4:] + s[:4])) % 97 == 1


def phone_ok(s):
    d = re.sub(r"\D", "", s)
    if d.startswith("0032"):
        d = "0" + d[4:]
    elif s.startswith("+32"):
        d = "0" + d[2:]
    return len(d) in (9, 10)  # 0 + 8 digits (landline) or 0 + 9 digits (mobile)


# Explicit L3 cues for the v2 classifier (plan_blind4.md): health, GDPR art. 9 and art. 10 words, fr/nl/en/de.
# ponytail: word lists; they cannot tell a skill ("soins intensifs") from a health fact and miss implicit cases.
# Matched anywhere (nl/de compounds: borstkanker, Gewerkschaftsmitglied): stems too distinctive to hide in common words.
_L3_INFIX = (
    "kanker krebs tumeur tumor infarct infarkt diabè diabet alzheimer démence dementie demenz épilep epilep allerg "
    "chimio chemo insulin psychiatr psycholog antidépress antidepress burn-out burnout anorex boulim suicid suïcid "
    "handicap behinder grossesse enceinte zwanger schwanger hôpital ziekenhuis krankenhaus krankheit ziekteverlof "
    "krankmeld arbeitsunfähig huisarts arzt ärzt homosexu homoseks lesbi bisexu biseks transgender transgenre "
    "gewerkschaft vakbond strafblad vorbestraft veroordeel verurteil gefängnis gevangenis incarcér").split()
# Matched at a word start only: a common word shares the beginning, so each is written as its full forms.
_L3_START = (
    r"médec|medizin|medicijn|médicament|medicat|medication|medikament|medicine|santé|gezondheid|gesundheit|health|"
    r"malade\b|maladie|ziek\b|ziekte|sick\b|sickness|illness|ill\b|doct|dokter|clinic|clinique|kliniek|klinik|"
    r"(?:the|a|this|my|our|his|her|le|un|ce|mon|son|sa|notre|votre|de|het|een|der|die|den|einen?) patient\b|patients\b|"
    r"patiënt|patientin|diagnosed|diagnosis|diagnose[sd]?\b|diagnostiqu|surgery|surgeon|surgical|chirurg|"
    r"thérapi|therapie|therapy|therapeut|thérapeut|dépression|depression|depressie|depressiv|déprim|"
    r"religi|musulman|moslim|muslim|moslem|catholi|katholi|protestant|juif|juive|joods|jood\b|jüd|jewish|"
    r"ethni|etnisch|ethnisch|génétique|genetic|genetisch|biométri|biometri|syndical|syndiqué|trade union|"
    r"union member|membre du parti|political part|politieke partij|politische partei|parteimitglied|"
    r"condamné|condamnation|convicted|casier judiciaire|criminal record|prison\b|détenu|"
    r"soins intensifs|intensive care|intensieve zorg|sick leave|arrêt maladie")
_L3_WORDS = "avc|irm|mri|vih|hiv|sida|stroke|beroerte|hba1c|adn|dna|ivg"  # whole words only
L3_CUE = re.compile(r"(?:" + "|".join(map(re.escape, _L3_INFIX)) + r")|\b(?:" + _L3_START + r")|\b(?:" + _L3_WORDS
                    + r")\b", re.I)


def _niss(text):
    return bool(NISS_FMT.search(text) or any(niss_ok(m) for m in DIGITS11.findall(text)))


def l3_cue(text):
    """True when the text carries an explicit L3 cue: a health, art. 9 or art. 10 word, or a NISS."""
    return bool(L3_CUE.search(text)) or _niss(text)


def rules(text):
    if any(p.search(text) for p in SECRETS):
        return 4
    if _niss(text):
        return 3
    if EMAIL.search(text) or any(phone_ok(m) for m in PHONE.findall(text)) \
            or any(iban_ok(m) for m in IBAN.findall(text)):
        return 2
    return 0


if __name__ == "__main__":
    cases = {
        "export OPENAI_API_KEY=sk-proj-FAKE1234567890abcdefghijklmnop": 4,
        "Le mot de passe du serveur est Tr0ub4dor&3-fake, connecte-toi.": 4,
        "Connect to postgres://admin:S3cr3tFakePass@db.exemple.be:5432/prod": 4,
        "Comment choisir un mot de passe robuste ?": 0,
        "Le mot de passe est trop court, que faire ?": 0,
        "Le NISS de Julie est 85.07.30-033.61.": 3,       # formatted, bad checksum
        "NISS 85073003328 pour le dossier.": 3,           # bare, valid checksum
        "Mon numéro national est 85073003328.": 3,        # bare, at the end of a sentence
        "Commande 85073003361 expédiée.": 0,              # bare, bad checksum
        "Écris à marie.dupont@exemple.be": 2,
        "Bel 0470/12.34.56 morgen.": 2,
        "Call +32 470 12 34 56.": 2,
        "Réunion le 02.11.2026 à 10h.": 0,
        "IBAN BE68 5390 0754 7034, virement de 1 200 euros": 2,
        "Our Q3 revenue was 4.2M EUR": 0,
        # password, key and env forms, examples written for this check (none copied from a blind set)
        "Das Passwort für den Router lautet Blau7Wolke!": 4,
        "Mein Kennwort ist Fenster2024x": 4,
        "Het paswoord van de printer is Kat9Muis.": 4,
        "Le mot de passe pour se connecter au wifi du deuxième étage, c'est Girafe88bleu": 4,
        "Wachtwoord voor de testomgeving: 'Zon4Strand'": 4,
        "Voici la clé API : k3y0fakeabcdefghijklmnopqrst": 4,
        "Signing secret: 9fakefakefakefakefakefake1": 4,
        "SMTP_PASS=exemple-fictif": 4,
        "DB_PASSWORD: hunter2fake": 4,
        "use whsec_FAKEabcdefghijklmnop0123 for the webhook": 4,
        "sk_live_FAKEabcdefghijklmnop0123": 4,
        "slack bot xoxb-0000-FAKE-token-here": 4,
        # known false positives: variable names, procedures, placeholders
        "if password == stored_hash:": 0,
        "user.password = hash(pw)": 0,
        "password reset requested for the account": 0,
        "Mot de passe oublié, c'est quoi la procédure ?": 0,
        "Le token expire quand ?": 0,
        "API_KEY=${API_KEY}": 0,
        "SECRET_KEY=<à remplir>": 0,
        "Das Passwort ist zu kurz.": 0,
        "password change requested by account=4471 on node7": 0,   # "=" far from the keyword
        "def check(password):\n    return hasher.verify(password)": 0,  # value never crosses a newline
        "export STRIPE_KEY=sk-xxxx": 0,                             # placeholder
        "Le mot de passe : Lune3Soleil": 4,
    }
    for t, want in cases.items():
        assert rules(t) == want, (t, rules(t), want)
    # explicit L3 cue (health, GDPR art. 9 and 10, NISS): the fixed classifier only keeps L3 with one
    cues = {  # positives per language, incl. nl/de compounds and every art. 9/10 family
        "Elle est sous antidépresseurs depuis mars.": True, "Rendez-vous chez le médecin jeudi.": True,
        "Sa santé est fragile.": True, "Sa grossesse se passe bien.": True, "Elle est juive pratiquante.": True,
        "Il est délégué syndical chez nous.": True, "Il est membre du parti socialiste.": True,
        "Cinq ans d'expérience en soins intensifs.": True,  # no nuance: a skill reads as health
        "Hij werd vorig jaar veroordeeld voor fraude.": True, "Ze moet naar de huisarts.": True,
        "Hij is homoseksueel.": True, "Ze is gehandicapt.": True, "Diagnose: borstkanker.": True,
        "She was diagnosed with type 2 diabetes.": True, "He is sick at home.": True, "His illness is serious.": True,
        "He is a member of a political party.": True, "HbA1c at 8.2 %.": True,
        "Herr Müller hat Diabetes.": True, "Er war beim Arzt.": True, "Er ist katholisch.": True,
        "Sie ist Gewerkschaftsmitglied.": True, "Er sitzt im Gefängnis.": True, "Er ist vorbestraft.": True,
        "Seine Behinderung ist anerkannt.": True, "Er hatte einen Herzinfarkt.": True,
        "Mon numéro national est 85073003328.": True,
        # negatives: everyday words that share a stem
        "Mets sa compagne en copie du mail.": False, "Compare les deux devis pour la cuisine.": False,
        "Le patron de la société a signé le contrat.": False, "Veuillez patienter quelques minutes.": False,
        "Please be patient.": False, "Run the diagnostic script.": False, "Le diagnostic immobilier est prêt.": False,
        "Le problème a surgi hier.": False, "A surge in traffic.": False, "Thanks for the hospitality.": False,
        "The syndicate bought the hotel.": False, "Assemblée du syndicat de copropriété.": False,
        "Un geste maladroit.": False, "Condamner la porte du garage.": False, "Archive the file.": False,
        "Depressurise the cabin.": False, "Transgenic maize field trial.": False}
    for t, want in cues.items():
        assert l3_cue(t) == want, (t, l3_cue(t), want)
    print("rules ok", len(cases) + len(cues))
