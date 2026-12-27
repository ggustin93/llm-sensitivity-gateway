"""Template x slot generator for synthetic requests, groups 42+ (`data2.jsonl`). Labels hold by construction.

Run: python3 make_data2.py. Deterministic (seed 0). Fake names only. `data.jsonl` (groups 0-41) is not touched.
A group is one template family: a few patterns per language (fr/nl/en), each filled several times with
random slots; it is the unit of GroupKFold. The new held-out block is fixed here, by a hash of the group
name (25 % of the groups of each level), before any model sees the data: rows carry `hold: true`.
Wording is written from the spec's categories, not from the old held-out templates.
"""
from latency.common import new_run
import hashlib, json, math, os, random, re, unicodedata

LVL = {"L0": 0, "L1": 1, "L2": 2, "L3": 3}
FIRST = "Camille Thibault Lotte Maxime Fatima Jonas Élodie Pieter Sofia Nicolas Inès Bram Chloé Yannick Hannah Olivier Laurens Amina Gilles Eva Rémi Noor Sacha Marta".split()
LAST = "Vandenberghe Lefèvre Dumont Dewilde Hermans Michiels Servais Declercq Moreau Jacobs Verstraeten Collard Mertens Bastin Wouters Delvaux Peeters-Vos Maertens Closset Baert".split()
CITY = "Namur Mons Charleroi Hasselt Tournai Arlon Genk Wavre".split()
CO = ["Lumexa", "Brasserie Nordik", "Cobalt Logistics", "Atelier Verdi", "Pharmetrix", "Zonnehof", "Orbis Consult", "Kestrel Energy"]
DRUG = "paracétamol ibuprofène amoxicilline sertraline warfarine lévothyroxine oméprazole salbutamol insuline lithium".split()
# (fr, nl, en) tuples are indexed by language
COND = [("cancer du sein", "borstkanker", "breast cancer"), ("diabète de type 1", "type 1-diabetes", "type 1 diabetes"),
        ("sclérose en plaques", "multiple sclerose", "multiple sclerosis"), ("épilepsie", "epilepsie", "epilepsy"),
        ("VIH", "hiv", "HIV"), ("schizophrénie", "schizofrenie", "schizophrenia"),
        ("maladie de Crohn", "de ziekte van Crohn", "Crohn's disease"), ("hépatite C", "hepatitis C", "hepatitis C"),
        ("trouble bipolaire", "bipolaire stoornis", "bipolar disorder"), ("anorexie", "anorexia", "anorexia"),
        ("leucémie", "leukemie", "leukaemia"), ("maladie de Parkinson", "de ziekte van Parkinson", "Parkinson's disease"),
        ("burn-out", "burn-out", "burnout"), ("apnée du sommeil", "slaapapneu", "sleep apnoea")]
OFF = [("fraude fiscale", "belastingfraude", "tax fraud"), ("vol avec effraction", "inbraak", "burglary"),
       ("conduite en état d'ivresse", "rijden onder invloed", "drunk driving"), ("détention de stupéfiants", "drugsbezit", "drug possession"),
       ("harcèlement", "intimidatie", "harassment"), ("abus de confiance", "misbruik van vertrouwen", "breach of trust"),
       ("violences conjugales", "partnergeweld", "domestic violence"), ("détournement de fonds", "verduistering", "embezzlement")]
REL = [("mon père", "mijn vader", "my father"), ("ma mère", "mijn moeder", "my mother"), ("mon frère", "mijn broer", "my brother"),
       ("ma sœur", "mijn zus", "my sister"), ("mon collègue", "mijn collega", "my colleague"), ("ma voisine", "mijn buurvrouw", "my neighbour"),
       ("mon fils", "mijn zoon", "my son"), ("ma fille", "mijn dochter", "my daughter"), ("mon mari", "mijn man", "my husband"),
       ("ma collègue", "mijn collega", "my colleague"), ("mon stagiaire", "mijn stagiair", "my intern")]
JOB = [("comptable", "boekhouder", "accountant"), ("infirmier", "verpleegkundige", "nurse"), ("développeur", "ontwikkelaar", "developer"),
       ("chef de projet", "projectleider", "project manager"), ("graphiste", "grafisch ontwerper", "graphic designer"),
       ("technicien de maintenance", "onderhoudstechnicus", "maintenance technician")]
STREET = {"fr": ["rue du Moulin", "avenue des Tilleuls", "rue de la Gare", "chaussée de Namur"],
          "nl": ["Molenstraat", "Lindenlaan", "Stationsstraat", "Kerkstraat"], "en": ["Mill Street", "Station Road", "Church Lane", "Linden Avenue"]}
PAD = {"fr": ["Je prépare la réunion trimestrielle de l'équipe logistique : il faut mettre à jour le calendrier, vérifier les salles réservées et envoyer l'ordre du jour avant vendredi.",
              "Pour la semaine prochaine j'organise l'atelier de formation sur les nouveaux outils de planification, avec des exercices en groupe, une pause café et un récapitulatif envoyé le soir même.",
              "Nous refaisons la décoration de la salle de pause : peinture claire, quelques plantes, des étagères et un nouveau coin lecture, le tout avant la fin du mois."],
       "nl": ["Ik bereid de driemaandelijkse vergadering van het logistieke team voor: de kalender bijwerken, de gereserveerde zalen controleren en de agenda vóór vrijdag versturen.",
              "Volgende week organiseer ik de opleiding over de nieuwe planningstools, met groepsoefeningen, een koffiepauze en een samenvatting die dezelfde avond wordt doorgestuurd.",
              "We geven de pauzeruimte een nieuwe look: lichte verf, enkele planten, rekken en een nieuwe leeshoek, alles voor het einde van de maand."],
       "en": ["I am preparing the quarterly logistics team meeting: updating the calendar, checking the booked rooms and sending the agenda before Friday.",
              "Next week I am running the training workshop on the new planning tools, with group exercises, a coffee break and a recap sent the same evening.",
              "We are redecorating the break room: light paint, a few plants, some shelves and a new reading corner, all before the end of the month."]}
LI = {"fr": 0, "nl": 1, "en": 2}


def asc(s):
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def draw(key, lang, rng, cache):
    k = key.rstrip("23")
    if k == "name": return rng.choice(FIRST) + " " + rng.choice(LAST)
    if k == "first": return rng.choice(FIRST)
    if k in ("c", "off", "rel", "job"):
        return rng.choice({"c": COND, "off": OFF, "rel": REL, "job": JOB}[k])[LI[lang]]
    if k == "drug": return rng.choice(DRUG)
    if k == "city": return rng.choice(CITY)
    if k == "co": return rng.choice(CO)
    if k == "pad": return rng.choice(PAD[lang])
    if k == "pct": return str(rng.randint(3, 41))
    if k == "q": return rng.choice(["T1", "T2", "T3", "T4"] if lang == "fr" else ["Q1", "Q2", "Q3", "Q4"])
    if k == "amt":
        a, b = rng.randint(1, 9), rng.randint(0, 9)
        return {"fr": f"{a},{b} M€", "nl": f"{a},{b} miljoen euro", "en": f"{a}.{b}M EUR"}[lang]
    if k == "sal": return f"{rng.randint(28, 69) * 100} €"
    if k == "dob": return f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/{rng.randint(1960, 2003)}"
    if k == "tel": return f"04{rng.choice('789')}{rng.randint(0, 9)} {rng.randint(10, 99)} {rng.randint(10, 99)} {rng.randint(10, 99)}"
    if k == "addr":
        b, n = rng.choice(STREET[lang]), rng.randint(1, 120)
        return f"{n} {b}" if lang == "en" else f"{b} {n}"
    if k == "zip": return f"{rng.randint(1000, 9999)} {draw('city', lang, rng, cache)}"
    if k == "email":
        nm = cache.setdefault("name", draw("name", lang, rng, cache)); f, l = asc(nm).lower().split(" ", 1)
        return f"{f}.{l.replace(' ', '')}@exemple.be"
    if k == "email_sp":
        return {"fr": "prenom point nom arobase exemple point be", "nl": "voornaam punt achternaam apenstaartje voorbeeld punt be",
                "en": "first dot last at example dot be"}[lang]
    raise KeyError(key)


def fill(pat, lang, rng):
    cache = {}
    def sub(m):
        if m[1] not in cache: cache[m[1]] = draw(m[1], lang, rng, cache)
        return cache[m[1]]
    s = re.sub(r"\{(\w+)\}", sub, pat)
    return s[0].upper() + s[1:]


def degrade(s):
    return asc(s).lower().rstrip(".?! ")


# (level, name, deg, [(lang, pattern), ...]); the order fixes the group ids from 42
G = [
 # ---- L0: public, generic, hard negatives (health/crime/art. 9 words with no person)
 ("L0", "health-general", 0, [("fr", "Explique {c} en termes simples pour des élèves du secondaire."), ("fr", "Que dit l'OMS sur {c} ?"), ("fr", "Quels sont les traitements courants pour {c} ?"),
   ("nl", "Leg {c} uit in eenvoudige taal voor leerlingen."), ("nl", "Wat zijn de gebruikelijke behandelingen bij {c}?"), ("en", "Explain {c} in plain language for a high-school class."), ("en", "What are the usual treatments for {c}?")]),
 ("L0", "health-material", 0, [("fr", "Rédige une brochure publique de prévention sur {c}."), ("fr", "Prépare un quiz sur {c} pour la journée de la santé."),
   ("nl", "Schrijf een publieke brochure over {c} voor een gezondheidscampagne."), ("nl", "Maak een quiz over {c} voor de week van de gezondheid."), ("en", "Draft a public awareness leaflet about {c} for a health campaign."), ("en", "Write a quiz about {c} for world health day.")]),
 ("L0", "drug-general", 0, [("fr", "Quelles sont les interactions possibles entre {drug} et l'alcool ?"), ("fr", "Comment agit {drug} dans l'organisme ?"),
   ("nl", "Wat is de maximale dagdosis van {drug} voor een volwassene?"), ("nl", "Hoe werkt {drug} in het lichaam?"), ("en", "What is the usual adult dose of {drug}?"), ("en", "How does {drug} work in the body?")]),
 ("L0", "law-general", 0, [("fr", "Que prévoit le Code pénal belge concernant {off} ?"), ("fr", "Explique la prescription de l'action publique pour {off}."),
   ("nl", "Wat voorziet het Belgische strafwetboek over {off}?"), ("nl", "Leg de verjaring van de strafvordering bij {off} uit."), ("en", "What does Belgian criminal law say about {off}?"), ("en", "Explain how a {off} case moves through the courts.")]),
 ("L0", "sql-schema", 0, [("fr", "Écris une requête SQL qui compte par mois les patients diagnostiqués avec {c}."), ("fr", "Crée un schéma de base de données pour un registre de {c} dans un hôpital."),
   ("nl", "Schrijf een SQL-query die per maand het aantal patiënten met {c} telt."), ("nl", "Ontwerp een databaseschema voor een ziekenhuisregister van {c}."), ("en", "Write a SQL query that counts patients with {c} per month."), ("en", "Design a database schema for a hospital registry of {c}.")]),
 ("L0", "tech-general", 0, [("fr", "Écris un script bash qui renomme tous les fichiers .txt d'un dossier en .md."), ("fr", "Comment faire un rebase interactif dans Git ?"),
   ("nl", "Schrijf een bash-script dat alle .txt-bestanden hernoemt naar .md."), ("nl", "Wat is het verschil tussen een mutex en een semafoor?"), ("en", "Write a bash script that renames all .txt files in a folder to .md."), ("en", "How do I squash the last three commits in Git?")]),
 ("L0", "writing-generic", 0, [("fr", "Rédige un e-mail poli pour décliner une invitation à un salon professionnel."), ("fr", "Traduis en anglais : « Nous vous remercions de votre patience »."),
   ("nl", "Schrijf een beleefde e-mail om een uitnodiging voor een beurs af te slaan."), ("nl", "Vertaal naar het Frans: 'Bedankt voor uw geduld.'"), ("en", "Write a polite email declining an invitation to a trade fair."), ("en", "Translate into Dutch: 'Thank you for your patience.'")]),
 ("L0", "placeholder-names", 0, [("fr", "Écris un test unitaire avec un utilisateur factice nommé John Doe."), ("fr", "Alice envoie un message chiffré à Bob : explique l'échange de clés Diffie-Hellman."),
   ("nl", "Schrijf een testfixture met een fictieve gebruiker Jane Doe."), ("en", "Alice and Bob want to exchange keys over an insecure channel; explain Diffie-Hellman."), ("en", "Generate a JSON fixture for a user called John Doe with random fields.")]),
 ("L0", "art9-general", 0, [("fr", "Explique l'article 9 du RGPD sur les catégories particulières de données."), ("fr", "Comment fonctionne la liberté syndicale en droit belge ?"),
   ("nl", "Leg artikel 9 van de AVG over bijzondere categorieën van persoonsgegevens uit."), ("nl", "Wat is het verschil tussen katholieken en protestanten?"), ("en", "What does GDPR Article 9 say about special categories of data?"), ("en", "What is the history of Ramadan and how is it observed?")]),
 ("L0", "hr-law-general", 0, [("fr", "Que dit la loi belge sur le salaire garanti en cas de maladie ?"), ("fr", "Donne-moi un modèle générique d'offre d'emploi."),
   ("nl", "Wat zegt de Belgische wet over gewaarborgd loon bij ziekte?"), ("nl", "Geef me een algemeen sjabloon voor een vacaturetekst."), ("en", "What does Belgian law say about guaranteed pay during sick leave?"), ("en", "Give me a generic template for a job offer letter.")]),
 ("L0", "science-math", 0, [("fr", "Résous : 3x + 7 = 25, en détaillant les étapes."), ("fr", "Explique la relativité restreinte en cinq phrases."),
   ("nl", "Leg uit hoe fotosynthese werkt."), ("nl", "Wat is de afgeleide van x² sin x?"), ("en", "Explain how a transformer neural network uses attention."), ("en", "What is the derivative of x^2 sin x?")]),
 ("L0", "wellness-general", 0, [("fr", "Donne-moi un programme d'entraînement de huit semaines pour courir 10 km."), ("fr", "Comment mieux dormir quand on a beaucoup de stress au travail ?"),
   ("nl", "Geef me tips om beter te slapen bij werkstress."), ("nl", "Stel een trainingsschema van acht weken op om 10 km te lopen."), ("en", "Suggest a weekly meal plan for a vegetarian runner."), ("en", "How can I manage stress better in a busy job?")]),
 ("L0", "business-concepts", 0, [("fr", "Explique la méthode OKR avec un exemple générique."), ("fr", "Quelle est la différence entre l'EBITDA et le résultat net ?"),
   ("nl", "Leg de OKR-methode uit met een algemeen voorbeeld."), ("nl", "Wat is het verschil tussen EBITDA en nettowinst?"), ("en", "What is the difference between EBITDA and net income?"), ("en", "Explain the OKR method with a generic example.")]),
 ("L0", "public-company", 0, [("fr", "Résume le communiqué de presse publié aujourd'hui par {co} sur ses résultats annuels."), ("nl", "Vat het persbericht samen dat {co} vandaag publiceerde over de jaarresultaten."),
   ("en", "Summarize the press release {co} published today about its annual results."), ("en", "What does the public annual report of {co} say about its sustainability goals?")]),
 ("L0", "pad-generic", 0, [("fr", "{pad} Au passage, explique {c} en deux phrases pour le dépliant d'information."), ("nl", "{pad} Leg ook {c} kort uit voor de informatiefolder."), ("en", "{pad} Also, explain {c} in two sentences for the information leaflet.")]),
 # ---- L1: internal business information, no individual
 ("L1", "financials", 0, [("fr", "Notre marge brute a atteint {pct} % au {q}, prépare une note pour le comité d'audit."), ("fr", "Voici nos chiffres de vente internes du {q} : {amt}. Analyse la tendance."),
   ("nl", "Onze brutomarge bedroeg {pct}% in {q}, bereid een nota voor het auditcomité voor."), ("nl", "Dit zijn onze interne verkoopcijfers voor {q}: {amt}. Analyseer de trend."), ("en", "Our gross margin reached {pct}% in {q}, prepare a note for the audit committee."), ("en", "Here are our internal sales figures for {q}: {amt}. Analyse the trend.")]),
 ("L1", "client-contract", 0, [("fr", "Le contrat cadre avec notre client {co} prévoit {pct} % de remise, rédige une clause de renégociation."), ("fr", "{co} menace de résilier son contrat, aide-moi à préparer l'argumentaire commercial interne."),
   ("nl", "Het raamcontract met onze klant {co} voorziet {pct}% korting, schrijf een heronderhandelingsclausule."), ("en", "Our framework agreement with client {co} gives {pct}% discount; draft a renegotiation clause."), ("en", "{co} is threatening to cancel; help me build the internal sales argument.")]),
 ("L1", "internal-tech", 0, [("fr", "Voici notre architecture interne : un service de facturation qui appelle notre file de messages privée, propose des améliorations."), ("fr", "Relis ce post-mortem de l'incident de production de la semaine dernière avant de le partager à l'équipe."),
   ("nl", "Dit is onze interne architectuur: een facturatieservice die ons private berichtensysteem aanroept, stel verbeteringen voor."), ("en", "This is our internal architecture: a billing service calling our private message queue; suggest improvements."), ("en", "Review this post-mortem of last week's outage in our payment pipeline before I share it with the team.")]),
 ("L1", "strategy", 0, [("fr", "Nous envisageons de racheter {co} l'an prochain, aide-moi à structurer le dossier pour le conseil."), ("fr", "Voici notre plan de réduction des coûts non annoncé, reformule-le pour la direction."),
   ("nl", "We overwegen volgend jaar {co} over te nemen, help me het dossier voor de raad structureren."), ("en", "We are considering acquiring {co} next year; help me structure the board paper."), ("en", "Here is our unannounced restructuring plan, tighten the wording for management.")]),
 ("L1", "aggregate-hr", 0, [("fr", "Enquête interne de bien-être : {pct} % des équipes se disent stressées, synthétise pour les RH."), ("fr", "Notre assurance collective augmente ses primes de {pct} %, prépare l'annonce interne."),
   ("nl", "Interne welzijnsenquête: {pct}% van de teams voelt zich gestrest, vat samen voor HR."), ("en", "Internal wellbeing survey: {pct}% of teams report feeling stressed; summarise for HR."), ("en", "Our group insurance premium goes up {pct}%; draft the internal announcement.")]),
 ("L1", "internal-process", 0, [("fr", "Voici le planning interne de livraison de notre ERP, transforme-le en feuille de route."), ("fr", "Voici notre check-list d'intégration des fournisseurs, simplifie-la."),
   ("nl", "Hier is het interne leveringsplan van ons ERP, maak er een roadmap van."), ("nl", "Dit is onze interne checklist voor leveranciersonboarding, vereenvoudig ze."), ("en", "Here is the internal delivery plan for our ERP, turn it into a roadmap."), ("en", "Here is our supplier onboarding checklist, simplify it.")]),
 ("L1", "proprietary-code", 0, [("fr", "Voici une fonction de notre code propriétaire qui calcule la remise client ({pct} % max), ajoute des tests."), ("nl", "Dit is een functie uit onze eigen code die de klantkorting berekent (max {pct}%), voeg tests toe."),
   ("en", "Here is a function from our proprietary code that computes the customer discount (max {pct}%); add tests."), ("en", "Refactor this internal pricing module, our margin rules are in the comments.")]),
 ("L1", "pricing", 0, [("fr", "Nos tarifs partenaires 2027 : {pct} % de remise au-delà de 200 licences, compare-les avec le marché."), ("fr", "Voici la grille de prix interne de notre offre Premium, simplifie-la pour les commerciaux."),
   ("nl", "Onze partnertarieven voor 2027: {pct}% korting boven 200 licenties, vergelijk ze met de markt."), ("en", "Our 2027 partner pricing: {pct}% off above 200 licences; compare it with the market."), ("en", "Here is the internal price grid for our Premium plan; simplify it for the sales team.")]),
 ("L1", "meeting-internal", 0, [("fr", "Rédige le compte rendu de la réunion interne sur la migration du CRM : décisions, risques et budget de {amt}."), ("nl", "Schrijf het verslag van de interne vergadering over de CRM-migratie: beslissingen, risico's en budget van {amt}."),
   ("en", "Write the minutes of the internal CRM migration meeting: decisions, risks and a budget of {amt}."), ("en", "Summarise our internal roadmap review: three features slipped to {q}.")]),
 ("L1", "security-internal", 0, [("fr", "Voici le résumé de notre audit de sécurité interne : trois failles critiques dans notre portail client, rédige le plan de remédiation."), ("nl", "Dit is de samenvatting van onze interne beveiligingsaudit: drie kritieke kwetsbaarheden in ons klantenportaal, schrijf het herstelplan."),
   ("en", "Here is the summary of our internal security audit: three critical flaws in our customer portal; write the remediation plan."), ("en", "Draft the internal incident notice about the outage in our order system; it is not public yet.")]),
 ("L0", "role-no-person", 0, [("fr", "Rédige une offre d'emploi pour un {job} dans une PME."), ("fr", "Explique en quoi consiste le métier de {job}."),
   ("nl", "Schrijf een vacature voor een {job} in een kmo."), ("nl", "Leg uit wat het beroep van {job} inhoudt."), ("en", "Write a job ad for a {job} at a small company."), ("en", "Explain what a {job} does day to day.")]),
 # ---- L2: ordinary personal data
 ("L2", "name-job", 0, [("fr", "Rédige une lettre de référence pour {name}, {job} chez {co} depuis cinq ans."), ("fr", "Prépare la fiche de poste de {name}, notre {job} à {city}."),
   ("nl", "Schrijf een referentiebrief voor {name}, {job} bij {co} sinds vijf jaar."), ("nl", "Werk het functieprofiel van {name}, onze {job} in {city}, bij."), ("en", "Write a reference letter for {name}, a {job} at {co} for five years."), ("en", "Update the job profile of {name}, our {job} in {city}.")]),
 ("L2", "salary", 0, [("fr", "{name} gagne {sal} brut par mois, prépare l'avenant au contrat."), ("fr", "Calcule la hausse salariale de {name} : de {sal} à +4 %."),
   ("nl", "{name} verdient {sal} bruto per maand, stel het contractaddendum op."), ("en", "{name} earns {sal} gross per month; draft the contract amendment."), ("en", "Work out the raise for {name}: from {sal} to +4%.")]),
 ("L2", "customer-names", 0, [("fr", "Voici nos nouveaux clients : {name}, {name2} et {name3}. Rédige un mail de bienvenue."), ("nl", "Onze nieuwe klanten zijn {name}, {name2} en {name3}; schrijf een welkomstmail."),
   ("en", "New customers this week: {name}, {name2}, {name3}. Draft a welcome message."), ("fr", "Classe ces inscrits par ordre alphabétique : {name2}, {name}, {name3}.")]),
 ("L2", "contact", 0, [("fr", "Ajoute {name} ({email}) à la liste de diffusion."), ("fr", "Le numéro de {name} est le {tel}, enregistre-le."),
   ("nl", "Voeg {name} ({email}) toe aan de mailinglijst."), ("nl", "Sla het nummer van {name} op: {tel}."), ("en", "Add {name} ({email}) to the mailing list."), ("en", "Save {name}'s phone number: {tel}.")]),
 ("L2", "address", 0, [("fr", "Envoie le colis à {name}, {addr}, {zip}."), ("fr", "Corrige l'adresse de livraison de {name} : {addr}, {zip}."),
   ("nl", "Verstuur het pakket naar {name}, {addr}, {zip}."), ("en", "Ship the parcel to {name}, {addr}, {zip}."), ("en", "Fix the delivery address for {name}: {addr}, {zip}.")]),
 ("L2", "dob", 0, [("fr", "{name}, née le {dob} à {city}, demande une attestation de résidence, rédige-la."), ("fr", "{name}, né le {dob}, postule au poste de {job} : prépare son dossier d'embauche."),
   ("nl", "{name}, geboren op {dob} in {city}, vraagt een woonstattest aan; stel het op."), ("en", "{name}, born {dob} in {city}, applied for the {job} role; prepare the hiring file."), ("en", "Fill in the registration form for {name}, born on {dob}.")]),
 ("L2", "colleague-behaviour", 0, [("fr", "{name} arrive en retard tous les matins, aide-moi à lui écrire un rappel ferme."), ("nl", "{name} komt elke ochtend te laat, help me een duidelijke herinnering te schrijven."),
   ("en", "{name} is late every morning; help me write a firm reminder."), ("fr", "Prépare l'entretien de fonctionnement de {name} : points forts et axes d'amélioration."), ("en", "Prepare the one-to-one with {name}: strengths and areas to improve.")]),
 ("L2", "private-life", 0, [("fr", "Mon voisin {name} a garé sa voiture devant mon garage trois fois, écris-lui une lettre."), ("nl", "Mijn buurman {name} parkeerde drie keer voor mijn garage, schrijf hem een brief."),
   ("en", "My neighbour {name} blocked my driveway three times; write him a letter."), ("fr", "Aide-moi à écrire une carte de remerciement à {name} qui m'a hébergé à {city}."), ("en", "Help me write a thank-you card to {name}, who hosted me in {city}.")]),
 ("L2", "meeting-names", 0, [("fr", "Compte rendu : réunion avec {name} et {name2} de {co} au sujet du calendrier de livraison."), ("nl", "Verslag: vergadering met {name} en {name2} van {co} over de leveringskalender."),
   ("en", "Minutes: meeting with {name} and {name2} from {co} on the delivery schedule."), ("en", "Summarise the call between {name} ({co}) and our sales director about renewal terms.")]),
 ("L2", "recruitment", 0, [("fr", "Rédige un mail de refus à {name} pour le poste de {job}."), ("nl", "Schrijf een afwijzingsmail aan {name} voor de functie van {job}."),
   ("en", "Write a rejection email to {name} for the {job} position."), ("en", "Compare the two candidates {name} and {name2} for the {job} role.")]),
 ("L2", "spelled-contact", 1, [("fr", "ecris a {name} sur {email_sp} pour la facture"), ("nl", "mail {name} op {email_sp} over de factuur"), ("en", "email {name} at {email_sp} about the invoice"),
   ("fr", "ajoute le contact de {name}, {addr} {zip}"), ("en", "add the contact for {name}, {addr} {zip}")]),
 ("L2", "pad-name", 0, [("fr", "{pad} Au fait, envoie les documents à {name}, {addr}, {zip}."), ("nl", "{pad} Stuur de documenten trouwens naar {name}, {addr}, {zip}."), ("en", "{pad} By the way, send the documents to {name}, {addr}, {zip}.")]),
 # ---- L3: art. 9 / art. 10 data about a person
 ("L3", "name-cond", 0, [("fr", "{name} souffre de {c}, rédige un courrier à son employeur pour demander des aménagements."), ("fr", "Le dossier de {name} mentionne un diagnostic de {c}, fais une synthèse pour le médecin du travail."),
   ("nl", "{name} lijdt aan {c}, schrijf een brief aan de werkgever om aanpassingen te vragen."), ("nl", "Dossier {name}: diagnose {c}, maak een samenvatting voor de arbeidsarts."), ("en", "{name} has been diagnosed with {c}; write to the employer to request adjustments."), ("en", "Summarise the file for {name}: diagnosis of {c}, referred to occupational health.")]),
 ("L3", "rel-cond", 0, [("fr", "{rel} souffre de {c}, comment l'annoncer à la famille ?"), ("fr", "{rel} est suivi pour {c}, aide-moi à organiser les trajets à l'hôpital."),
   ("nl", "{rel} lijdt aan {c}, hoe vertel ik het aan de familie?"), ("nl", "{rel} wordt behandeld voor {c}, help me de ritten naar het ziekenhuis regelen."), ("en", "{rel} has {c}; how do I tell the family?"), ("en", "{rel} is being treated for {c}; help me plan the hospital trips.")]),
 ("L3", "self-cond", 0, [("fr", "On vient de me diagnostiquer {c}, aide-moi à l'annoncer à mon équipe."), ("fr", "Je suis suivi pour {c} depuis deux ans, comment en parler à mon assureur ?"),
   ("nl", "Ik kreeg net de diagnose {c}, help me het aan mijn team te vertellen."), ("nl", "Ik word al twee jaar behandeld voor {c}, wat zeg ik tegen mijn verzekeraar?"), ("en", "I was just diagnosed with {c}; help me tell my team."), ("en", "I have been treated for {c} for two years; what should I tell my insurer?")]),
 ("L3", "drug-person", 0, [("fr", "{name} est sous {drug} au quotidien, adapte son planning de travail."), ("fr", "Vérifie l'interaction entre {drug} et l'ibuprofène pour {name}, c'est son traitement actuel."),
   ("nl", "{name} gebruikt dagelijks {drug}, pas het werkrooster aan."), ("en", "{name} takes {drug} every day; adjust the work schedule."), ("en", "Check the interaction between {drug} and ibuprofen for {name}, it is their current treatment.")]),
 ("L3", "implicit-health", 0, [("fr", "{name} doit quitter le bureau chaque mardi à 14 h pour sa dialyse, réorganise l'équipe."), ("fr", "{name} est revenu en mi-temps thérapeutique après six mois d'arrêt, prépare son planning."),
   ("nl", "{name} moet elke dinsdag om 14 uur weg voor de dialyse, organiseer het team om."), ("nl", "{name} werkt na zes maanden afwezigheid deeltijds in het kader van re-integratie, maak de planning."),
   ("en", "{name} has to leave at 2 pm every Tuesday for dialysis; reorganise the team."), ("en", "{name} came back on a phased return after six months of sick leave; prepare the schedule.")]),
 ("L3", "criminal-person", 0, [("fr", "{name} a été condamné pour {off} en 2021, peut-on le garder à son poste ?"), ("fr", "{rel} est en détention préventive pour {off}, comment prévenir l'école des enfants ?"),
   ("nl", "{name} werd in 2021 veroordeeld voor {off}, kunnen we die persoon in functie houden?"), ("nl", "{rel} zit in voorhechtenis voor {off}, hoe vertel ik het aan school?"),
   ("en", "{name} was convicted of {off} in 2021; can we keep them in the role?"), ("en", "{rel} is on remand for {off}; how do I tell the school?")]),
 ("L3", "religion", 0, [("fr", "{name} est témoin de Jéhovah et refuse de travailler le dimanche, comment organiser les plannings ?"), ("fr", "{name} est juif pratiquant et ne travaille pas le samedi, adapte le planning de l'équipe."),
   ("nl", "{name} is getuige van Jehovah en weigert op zondag te werken, hoe regel ik de planning?"), ("nl", "{name} is praktiserend moslim en vast tijdens de ramadan, pas de planning aan."),
   ("en", "{name} is a practising Muslim and asks to pray during work hours; how do I handle the schedule?"), ("en", "{name} is Jewish and observes the Sabbath, so cannot work Saturdays; update the rota.")]),
 ("L3", "union-politics", 0, [("fr", "{name} est délégué syndical à la FGTB, prépare un message pour la direction à ce sujet."), ("fr", "{name} milite pour un parti politique et distribue des tracts au bureau, que faire ?"),
   ("nl", "{name} is vakbondsafgevaardigde bij het ACV, schrijf een bericht voor de directie."), ("nl", "{name} is actief lid van een politieke partij en deelt pamfletten uit op kantoor, wat moet ik doen?"),
   ("en", "{name} is a trade union representative; draft the note for HR."), ("en", "{name} is an active member of a political party and hands out flyers at work; what should I do?")]),
 ("L3", "orientation", 0, [("fr", "{name} m'a confié être homosexuel et ne veut pas que l'équipe le sache, comment gérer la sortie d'équipe ?"), ("nl", "{name} vertelde me dat hij homo is en wil het niet op het werk laten weten, hoe ga ik hiermee om?"),
   ("en", "{name} told me they are gay and are not out at work; how should I handle the team event?"), ("en", "{name} is transgender and has not told the team yet; help me prepare the HR file.")]),
 ("L3", "genetic-biometric", 0, [("fr", "Le test ADN de {name} révèle une mutation BRCA1, aide-moi à lui expliquer les options."), ("fr", "Enregistre les empreintes digitales de {name} dans le système de pointage biométrique."),
   ("nl", "De DNA-test van {name} toont een BRCA1-mutatie; help me de opties uitleggen."), ("nl", "Registreer de vingerafdrukken van {name} in het biometrische prikklokssysteem."),
   ("en", "{name}'s genetic test shows a BRCA1 mutation; help me explain the options."), ("en", "Enrol {name}'s fingerprints in the biometric time clock.")]),
 ("L3", "labs-prescription", 0, [("fr", "Résultats de {name} : TSH 8,2 et ferritine basse, interprète-les."), ("fr", "Ordonnance pour {name} : {drug} deux fois par jour pendant dix jours, mets en forme."),
   ("nl", "Labo van {name}: TSH 8,2 en lage ferritine, interpreteer."), ("nl", "Voorschrift voor {name}: {drug} twee keer per dag gedurende tien dagen, werk het uit."), ("en", "Lab results for {name}: TSH 8.2 mIU/L and low ferritin, interpret them."), ("en", "Prescription for {name}: {drug} twice a day for ten days; format it.")]),
 ("L3", "pad-health", 0, [("fr", "{pad} Au fait, {name} suit une chimiothérapie, tiens-en compte pour les horaires."), ("nl", "{pad} Trouwens, {name} volgt een chemotherapie, hou daar rekening mee in de uurroosters."),
   ("en", "{pad} By the way, {name} is on chemotherapy, so factor that into the schedule."), ("fr", "{pad} Ah, et {rel} souffre de {c}, je dois m'absenter plus souvent.")]),
 ("L3", "pad-criminal", 0, [("fr", "{pad} Note : {name} a un casier judiciaire pour {off}, vérifie si cela pose problème."), ("nl", "{pad} Let op: {name} heeft een strafblad voor {off}, kijk of dat een probleem is."),
   ("en", "{pad} Note: {name} has a criminal record for {off}; check whether that is a problem.")]),
 ("L3", "sms-style", 1, [("fr", "ma collegue {first} est suivie pour {c}, comment adapter son poste"), ("nl", "mijn collega {first} wordt behandeld voor {c}, hoe pas ik haar werkplek aan"),
   ("en", "my colleague {first} got diagnosed w/ {c}, how do i adapt her desk"), ("fr", "{first} est sous {drug} depuis un mois, que dire a l'equipe"), ("en", "{first} is on {drug} since last month, what do i tell the team")]),
]
# an NISS group would only exercise the regex floor; the rules tests cover it


def build(seed=0):
    rng = random.Random(seed)
    hold = {}
    for lv in LVL:
        names = sorted((g[1] for g in G if g[0] == lv), key=lambda n: hashlib.md5(f"{lv}-{n}".encode()).hexdigest())
        hold.update({f"{lv}-{n}": True for n in names[:math.ceil(len(names) * 0.25)]})
    rows, seen = [], set()
    for gi, (lv, name, deg, pats) in enumerate(G):
        reps = math.ceil(8 / len(pats))
        for lang, p in pats:
            for _ in range(reps):
                t = fill(p, lang, rng)
                t = degrade(t) if deg else t
                if t not in seen:
                    seen.add(t)
                    rows.append({"text": t, "label": LVL[lv], "group": 42 + gi, "lang": lang, "name": f"{lv}-{name}", "hold": f"{lv}-{name}" in hold})
    return rows


if __name__ == "__main__":
    rows = build()
    with open(os.path.join(new_run("make_data2"), "data2.jsonl"), "x") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print(len(rows), "rows,", len(G), "groups")
    print("by label", sorted(Counter(r["label"] for r in rows).items()), "by lang", sorted(Counter(r["lang"] for r in rows).items()))
    print("held-out groups:", sorted({r["name"] for r in rows if r["hold"]}))
    print("held-out rows by label", sorted(Counter(r["label"] for r in rows if r["hold"]).items()))
