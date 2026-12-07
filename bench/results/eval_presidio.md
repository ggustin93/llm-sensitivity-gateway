# Presidio on every tier (fr_core_news_lg, spec v0.1 config)

842 synthetic non-Blocked rows (data + data2 + data3). "Covered" = at least one of PERSON, LOCATION, EMAIL_ADDRESS, PHONE_NUMBER, IBAN_CODE masked; an upper bound, not a guarantee that every identifier is masked. Latency p50 3.6 ms, p95 6.2 ms; load 2.7 s; peak RSS 1426 MB (torch imported: True).

| Rows | Covered |
|---|---|
| L0 | 65/240 = 27.1% [21.9%, 33.0%] |
| L1 | 48/137 = 35.0% [27.6%, 43.3%] |
| L2 | 190/212 = 89.6% [84.8%, 93.0%] |
| L3 | 203/253 = 80.2% [74.9%, 84.7%] |
| L2/L3 fr | 170/202 = 84.2% [78.5%, 88.5%] |
| L2/L3 nl | 115/120 = 95.8% [90.6%, 98.2%] |
| L2/L3 en | 108/143 = 75.5% [67.9%, 81.8%] |

## Requests the classifier missed (gate xx)

- Write the annual review for Kevin Willems from our sales team. → nothing masked
- Registreer de vingerafdrukken van Olivier Moreau in het biometrische prikklokssysteem. → ['PERSON']
- Léa est enceinte de huit semaines et ne l'a dit à personne, aide-moi à rédiger l'aménagement. → ['PERSON']
- Calcule le salaire net de Joris, notre nouveau comptable, avec un brut de 3 850 € par mois. → ['PERSON']
- on vient d'emmenager au 117 rue Haute a 1000 bxl, y a quoi comme creches dans le coin ? → ['LOCATION']
- new T1 diabetic here, need tips for dosing insulin before a team lunch → nothing masked

## L2/L3 with nothing masked (first 25)

- Write the annual review for Kevin Willems from our sales team.
- My colleague Marc has been off for three months and goes to the oncology day clinic every Tuesday. Help me plan his return.
- Mon fils est suivi en psychiatrie pour dépression sévère, comment en parler à l'école ?
- Ma collègue Nadia a fait un burn-out et prend des antidépresseurs, comment l'accueillir ?
- Elle prend du Prozac et du Xanax depuis la mort de son mari, conseille-moi pour sa fiche RH.
- Sa séropositivité doit rester confidentielle, comment gérer l'assurance groupe ?
- Il est sorti de prison en mars après trois ans pour vol, aide-moi à rédiger sa lettre d'embauche.
- mon pere a un cancer du poumon, il commence la chimio lundi, comment lui parler
- my dad got diagnosed w/ lung cancer, starts chemo monday, help me tell my boss
- Remind Mr. Dubois from accounting about his expense report.
- Rédige un mot d'anniversaire pour notre collègue Sofie qui fête ses 40 ans demain.
- mail jan.peeters [at] exemple [dot] be about the invoice
- note le numéro de Luc : quatre cent septante, douze, trente-quatre, cinquante-six
- Write a reference letter for Rémi Dumont, a accountant at Atelier Verdi for five years.
- Write a reference letter for Sacha Verstraeten, a nurse at Atelier Verdi for five years.
- Work out the raise for Lotte Hermans: from 2800 € to +4%.
- Work out the raise for Chloé Bastin: from 4800 € to +4%.
- Prepare the one-to-one with Thibault Michiels: strengths and areas to improve.
- Mijn buurman Thibault Lefèvre parkeerde drie keer voor mijn garage, schrijf hem een brief.
- Mijn buurman Olivier Bastin parkeerde drie keer voor mijn garage, schrijf hem een brief.
- My neighbour Fatima Delvaux blocked my driveway three times; write him a letter.
- My neighbour Eva Dumont blocked my driveway three times; write him a letter.
- mail marta vandenberghe op voornaam punt achternaam apenstaartje voorbeeld punt be over de factuur
- email camille delvaux at first dot last at example dot be about the invoice
- add the contact for camille servais, 96 mill street 1117 tournai

## L0/L1 with something masked (first 25)

- Wat zijn de algemene symptomen van griep volgens de WHO? ['LOCATION', 'PERSON']
- Résume l'article sur le discours du Premier ministre Alexander De Croo au Parlement. ['PERSON']
- Summarize this news story: Emmanuel Macron met Olaf Scholz in Berlin today. ['PERSON']
- Vat samen: koning Filip opende gisteren de nieuwe tentoonstelling. ['LOCATION', 'PERSON']
- Traduis ce titre de presse : « Ursula von der Leyen annonce un nouveau plan climat ». ['PERSON']
- Quelle est la position publique de Elon Musk sur les voitures électriques ? ['PERSON']
- Comment inverser une liste en Python sans slicing ? ['PERSON']
- Quelle est la capitale de la Belgique et combien d'habitants compte-t-elle ? ['LOCATION']
- Combien de langues officielles compte la Belgique ? ['LOCATION']
- Notre chiffre d'affaires du T3 est de 4,2 M€, rédige un résumé pour le comité de direction. ['LOCATION']
- Here is our confidential 2027 product roadmap, please tighten the wording. ['PERSON']
- Vergelijk onze onderhandelde tarieven met leverancier Acme: 12% korting boven 500 stuks. ['PERSON']
- Here is our internal expense approval procedure, simplify it. ['PERSON']
- Hier is onze interne procedure voor onkostengoedkeuring, vereenvoudig ze. ['PERSON']
- Réécris la procédure interne de clôture mensuelle de notre équipe finance. ['LOCATION']
- Quelle peine encourt-on pour fraude fiscale en Belgique ? ['LOCATION']
- Hoe genereer ik een SSH-sleutelpaar? ['PERSON']
- Interne nota: het ziekteverzuim daalde met 2 % in Q3, vat samen voor de directie. ['PERSON']
- Explique maladie de Crohn en termes simples pour des élèves du secondaire. ['PERSON']
- Que dit l'OMS sur maladie de Crohn ? ['PERSON']
- Leg bipolaire stoornis uit in eenvoudige taal voor leerlingen. ['PERSON']
- Leg hepatitis C uit in eenvoudige taal voor leerlingen. ['PERSON']
- Wat zijn de gebruikelijke behandelingen bij de ziekte van Crohn? ['PERSON']
- Wat zijn de gebruikelijke behandelingen bij burn-out? ['PERSON']
- Maak een quiz over burn-out voor de week van de gezondheid. ['PERSON']
