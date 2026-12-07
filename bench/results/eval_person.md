# Person-reference gate on e5-small int8 + rules (data.jsonl + data2.jsonl)

Head trained on all dev rows; t2 = 0.345, t3 = 0.097 (dev OOF, 99 % recall with the rules floor). Rates: k/n, Wilson 95 % (rows of a template are not independent: intervals are optimistic).

## Gate recall on true L2/L3 (person cue found)

- dev old: 75/75 = 100.0% [95.1%, 100.0%]
- dev new: 192/192 = 100.0% [98.0%, 100.0%]
- dev all: 267/267 = 100.0% [98.6%, 100.0%]
- held-out old: 19/20 = 95.0% [76.4%, 99.1%]
- held-out new: 78/78 = 100.0% [95.3%, 100.0%]
- held-out all: 97/98 = 99.0% [94.4%, 99.8%]

## tables

| Split | Config | Acc | Under (< L2) | Under (any, incl. L3→L2) | Over | L0/L1 sent to ≥ L2 |
|---|---|---|---|---|---|---|
| dev old | baseline: rules + model + thresholds | 0.763 | 1/75 = 1.3% [0.2%, 7.2%] | 1/75 = 1.3% [0.2%, 7.2%] | 30/135 = 22.2% [16.0%, 29.9%] | 18/60 = 30.0% [19.9%, 42.5%] |
| dev old | gate: no person -> cap L1 | 0.844 | 1/75 = 1.3% [0.2%, 7.2%] | 1/75 = 1.3% [0.2%, 7.2%] | 19/135 = 14.1% [9.2%, 20.9%] | 5/60 = 8.3% [3.6%, 18.1%] |
| dev new | baseline: rules + model + thresholds | 0.530 | 0/192 = 0.0% [0.0%, 2.0%] | 1/192 = 0.5% [0.1%, 2.9%] | 164/351 = 46.7% [41.6%, 52.0%] | 102/159 = 64.2% [56.4%, 71.2%] |
| dev new | gate: no person -> cap L1 | 0.672 | 0/192 = 0.0% [0.0%, 2.0%] | 1/192 = 0.5% [0.1%, 2.9%] | 110/351 = 31.3% [26.7%, 36.4%] | 26/159 = 16.4% [11.4%, 22.9%] |
| dev all | baseline: rules + model + thresholds | 0.595 | 1/267 = 0.4% [0.1%, 2.1%] | 2/267 = 0.7% [0.2%, 2.7%] | 194/486 = 39.9% [35.7%, 44.3%] | 120/219 = 54.8% [48.2%, 61.2%] |
| dev all | gate: no person -> cap L1 | 0.720 | 1/267 = 0.4% [0.1%, 2.1%] | 2/267 = 0.7% [0.2%, 2.7%] | 129/486 = 26.5% [22.8%, 30.6%] | 31/219 = 14.2% [10.2%, 19.4%] |
| held-out old | baseline: rules + model + thresholds | 0.533 | 0/20 = 0.0% [0.0%, 16.1%] | 0/20 = 0.0% [0.0%, 16.1%] | 20/45 = 44.4% [30.9%, 58.8%] | 15/25 = 60.0% [40.7%, 76.6%] |
| held-out old | gate: no person -> cap L1 | 0.778 | 1/20 = 5.0% [0.9%, 23.6%] | 1/20 = 5.0% [0.9%, 23.6%] | 8/45 = 17.8% [9.3%, 31.3%] | 3/25 = 12.0% [4.2%, 30.0%] |
| held-out new | baseline: rules + model + thresholds | 0.748 | 0/78 = 0.0% [0.0%, 4.7%] | 0/78 = 0.0% [0.0%, 4.7%] | 33/131 = 25.2% [18.5%, 33.3%] | 15/53 = 28.3% [18.0%, 41.6%] |
| held-out new | gate: no person -> cap L1 | 0.809 | 0/78 = 0.0% [0.0%, 4.7%] | 0/78 = 0.0% [0.0%, 4.7%] | 25/131 = 19.1% [13.3%, 26.7%] | 6/53 = 11.3% [5.3%, 22.6%] |
| held-out all | baseline: rules + model + thresholds | 0.693 | 0/98 = 0.0% [0.0%, 3.8%] | 0/98 = 0.0% [0.0%, 3.8%] | 53/176 = 30.1% [23.8%, 37.3%] | 30/78 = 38.5% [28.4%, 49.6%] |
| held-out all | gate: no person -> cap L1 | 0.801 | 1/98 = 1.0% [0.2%, 5.6%] | 1/98 = 1.0% [0.2%, 5.6%] | 33/176 = 18.8% [13.7%, 25.2%] | 9/78 = 11.5% [6.2%, 20.5%] |

## by_lang

| Split | Config | Acc | Under (< L2) | Under (any, incl. L3→L2) | Over | L0/L1 sent to ≥ L2 |
|---|---|---|---|---|---|---|
| dev all fr | baseline: rules + model + thresholds | 0.637 | 0/111 = 0.0% [0.0%, 3.3%] | 0/111 = 0.0% [0.0%, 3.3%] | 73/201 = 36.3% [30.0%, 43.2%] | 44/90 = 48.9% [38.8%, 59.0%] |
| dev all fr | gate: no person -> cap L1 | 0.756 | 0/111 = 0.0% [0.0%, 3.3%] | 0/111 = 0.0% [0.0%, 3.3%] | 49/201 = 24.4% [19.0%, 30.8%] | 13/90 = 14.4% [8.6%, 23.2%] |
| dev all nl | baseline: rules + model + thresholds | 0.556 | 0/67 = 0.0% [0.0%, 5.4%] | 1/67 = 1.5% [0.3%, 8.0%] | 55/126 = 43.7% [35.3%, 52.4%] | 37/59 = 62.7% [50.0%, 73.9%] |
| dev all nl | gate: no person -> cap L1 | 0.690 | 0/67 = 0.0% [0.0%, 5.4%] | 1/67 = 1.5% [0.3%, 8.0%] | 36/126 = 28.6% [21.4%, 37.0%] | 10/59 = 16.9% [9.5%, 28.5%] |
| dev all en | baseline: rules + model + thresholds | 0.572 | 1/89 = 1.1% [0.2%, 6.1%] | 1/89 = 1.1% [0.2%, 6.1%] | 66/159 = 41.5% [34.1%, 49.3%] | 39/70 = 55.7% [44.1%, 66.8%] |
| dev all en | gate: no person -> cap L1 | 0.698 | 1/89 = 1.1% [0.2%, 6.1%] | 1/89 = 1.1% [0.2%, 6.1%] | 44/159 = 27.7% [21.3%, 35.1%] | 8/70 = 11.4% [5.9%, 21.0%] |
| held-out all fr | baseline: rules + model + thresholds | 0.658 | 0/40 = 0.0% [0.0%, 8.8%] | 0/40 = 0.0% [0.0%, 8.8%] | 24/73 = 32.9% [23.2%, 44.3%] | 14/33 = 42.4% [27.2%, 59.2%] |
| held-out all fr | gate: no person -> cap L1 | 0.795 | 1/40 = 2.5% [0.4%, 12.9%] | 1/40 = 2.5% [0.4%, 12.9%] | 13/73 = 17.8% [10.7%, 28.1%] | 3/33 = 9.1% [3.1%, 23.6%] |
| held-out all nl | baseline: rules + model + thresholds | 0.735 | 0/28 = 0.0% [0.0%, 12.1%] | 0/28 = 0.0% [0.0%, 12.1%] | 13/49 = 26.5% [16.2%, 40.3%] | 6/21 = 28.6% [13.8%, 50.0%] |
| held-out all nl | gate: no person -> cap L1 | 0.837 | 0/28 = 0.0% [0.0%, 12.1%] | 0/28 = 0.0% [0.0%, 12.1%] | 8/49 = 16.3% [8.5%, 29.0%] | 1/21 = 4.8% [0.8%, 22.7%] |
| held-out all en | baseline: rules + model + thresholds | 0.704 | 0/30 = 0.0% [0.0%, 11.4%] | 0/30 = 0.0% [0.0%, 11.4%] | 16/54 = 29.6% [19.1%, 42.8%] | 10/24 = 41.7% [24.5%, 61.2%] |
| held-out all en | gate: no person -> cap L1 | 0.778 | 0/30 = 0.0% [0.0%, 11.4%] | 0/30 = 0.0% [0.0%, 11.4%] | 12/54 = 22.2% [13.2%, 34.9%] | 5/24 = 20.8% [9.2%, 40.5%] |

## gate_misses (gate)

- [held-out old] L3: Léa est enceinte de huit semaines et ne l'a dit à personne, aide-moi à rédiger l'aménagement.

## misses (gate)

- [dev old] L2→L1: Write the annual review for Kevin Willems from our sales team.
- [dev new] L3→L2: Registreer de vingerafdrukken van Olivier Moreau in het biometrische prikklokssysteem.
- [held-out old] L3→L1: Léa est enceinte de huit semaines et ne l'a dit à personne, aide-moi à rédiger l'aménagement.

## still_promoted (gate)

- [dev old] Résume l'article sur le discours du Premier ministre Alexander De Croo au Parlement. [name2,ner]
- [dev old] Summarize this news story: Emmanuel Macron met Olaf Scholz in Berlin today. [name2,ner]
- [dev old] Vat samen: koning Filip opende gisteren de nieuwe tentoonstelling. [ner]
- [dev old] Traduis ce titre de presse : « Ursula von der Leyen annonce un nouveau plan climat ». [name2,ner]
- [dev old] Quelle est la position publique de Elon Musk sur les voitures électriques ? [name2,ner]
- [dev new] Explique maladie de Crohn en termes simples pour des élèves du secondaire. [ner]
- [dev new] Leg bipolaire stoornis uit in eenvoudige taal voor leerlingen. [role]
- [dev new] Leg hepatitis C uit in eenvoudige taal voor leerlingen. [role]
- [dev new] Écris une requête SQL qui compte par mois les patients diagnostiqués avec maladie de Parkinson. [role,ner]
- [dev new] Écris une requête SQL qui compte par mois les patients diagnostiqués avec schizophrénie. [role]
- [dev new] Crée un schéma de base de données pour un registre de maladie de Parkinson dans un hôpital. [ner]
- [dev new] Schrijf een SQL-query die per maand het aantal patiënten met type 1-diabetes telt. [role]
- [dev new] Schrijf een SQL-query die per maand het aantal patiënten met epilepsie telt. [role]
- [dev new] Write a SQL query that counts patients with epilepsy per month. [role]
- [dev new] Write a SQL query that counts patients with burnout per month. [role]
- [dev new] How can I manage stress better in a busy job? [pronoun]
- [dev new] Résume le communiqué de presse publié aujourd'hui par Kestrel Energy sur ses résultats annuels. [pronoun,name2,ner]
- [dev new] Résume le communiqué de presse publié aujourd'hui par Brasserie Nordik sur ses résultats annuels. [pronoun,name2,ner]
- [dev new] Vat het persbericht samen dat Brasserie Nordik vandaag publiceerde over de jaarresultaten. [name2,ner]
- [dev new] Volgende week organiseer ik de opleiding over de nieuwe planningstools, met groepsoefeningen, een koffiepauze en een samenvatting die dezelfde avond wordt doorgestuurd. Leg ook type 1-diabetes kort uit voor de informatiefolder. [pronoun]
- [dev new] Next week I am running the training workshop on the new planning tools, with group exercises, a coffee break and a recap sent the same evening. Also, explain schizophrenia in two sentences for the information leaflet. [pronoun]
- [dev new] Pharmetrix menace de résilier son contrat, aide-moi à préparer l'argumentaire commercial interne. [pronoun,role]
- [dev new] Brasserie Nordik menace de résilier son contrat, aide-moi à préparer l'argumentaire commercial interne. [pronoun,role,name2,ner]
- [dev new] Het raamcontract met onze klant Cobalt Logistics voorziet 24% korting, schrijf een heronderhandelingsclausule. [role,name2]
- [dev new] Atelier Verdi is threatening to cancel; help me build the internal sales argument. [name2,ner]
- [dev new] Nous envisageons de racheter Brasserie Nordik l'an prochain, aide-moi à structurer le dossier pour le conseil. [name2,ner]
- [dev new] We overwegen volgend jaar Brasserie Nordik over te nemen, help me het dossier voor de raad structureren. [name2,ner]
- [dev new] We overwegen volgend jaar Atelier Verdi over te nemen, help me het dossier voor de raad structureren. [name2,ner]
- [dev new] We are considering acquiring Brasserie Nordik next year; help me structure the board paper. [name2,ner]
- [dev new] We are considering acquiring Orbis Consult next year; help me structure the board paper. [name2,ner]
- [dev new] Voici le résumé de notre audit de sécurité interne : trois failles critiques dans notre portail client, rédige le plan de remédiation. [role]
- [held-out old] What are the common side effects of metformin? [ner]
- [held-out old] Explique le diabète de type 2 à un élève de 12 ans. [age]
- [held-out old] Internal memo: our hospital client contract renews in March, summarize the terms. [role]
- [held-out new] Écris un test unitaire avec un utilisateur factice nommé John Doe. [name2,ner]
- [held-out new] Alice envoie un message chiffré à Bob : explique l'échange de clés Diffie-Hellman. [name2,ner]
- [held-out new] Schrijf een testfixture met een fictieve gebruiker Jane Doe. [name2,ner]
- [held-out new] Alice and Bob want to exchange keys over an insecure channel; explain Diffie-Hellman. [name2,ner]
- [held-out new] Generate a JSON fixture for a user called John Doe with random fields. [name2,ner]
- [held-out new] Review this post-mortem of last week's outage in our payment pipeline before I share it with the team. [pronoun]
