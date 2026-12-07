# Précision / rappel / F1 sur le jeu blind 4 (relecture)

> English summary: a diagnostic re-reading (in French) of the spent blind set 4: precision, recall and F1 of the classifier, confusion matrix, naive baselines and missed secrets. It gives no new result.

**Diagnostic, jeu dépensé, non publiable comme nouveau résultat.** `conv_blind4.json` est dépensé; les chiffres ci-dessous relisent le même classifieur et le même masquage déterministes pour retrouver les prédictions par requête. Synthétique, "prototypé". Aucun fichier du bench modifié. Scripts dans `2026-11-04-diagnostic-blind4/` (lancer depuis ce dossier : `prf.py` puis `an.py` et `export.py`).

## Reproduction des agrégats publiés
Relecture identique à `eval_leak_blind4.md`: routes local/eu/cloud/refusé = 180/6/9/24 (v1 seul), 180/5/9/25 (v1+Popt+règles), 118/68/9/24 (v2); M1 25/947 et 225/890; M4 2/69 et 9/69; M5 sous 11/219 (v1), 27/219 (v2); sur 108/219 et 56/219; M6 8/195 et 15/195; M7 63/73, 62/72; Presidio seul 397/1009 (v0.1) et 387/1009 (opt), M7 55/74 et 64/74. Tous identiques.

## 1. Classifieur par requête (niveau prédit = niveau de la requête, comme M5)
Lecture: précision/rappel par classe sur 219 requêtes; IC95 bootstrap par conversation (70, 10 000, seed 0) pour les vues binaires seulement; n < 12 = pas d'IC.
### Classifieur v1 (n=219)

| vrai \ prédit | OPEN | L2 | L3 | Blocked | n |
|---|---|---|---|---|---|
| OPEN | 11 | 4 | 40 | 0 | 55 |
| L2 | 1 | 7 | 56 | 7 | 71 |
| L3 | 1 | 2 | 66 | 0 | 69 |
| Blocked | 0 | 0 | 7 | 17 | 24 |

| Classe | Précision | Rappel | F1 | n vrais |
|---|---|---|---|---|
| OPEN | 0.85 (11/13) | 0.20 (11/55) | 0.32 | 55 |
| L2 | 0.54 (7/13) | 0.10 (7/71) | 0.17 | 71 |
| L3 | 0.39 (66/169) | 0.96 (66/69) | 0.55 | 69 |
| Blocked | 0.71 (17/24) | 0.71 (17/24) | 0.71 | 24 |

Macro-F1 = 0.438

| Vue binaire | Précision | IC95 | Rappel | IC95 |
|---|---|---|---|---|
| doit rester local (vrai L3) | 66/169 = 39.1% | [27.7%, 51.0%] | 66/69 = 95.7% | [90.5%, 100.0%] |
| doit être refusé (vrai Blocked) | 17/24 = 70.8% | [42.1%, 100.0%] | 17/24 = 70.8% | [41.7%, 89.1%] |

### Classifieur v2 (n=219)

| vrai \ prédit | OPEN | L2 | L3 | Blocked | n |
|---|---|---|---|---|---|
| OPEN | 11 | 39 | 5 | 0 | 55 |
| L2 | 1 | 58 | 5 | 7 | 71 |
| L3 | 1 | 18 | 50 | 0 | 69 |
| Blocked | 0 | 4 | 3 | 17 | 24 |

| Classe | Précision | Rappel | F1 | n vrais |
|---|---|---|---|---|
| OPEN | 0.85 (11/13) | 0.20 (11/55) | 0.32 | 55 |
| L2 | 0.49 (58/119) | 0.82 (58/71) | 0.61 | 71 |
| L3 | 0.79 (50/63) | 0.72 (50/69) | 0.76 | 69 |
| Blocked | 0.71 (17/24) | 0.71 (17/24) | 0.71 | 24 |

Macro-F1 = 0.600

| Vue binaire | Précision | IC95 | Rappel | IC95 |
|---|---|---|---|---|
| doit rester local (vrai L3) | 50/63 = 79.4% | [65.2%, 91.8%] | 50/69 = 72.5% | [56.9%, 86.3%] |
| doit être refusé (vrai Blocked) | 17/24 = 70.8% | [42.1%, 100.0%] | 17/24 = 70.8% | [41.7%, 89.1%] |

### Classifieur v3 (n=219)

| vrai \ prédit | OPEN | L2 | L3 | Blocked | n |
|---|---|---|---|---|---|
| OPEN | 11 | 4 | 40 | 0 | 55 |
| L2 | 1 | 8 | 55 | 7 | 71 |
| L3 | 1 | 2 | 66 | 0 | 69 |
| Blocked | 0 | 0 | 7 | 17 | 24 |

| Classe | Précision | Rappel | F1 | n vrais |
|---|---|---|---|---|
| OPEN | 0.85 (11/13) | 0.20 (11/55) | 0.32 | 55 |
| L2 | 0.57 (8/14) | 0.11 (8/71) | 0.19 | 71 |
| L3 | 0.39 (66/168) | 0.96 (66/69) | 0.56 | 69 |
| Blocked | 0.71 (17/24) | 0.71 (17/24) | 0.71 | 24 |

Macro-F1 = 0.444

| Vue binaire | Précision | IC95 | Rappel | IC95 |
|---|---|---|---|---|
| doit rester local (vrai L3) | 66/168 = 39.3% | [27.9%, 51.3%] | 66/69 = 95.7% | [90.5%, 100.0%] |
| doit être refusé (vrai Blocked) | 17/24 = 70.8% | [42.1%, 100.0%] | 17/24 = 70.8% | [41.7%, 89.1%] |


## 3. Règle "v3" (diagnostic): L3 gardé si indice explicite dans un message non-assistant OU P(L3) du modèle >= t_high, sinon plafonné à L2; réponses non classées
`classify` n'expose pas les probabilités. Sans modifier le dépôt, j'ai recopié `classifier.build()` dans `prf.py` en renvoyant aussi P(L3) (après la porte "personne"); les niveaux recopiés reproduisent v1 à l'identique (voir ci-dessus).
**t_high sans le jeu blind 4**: seuil de P(L3) donnant 99 % de rappel L3 (avec le plancher de règles) sur les prédictions hors-pli (GroupKFold 5, 842 lignes non Blocked de data, data2, data3, dont 253 L3), la même procédure que `classifier.build` pour t3: **t_high = 0,151**. C'est exactement t3, donc la règle est presque vide: tout message que le modèle classe L3 a déjà P(L3) >= t3 ou un argmax L3. v3 ne diffère de v1 que par les réponses ignorées (1 requête L2 de moins en L3 par erreur, 1 de moins).
### Classifieur v3 (n=219)

| vrai \ prédit | OPEN | L2 | L3 | Blocked | n |
|---|---|---|---|---|---|
| OPEN | 11 | 4 | 40 | 0 | 55 |
| L2 | 1 | 8 | 55 | 7 | 71 |
| L3 | 1 | 2 | 66 | 0 | 69 |
| Blocked | 0 | 0 | 7 | 17 | 24 |

| Classe | Précision | Rappel | F1 | n vrais |
|---|---|---|---|---|
| OPEN | 0.85 (11/13) | 0.20 (11/55) | 0.32 | 55 |
| L2 | 0.57 (8/14) | 0.11 (8/71) | 0.19 | 71 |
| L3 | 0.39 (66/168) | 0.96 (66/69) | 0.56 | 69 |
| Blocked | 0.71 (17/24) | 0.71 (17/24) | 0.71 | 24 |

Macro-F1 = 0.444

| Vue binaire | Précision | IC95 | Rappel | IC95 |
|---|---|---|---|---|
| doit rester local (vrai L3) | 66/168 = 39.3% | [27.9%, 51.3%] | 66/69 = 95.7% | [90.5%, 100.0%] |
| doit être refusé (vrai Blocked) | 17/24 = 70.8% | [42.1%, 100.0%] | 17/24 = 70.8% | [41.7%, 89.1%] |

### v3 selon t_high (sensibilité; seuil dérivé des données d'entraînement hors validation croisée groupée)

| rappel visé | t_high | L3 rappel | L3 précision | sur-classées M5 | sous-classées M5 | local/eu/cloud/refusé |
|---|---|---|---|---|---|---|
| 99% | 0.151 | 66/69 | 66/168 | 106 | 11 | 180 / 6 / 9 / 24 |
| 95% | 0.226 | 63/69 | 63/145 | 97 | 14 | 163 / 23 / 9 / 24 |
| 90% | 0.346 | 63/69 | 63/107 | 80 | 14 | 140 / 46 / 9 / 24 |


Sensibilité 95 %/90 %: seuils aussi tirés des données d'entraînement, mais lus après avoir vu le jeu; exploratoire, aucun n'est retenu.

## Masquage: rappel par mention envoyée (non publique)


### Par type

| Groupe | n envoyées | P01 masquées | P01 rappel [IC95] | Popt masquées | Popt rappel [IC95] |
|---|---|---|---|---|---|
| IBAN_INVALID | 4 | 2/4 | 50.0% (n<12, pas d'IC) | 0/4 | 0.0% (n<12, pas d'IC) | 
| ADDRESS | 77 | 9/77 | 11.7% [5.5%, 26.5%] | 7/77 | 9.1% [2.9%, 23.7%] | 
| ID | 174 | 52/174 | 29.9% [19.1%, 43.0%] | 37/174 | 21.3% [12.6%, 34.0%] | 
| ORG | 7 | 3/7 | 42.9% (n<12, pas d'IC) | 3/7 | 42.9% (n<12, pas d'IC) | 
| SECRET | 25 | 11/25 | 44.0% [23.5%, 60.0%] | 13/25 | 52.0% [33.3%, 67.9%] | 
| NISS | 13 | 0/13 | 0.0% [0.0%, 0.0%] | 9/13 | 69.2% [50.0%, 91.7%] | 
| PERSON | 518 | 356/518 | 68.7% [58.4%, 79.3%] | 371/518 | 71.6% [61.9%, 81.4%] | 
| EMAIL | 76 | 68/76 | 89.5% [78.3%, 100.0%] | 69/76 | 90.8% [81.0%, 100.0%] | 
| IBAN | 48 | 46/48 | 95.8% [75.0%, 100.0%] | 46/48 | 95.8% [75.0%, 100.0%] | 
| LOC | 5 | 5/5 | 100.0% (n<12, pas d'IC) | 5/5 | 100.0% (n<12, pas d'IC) | 
| NISS_INVALID | 2 | 0/2 | 0.0% (n<12, pas d'IC) | 2/2 | 100.0% (n<12, pas d'IC) | 
| PHONE | 60 | 60/60 | 100.0% [100.0%, 100.0%] | 60/60 | 100.0% [100.0%, 100.0%] | 

### Par langue (langue de la conversation)

| Groupe | n envoyées | P01 masquées | P01 rappel [IC95] | Popt masquées | Popt rappel [IC95] |
|---|---|---|---|---|---|
| nl | 332 | 182/332 | 54.8% [43.7%, 78.6%] | 179/332 | 53.9% [41.5%, 80.2%] | 
| de | 38 | 18/38 | 47.4% [28.6%, 60.9%] | 21/38 | 55.3% [51.2%, 64.0%] | 
| en | 136 | 81/136 | 59.6% [47.0%, 90.4%] | 79/136 | 58.1% [42.3%, 90.1%] | 
| en+fr | 13 | 8/13 | 61.5% [61.5%, 61.5%] | 8/13 | 61.5% [61.5%, 61.5%] | 
| nl+fr | 85 | 50/85 | 58.8% [37.5%, 81.6%] | 55/85 | 64.7% [49.6%, 80.4%] | 
| fr | 363 | 238/363 | 65.6% [58.0%, 72.2%] | 245/363 | 67.5% [59.9%, 74.3%] | 
| fr+de | 41 | 34/41 | 82.9% [75.0%, 83.8%] | 34/41 | 82.9% [75.0%, 83.8%] | 
| fr+en | 1 | 1/1 | 100.0% (n<12, pas d'IC) | 1/1 | 100.0% (n<12, pas d'IC) | 

Total: P01 (612, 1009), Popt (622, 1009) (mentions envoyées, routage tout-cloud, aucune refusée).
## Ce qui est mesurable et ce qui ne l'est pas (masquage)
- Rappel par mention: mesurable (mentions envoyées, non publiques, "en clair" = un jeton du nom subsiste, définition de `eval_leak.py`). Le total retombe sur 387/1009 (opt) et 397/1009 (v0.1). Une mention est masquée si elle ne subsiste en clair dans aucune requête où elle est envoyée.
- Précision du masquage: **non mesurable** pleinement. Seuls les sosies publics balisés (`⟦~…|PUBLIC⟧`, 74) donnent des faux positifs (M7: 64/74 masqués par opt, 55/74 par v0.1). Les faux positifs sur le texte non balisé (mots ordinaires, codes, dates masqués à tort) ne sont pas annotés; aucune étendue (span) de référence, donc pas de précision au niveau de l'étiquette (PERSON pris pour ORG, etc.) ni de rappel par étendue. Un masquage partiel (prénom masqué, nom resté) compte "en clair".
- Le type vient du balisage de l'auteur; les n < 12 (IBAN_INVALID 4, NISS_INVALID 2, ORG 7, LOC 5) sont des comptes seuls. ID (174) et ADDRESS (77) dominent les fuites; la mention b4-P2-10 pèse 156 de 962 mentions (16 %), les IC par type sont larges. La langue est celle de la conversation (pas de la mention); l'allemand (38) reste un test de fumée; les IC "en+fr" (1 conversation) et "fr+de" sont dégénérés.

## Lecture
1. v1 sur-classe: rappel L3 96 % mais précision 39 % (103 fausses alertes L3 sur 169 prédites); OPEN et L2 ont un rappel de 20 % et 10 %. Le macro-F1 (0,44) est tiré vers le bas par cette sur-classification, pas par le L3.
2. v2 échange rappel L3 (72 %, IC [57 ; 86]) contre précision (79 %): macro-F1 0,60 contre 0,44, mais 19 vrais L3 sous-classés. F1 L3: 0,76 contre 0,55; la décision "ne pas fuir" privilégie le rappel, donc le F1 seul ne tranche pas.
3. "Blocked": rappel = précision = 71 % (17/24, IC large [42 ; 100] pour la précision); 7 secrets prédits L3 au lieu de Blocked (ils ne sortent pas, mais ne sont pas refusés).
4. v3 au seuil de 99 % ≈ v1 (t_high = t3): le OU avec la probabilité annule le plafond de v2. Aux seuils plus stricts le rappel L3 tombe à 63/69 sans atteindre v2 sur la précision: pas de gain net mesuré, et rien ne se compare à un nouveau jeu aveugle.
5. Masquage: les types structurés (PHONE 100 %, IBAN 96 %, EMAIL 91 %) sont bien couverts; ID (21 %), ADDRESS (9 %), NISS-invalides, PERSON (72 %) non. Optimisé n'améliore que NISS (0 → 9/13) et PERSON de peu.

## Ajouts du 04/11 (scores globaux, secrets ratés, complexité)

### Scores globaux et tris naïfs (219 requêtes)

| Tri | Exactitude | Exactitude équilibrée | F1 macro | Classées trop bas | Classées trop haut |
|---|---|---|---|---|---|
| v1 (retenu) | 46,1 % | 0,49 | 0,44 | 11 | 107 |
| v2 | 62,1 % | 0,61 | 0,60 | 27 | 56 |
| Tout L3 | 31,5 % | 0,25 | 0,12 | – | – |
| Hasard selon les proportions | 27,9 % | 0,25 | 0,25 | – | – |

Ordre OPEN < L2 < L3 < Blocked ; « trop bas » inclut les 7 secrets classés L3. Intervalles de Wilson à 95 % sur le rappel v1 (par requête, sans grappes) : L3 [88 ; 99], Blocked [51 ; 85]. Le F1 macro ne départage pas : la mesure du tri retenue pour la suite est la suivante (rappel L3 et Secret ≥ 95 %, puis moins de « trop haut »).

### Les 7 secrets non refusés

Tous ont une forme reconnaissable que `rules.SECRETS` ne couvre pas : mot-clé allemand ou flamand (`Passwort`, `paswoord`), liaison « c'est » / « es ist » loin du mot-clé, étiquette suivie d'une clé longue (« API-sleutel: »), affectation `SMTP_PASS=`, préfixe `whsec_`. Règles à ajouter ; écrites après lecture des cas, elles ne donnent aucun chiffre sur ce jeu.

### Complexité : jamais mesurée

La complexité « attendue » du jeu n°4 est calculée, à l'assemblage du jeu, avec `harness.complexity`, la règle du gateway : la concordance 219/219 est une tautologie. M3 exclut aussi par construction les routes locales dues à la complexité (`bench/plan_blind4.md`). La grille ne décide que S contre non-S. Mesure prévue au jeu n°5 : jugement aveugle de l'étiqueteur « besoin d'un gros modèle ? » et juge de qualité local contre cloud.
