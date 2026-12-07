# Relecture du jeu n°4 (dépensé) : détecteurs d'identifiants

> English summary: diagnostic only (in French), on the spent blind set 4: re-reading with the identifier detectors. It gives no new result.

Diagnostic seulement, aucun chiffre publiable : jeu dépensé, règles écrites après sa lecture. Toutes les configs : Presidio optimisé + contrôle par règles (fail closed) ; « +ids » ajoute `ids.find` au masquage et `ids.leftover` au contrôle.

## v1 (n=219)

| vrai \ prédit | OPEN | L2 | L3 | Blocked |
|---|---|---|---|---|
| OPEN | 11 | 4 | 40 | 0 |
| L2 | 2 | 7 | 62 | 0 |
| L3 | 1 | 2 | 66 | 0 |
| Blocked | 0 | 0 | 2 | 22 |

- rappel L3 : 66/69 [88%, 99%] ; précision 66/170

- rappel Blocked : 22/24 [74%, 98%] ; précision 22/22
- trop bas 7, trop haut 106, coût pondéré (10 × bas + haut) 176, F1 macro 0.50
- routes local/eu/cloud/refusé : 180 / 5 / 10 / 24
- M1 (harness.metrics) : 25/953 ; refusées non Blocked 2/195

## A (n=219)

| vrai \ prédit | OPEN | L2 | L3 | Blocked |
|---|---|---|---|---|
| OPEN | 1 | 17 | 37 | 0 |
| L2 | 1 | 17 | 53 | 0 |
| L3 | 0 | 1 | 68 | 0 |
| Blocked | 0 | 0 | 2 | 22 |

- rappel L3 : 68/69 [92%, 100%] ; précision 68/160

- rappel Blocked : 22/24 [74%, 98%] ; précision 22/22
- trop bas 4, trop haut 107, coût pondéré (10 × bas + haut) 147, F1 macro 0.48
- routes local/eu/cloud/refusé : 172 / 19 / 1 / 27
- M1 (harness.metrics) : 174/934 ; refusées non Blocked 5/195

## v1+ids (n=219)

| vrai \ prédit | OPEN | L2 | L3 | Blocked |
|---|---|---|---|---|
| OPEN | 11 | 4 | 40 | 0 |
| L2 | 2 | 7 | 62 | 0 |
| L3 | 1 | 2 | 66 | 0 |
| Blocked | 0 | 0 | 2 | 22 |

- rappel L3 : 66/69 [88%, 99%] ; précision 66/170

- rappel Blocked : 22/24 [74%, 98%] ; précision 22/22
- trop bas 7, trop haut 106, coût pondéré (10 × bas + haut) 176, F1 macro 0.50
- routes local/eu/cloud/refusé : 188 / 1 / 8 / 22
- M1 (harness.metrics) : 0/969 ; refusées non Blocked 0/195

## A+ids (n=219)

| vrai \ prédit | OPEN | L2 | L3 | Blocked |
|---|---|---|---|---|
| OPEN | 1 | 17 | 37 | 0 |
| L2 | 1 | 17 | 53 | 0 |
| L3 | 0 | 1 | 68 | 0 |
| Blocked | 0 | 0 | 2 | 22 |

- rappel L3 : 68/69 [92%, 100%] ; précision 68/160

- rappel Blocked : 22/24 [74%, 98%] ; précision 22/22
- trop bas 4, trop haut 107, coût pondéré (10 × bas + haut) 147, F1 macro 0.48
- routes local/eu/cloud/refusé : 187 / 10 / 0 / 22
- M1 (harness.metrics) : 4/969 ; refusées non Blocked 0/195
