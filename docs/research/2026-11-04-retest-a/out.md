# Relecture du jeu n°4 (dépensé) : règles secrets et challenger A

> English summary: diagnostic only (in French), on the spent blind set 4: re-reading with the secret rules and an alternative classifier. It gives no new result.

Diagnostic seulement, aucun chiffre publiable : les règles ont été écrites après avoir vu les cas du jeu n°4, puis
resserrées une fois sur 3 faux positifs vus au premier passage. Le gain se juge sur le jeu n°5.
Toutes les configs : Presidio optimisé + contrôle par règles (fail closed). Script : `retest.py` dans sa version du commit `401df1f` (la version suivante écrit `out_ids.md`).

Lecture :
- Secrets refusés 22/24 (17/24 avant), 0 faux refus dus aux règles de secrets (7 avant).
- A ne réduit pas le « trop haut » (107 contre 106 pour v1) : 24 des 37 publiques classées L3 n'ont aucun indice
  `l3_cue`, c'est le classifieur binaire « art. 9 ? » qui les monte. A_gate (L3 seulement avec une personne) = A.
- A envoie 19 requêtes en eu au lieu de 5 : M1 passe de 25/953 à 174/934, surtout `b4-P2-10` (96) et `b4-P5-07` (73).
  Le faible taux de v1 vient de ce qu'il garde presque tout en local ; le masquage des longs exports est le maillon faible.
- « mentions envoyées en clair » ci-dessous compte par requête (avec répétitions) ; M1 de `harness.metrics` : v1 25/953, A 174/934.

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
- mentions envoyées en clair : 42/107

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
- mentions envoyées en clair : 222/345

## A_gate (n=219)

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
- mentions envoyées en clair : 222/345
