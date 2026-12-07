# Ablation : publiques classées L3 (A+ids), jeu n°4 dépensé, diagnostic seulement

> English summary: diagnostic only (in French), on the spent blind set 4: which signal puts public requests at L3.

n = 37 requêtes OPEN prédites L3

## Source de l'indice art. 9

- tête binaire seule : 30
- l3_cue explicite : 7

## Indices « personne » qui se déclenchent (une requête peut en avoir plusieurs)

- ner : 32
- pronoun : 30
- no_case : 27
- name2 : 17
- role : 15
- age : 6

## Combinaisons

- ner + no_case + pronoun : 9
- name2 + ner : 4
- no_case + pronoun : 3
- ner + no_case + pronoun + role : 3
- age + name2 + ner + no_case + pronoun + role : 3
- name2 + ner + no_case + pronoun + role : 3
- ner + pronoun + role : 2
- name2 + ner + no_case + pronoun : 2
