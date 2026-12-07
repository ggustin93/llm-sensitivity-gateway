# Presidio determinism for a stateless mapping (fr_core_news_lg, spec v0.1 config)

Set `conv_blind2.json`: 10 synthetic conversations written for this test, 40 messages. Small set: it can show a problem, not prove its absence.

| Check | Result |
|---|---|
| A repeat (3x) | 0 / 120 differ |
| B fresh process | 0 / 40 differ |
| C reverse order | 0 / 40 differ |
| D placeholder changed value | 0 turns |
| E restored answer re-masks differently | 6 answers |
| F mapped value left in masked text (holds by construction) | 0 turns |
| G value (template identity) with 2+ placeholders or an ambiguous mention | 3 / 33 values |
| H mention never masked | 4 / 53 mentions |
| I placeholder shared by 2+ values | 0 placeholders |

## Differences

- {"conv": 0, "check": "E", "model_wrote": "[PERSON_1] est suivie au CHU de Liège pour une insuffisance cardiaque ; NISS 51.03.12-148.37.", "re_masked": "[PERSON_1] est suivie au [LOCATION_1] [LOCATION_2] pour une insuffisance cardiaque ; NISS 51.03.12-148.37."}
- {"conv": 0, "check": "H", "mention": "51.03.12-148.37"}
- {"conv": 0, "check": "G", "person": "CHU de Liège", "placeholders": ["None"]}
- {"conv": 2, "check": "E", "model_wrote": "La marche est conseillée à Chantal Lemaire ; je lui écris sur [EMAIL_1], avec [PERSON_2] en copie.", "re_masked": "La marche est conseillée à [PERSON_4] ; je lui écris sur [EMAIL_1], avec [PERSON_2] en copie."}
- {"conv": 3, "check": "H", "mention": "78.11.05-263.91"}
- {"conv": 5, "check": "E", "model_wrote": "Pour [PERSON_3], une hospitalisation à la [PERSON_4] est à discuter ; je rappelle [PERSON_2].", "re_masked": "Pour [PERSON_3], une hospitalisation à [LOCATION_1] est à discuter ; je rappelle [PERSON_2]."}
- {"conv": 5, "check": "G", "person": "Inès Haddad", "placeholders": ["[PERSON_1]", "[PERSON_3]"]}
- {"conv": 8, "check": "E", "model_wrote": "Voor [PERSON_1]: [PERSON_2] is thuis gevallen in [PERSON_3] en heeft een heupfractuur.", "re_masked": "Voor [PERSON_1]: [PERSON_2] is thuis gevallen in [PERSON_3] en [PERSON_4]."}
- {"conv": 8, "check": "H", "mention": "dokter Jacobs"}
- {"conv": 8, "check": "G", "person": "Els Wouters", "placeholders": ["None", "[PERSON_2]"]}
- {"conv": 9, "check": "E", "model_wrote": "[PERSON_1] is referred to [PERSON_2] for exertional chest pain.", "re_masked": "[PERSON_1] is referred to [PERSON_2] for exertional [LOCATION_1] pain."}
- {"conv": 9, "check": "E", "model_wrote": "Dr Reed referred [PERSON_1]; [PERSON_2] will reply to [EMAIL_1].", "re_masked": "Dr Reed referred [PERSON_1]; [PERSON_2] reply to [EMAIL_1]."}
- {"conv": 9, "check": "H", "mention": "Dr Reed"}
