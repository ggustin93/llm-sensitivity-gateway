# Presidio determinism for a stateless mapping (fr_core_news_lg, spec v0.1 config)

Set `conv_blind.json`: 8 synthetic conversations written for this test, 32 messages. Small set: it can show a problem, not prove its absence.

| Check | Result |
|---|---|
| A repeat (3x) | 0 / 96 differ |
| B fresh process | 0 / 32 differ |
| C reverse order | 0 / 32 differ |
| D placeholder changed value (holds by construction once A holds) | 1 turns |
| E restored answer re-masks differently | 5 answers |
| F mapped value left in masked text (holds by construction) | 0 turns |
| G real value split over 2+ placeholders of one type | 1 / 38 values |
| H real value never masked | 1 / 38 values |
| I placeholder shared by 2+ real values | 0 placeholders |

## Differences

- {"conv": 1, "check": "G", "value": "Masson", "forms": {"Julie Masson": "[PERSON_1]", "Mme Masson": "[PERSON_3]"}}
- {"conv": 2, "check": "E", "model_wrote": "Ik bel [PERSON_2] op [PHONE_1] om de klacht van [PERSON_2] op te lossen.", "re_masked": "Ik bel [PERSON_2] op [PHONE_1] om de [PERSON_2] op te lossen."}
- {"conv": 2, "check": "D", "turn": 4, "changed": {"[PERSON_2]": ["Pieter Claes", "klacht van Pieter Claes"]}}
- {"conv": 3, "check": "H", "value": "Mr Bennett"}
- {"conv": 4, "check": "E", "model_wrote": "M. Collet peut être joint au [PHONE_1] ou sur [EMAIL_1] ; [PERSON_1] attend sa réponse.", "re_masked": "[PERSON_4] peut être joint au [PHONE_1] ou sur [EMAIL_1] ; [PERSON_1] attend sa réponse."}
- {"conv": 5, "check": "E", "model_wrote": "Ik noteer het verlof van [PERSON_2] en [PERSON_3] voor mei.", "re_masked": "[PERSON_4] [PERSON_2] en [PERSON_3] voor mei."}
- {"conv": 5, "check": "E", "model_wrote": "Genoteerd: [PERSON_2] vertrekt op 3 mei, ik bevestig via [EMAIL_1].", "re_masked": "[LOCATION_1]: [PERSON_2] vertrekt op 3 mei, [PERSON_5] via [EMAIL_1]."}
- {"conv": 7, "check": "E", "model_wrote": "Ajouté : [PERSON_1] peut appeler le [PHONE_1] ; le rendez-vous de Mme Benali reste mardi.", "re_masked": "Ajouté : [PERSON_1] peut appeler le [PHONE_1] ; le rendez-vous de [PERSON_3] reste mardi."}
