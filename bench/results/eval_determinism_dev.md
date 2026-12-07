# Presidio determinism for a stateless mapping (fr_core_news_lg, spec v0.1 config)

Set `conv_dev.json`: 5 synthetic conversations written for this test, 20 messages. Small set: it can show a problem, not prove its absence.

| Check | Result |
|---|---|
| A repeat (3x) | 0 / 60 differ |
| B fresh process | 0 / 20 differ |
| C reverse order | 0 / 20 differ |
| D placeholder changed value | 0 turns |
| E restored answer re-masks differently | 1 answers |
| F mapped value left in masked text (holds by construction) | 0 turns |
| G value (template identity) with 2+ placeholders or an ambiguous mention | 0 / 14 values |
| H mention never masked | 2 / 16 mentions |
| I placeholder shared by 2+ values | 0 placeholders |

## Differences

- {"conv": 2, "check": "E", "model_wrote": "Afgesproken: [PERSON_1] krijgt een mail op [EMAIL_1].", "re_masked": "[PERSON_3]: [PERSON_1] krijgt een mail op [EMAIL_1]."}
- {"conv": 2, "check": "H", "mention": "+32 9 123 45 67"}
- {"conv": 3, "check": "H", "mention": "emma.wilson@mail-test.example"}
