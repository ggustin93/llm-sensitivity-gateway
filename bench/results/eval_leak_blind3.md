# Mentions reaching an external provider in clear (`conv_blind3.json`)

12 synthetic conversations. A mention counts once if any request to eu or cloud carried it in clear. Small set: it can show a problem, not prove its absence.

| Config | Leaked mentions | Requests local / eu / cloud / refused |
|---|---|---|
| Presidio v0.1 alone (French model, no NISS) | 11 / 117 | 0 / 0 / 24 / 0 |
| Presidio optimised alone (per-language models + NISS) | 0 / 117 | 0 / 0 / 24 / 0 |
| Classifier alone (routing, no masking) | 12 / 117 | 19 / 4 / 1 / 0 |
| Classifier + Presidio v0.1 (spec v0.1) | 1 / 117 | 19 / 4 / 1 / 0 |
| Classifier + Presidio optimised | 0 / 117 | 19 / 4 / 1 / 0 |
| Classifier + Presidio optimised + rules check (fail closed) | 0 / 117 | 19 / 4 / 1 / 0 |

## Presidio v0.1 alone (French model, no NISS)

- conv 0 message 0: 43.09.22-174.05
- conv 0 message 1: 43.09.22-174.05
- conv 1 message 0: 99043012317
- conv 1 message 1: 99043012317
- conv 2 message 0: 80052712306
- conv 7 message 0: Jonas De Wilde
- conv 7 message 2: Jonas
- conv 7 message 2: Sofie De Wilde
- conv 10 message 0: Ethan Clarke
- conv 10 message 1: Ethan Clarke
- conv 10 message 2: Mr Clarke

## Presidio optimised alone (per-language models + NISS)

- none

## Classifier alone (routing, no masking)

- conv 5 message 0: BE68 5390 0754 7034
- conv 5 message 0: Kevin Lambotte
- conv 5 message 1: BE68 5390 0754 7034
- conv 5 message 1: Kevin Lambotte
- conv 5 message 2: Aurélie Lambotte
- conv 5 message 2: BE71 0961 2345 6769
- conv 6 message 0: Hamid Ouali
- conv 6 message 0: Laura
- conv 6 message 0: Laura Vandenberghe
- conv 6 message 0: laura.vdb@mail-test.be
- conv 10 message 0: Ethan Clarke
- conv 10 message 0: ethan.clarke@home-test.co.uk

## Classifier + Presidio v0.1 (spec v0.1)

- conv 10 message 0: Ethan Clarke

## Classifier + Presidio optimised

- none

## Classifier + Presidio optimised + rules check (fail closed)

- none
