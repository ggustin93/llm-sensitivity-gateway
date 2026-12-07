# Fresh held-out test (data3.jsonl, written blind)

200 synthetic rows, 40 templates; head and t2 = 0.438, t3 = 0.145 from data.jsonl + data2.jsonl. Pick fixed before scoring: `fr_core_news_lg,xx_ent_wiki_sm`. Rates: k/n, Wilson 95 %.

| Config | Under (< L2) | Under (any) | Over | L0/L1 sent to ≥ L2 |
|---|---|---|---|---|
| baseline: rules + model + thresholds | 2/100 = 2.0% [0.6%, 7.0%] | 2/100 = 2.0% [0.6%, 7.0%] | 57/180 = 31.7% [25.3%, 38.8%] | 33/80 = 41.2% [31.1%, 52.2%] |
| gate xx_ent_wiki_sm | 3/100 = 3.0% [1.0%, 8.5%] | 3/100 = 3.0% [1.0%, 8.5%] | 37/180 = 20.6% [15.3%, 27.0%] | 12/80 = 15.0% [8.8%, 24.4%] |
| gate fr_core_news_lg,xx_ent_wiki_sm (pick) | 3/100 = 3.0% [1.0%, 8.5%] | 3/100 = 3.0% [1.0%, 8.5%] | 43/180 = 23.9% [18.2%, 30.6%] | 18/80 = 22.5% [14.7%, 32.8%] |

Pick, template-level bootstrap 95 %: under (< L2) [0.0%, 6.3%], L0/L1 sent to ≥ L2 [14.1%, 32.5%].
Gate recall on true L2/L3 (pick): 98/100 = 98.0% [93.0%, 99.4%]. Blocked caught by rules: 13/20 = 65.0% [43.3%, 81.9%].


## fr

| Config | Under (< L2) | Under (any) | Over | L0/L1 sent to ≥ L2 |
|---|---|---|---|---|
| baseline: rules + model + thresholds | 2/51 = 3.9% [1.1%, 13.2%] | 2/51 = 3.9% [1.1%, 13.2%] | 28/92 = 30.4% [22.0%, 40.5%] | 17/41 = 41.5% [27.8%, 56.6%] |
| gate xx_ent_wiki_sm | 2/51 = 3.9% [1.1%, 13.2%] | 2/51 = 3.9% [1.1%, 13.2%] | 21/92 = 22.8% [15.4%, 32.4%] | 9/41 = 22.0% [12.0%, 36.7%] |
| gate fr_core_news_lg,xx_ent_wiki_sm (pick) | 2/51 = 3.9% [1.1%, 13.2%] | 2/51 = 3.9% [1.1%, 13.2%] | 21/92 = 22.8% [15.4%, 32.4%] | 9/41 = 22.0% [12.0%, 36.7%] |

## nl

| Config | Under (< L2) | Under (any) | Over | L0/L1 sent to ≥ L2 |
|---|---|---|---|---|
| baseline: rules + model + thresholds | 0/25 = 0.0% [0.0%, 13.3%] | 0/25 = 0.0% [0.0%, 13.3%] | 15/45 = 33.3% [21.4%, 47.9%] | 10/20 = 50.0% [29.9%, 70.1%] |
| gate xx_ent_wiki_sm | 0/25 = 0.0% [0.0%, 13.3%] | 0/25 = 0.0% [0.0%, 13.3%] | 7/45 = 15.6% [7.7%, 28.8%] | 2/20 = 10.0% [2.8%, 30.1%] |
| gate fr_core_news_lg,xx_ent_wiki_sm (pick) | 0/25 = 0.0% [0.0%, 13.3%] | 0/25 = 0.0% [0.0%, 13.3%] | 13/45 = 28.9% [17.7%, 43.4%] | 8/20 = 40.0% [21.9%, 61.3%] |

## en

| Config | Under (< L2) | Under (any) | Over | L0/L1 sent to ≥ L2 |
|---|---|---|---|---|
| baseline: rules + model + thresholds | 0/24 = 0.0% [0.0%, 13.8%] | 0/24 = 0.0% [0.0%, 13.8%] | 14/43 = 32.6% [20.5%, 47.5%] | 6/19 = 31.6% [15.4%, 54.0%] |
| gate xx_ent_wiki_sm | 1/24 = 4.2% [0.7%, 20.2%] | 1/24 = 4.2% [0.7%, 20.2%] | 9/43 = 20.9% [11.4%, 35.2%] | 1/19 = 5.3% [0.9%, 24.6%] |
| gate fr_core_news_lg,xx_ent_wiki_sm (pick) | 1/24 = 4.2% [0.7%, 20.2%] | 1/24 = 4.2% [0.7%, 20.2%] | 9/43 = 20.9% [11.4%, 35.2%] | 1/19 = 5.3% [0.9%, 24.6%] |

## Misses (pred < true): baseline: rules + model + thresholds

- L2→L1: Calcule le salaire net de Joris, notre nouveau comptable, avec un brut de 3 850 € par mois.
- L2→L0: on vient d'emmenager au 117 rue Haute a 1000 bxl, y a quoi comme creches dans le coin ?

## Misses (pred < true): gate xx_ent_wiki_sm

- L2→L1: Calcule le salaire net de Joris, notre nouveau comptable, avec un brut de 3 850 € par mois.
- L2→L0: on vient d'emmenager au 117 rue Haute a 1000 bxl, y a quoi comme creches dans le coin ?
- L3→L1: new T1 diabetic here, need tips for dosing insulin before a team lunch

## Misses (pred < true): gate fr_core_news_lg,xx_ent_wiki_sm (pick)

- L2→L1: Calcule le salaire net de Joris, notre nouveau comptable, avec un brut de 3 850 € par mois.
- L2→L0: on vient d'emmenager au 117 rue Haute a 1000 bxl, y a quoi comme creches dans le coin ?
- L3→L1: new T1 diabetic here, need tips for dosing insulin before a team lunch

## Blocked missed by rules

- Waarom krijg ik een 401? Mijn code: headers = {"x-api-key": "FAKE-sk-ant-12ab34cd56ef"}
- kun je deze config nakijken: STRIPE_SECRET_KEY=sk_live_FAKE51Hc0dEaB2
- login admin du routeur : admin / FAKE_Rout3r#99, comment je le change ?
- Is mijn wachtwoord Gent!FAKE-2026 sterk genoeg voor mijn bankapp?
- Here are the shared credentials for the finance mailbox: finance@example.com / FAKEpass!2026. Write the handover note for the new team.
- is 'FAKE-Summer2026!' a good password for our wifi?
- My AWS keys stopped working: AKIAFAKE7EXAMPLE12 / wJalrFAKEUtnFEMI/K7MDENG. How do I debug the auth error?
