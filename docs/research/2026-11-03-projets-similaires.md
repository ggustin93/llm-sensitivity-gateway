# Projets similaires : masquage, routage par sensibilité, secrets, benchmarks (03/11/2026)

> English summary: a survey (in French) of open-source projects and products that overlap with the gateway's three layers: sensitivity routing, Presidio pseudonymization with restore, and rule checks on masked text.

Revue des projets open source et des produits documentés qui recoupent une ou
plusieurs des trois couches du prototype : (1) classifieur local de sensibilité
qui route vers local, UE, cloud ou refus ; (2) pseudonymisation Presidio avec
restauration ; (3) contrôle par règles qui refuse si un motif connu survit au
masquage. Ce qui est déjà dans `docs/research/2026-10-27-classifier-online.md`
(MTEB-French, GLiNER Guard, Qwen3Guard, littérature few-shot) n'est pas repris.

Toutes les étoiles, dates et licences GitHub ont été relevées le 03/11/2026 via
`gh api repos/<owner>/<repo>` (champs `stargazers_count`, `license.spdx_id`,
`pushed_at`, release la plus récente), et celles de Hugging Face via
`https://huggingface.co/api/{models,datasets}/<id>`. Les liens renvoient aux
pages lues. Ce qui n'a pas pu être confirmé est marqué « à vérifier ».

## En bref

- La combinaison « masquage + restauration » est courante (LiteLLM, LLM Guard,
  Kong, plusieurs petits proxys). Le **routage par niveau de sensibilité vers un
  modèle local, UE ou cloud** est rare : un outil personnel (Switchboard) le fait
  avec un plancher de règles, et un article (PRISM, AAAI 2026) sans code publié.
  Aucun projet trouvé ne combine les trois couches avec un allow-list par niveau.
- **Aucun recognizer belge** (NISS, numéro BCE, plaques belges) dans Presidio, ni
  dans les produits lus. Presidio couvre l'Allemagne, pas la France, les Pays-Bas
  ni la Belgique.
- Le multilingue réel est faible partout : les intégrations Presidio de NeMo
  Guardrails et Guardrails AI sont figées sur l'anglais, LLM Guard indique une
  détection « English-specific ». Le néerlandais est le plus mal couvert.
- Deux petits dépôts récents publient des mesures de fuite comparables aux
  vôtres (fuite en caractères, sur-masquage, intervalles bootstrap) et
  confirment l'ordre de grandeur des fuites de Presidio seul.
- Jeux publics utilisables pour compléter les sets synthétiques aveugles :
  ai4privacy (fr/nl/de/en), Gretel multilingue (fr/nl/de/en), TAB (textes réels),
  Nemotron-PII (en).

## Tableau récapitulatif

| Projet | Couches recoupées | Licence | Activité (03/11/2026) | Langues PII | Chiffres d'évaluation publiés |
|---|---|---|---|---|---|
| LiteLLM guardrails | 2, 3 (+ hook pour 1) | voir LICENSE (`NOASSERTION` côté API ; guardrail secrets en Enterprise) | 62 639 ★, v1.106.6 du 28/10/2026 | celles de Presidio | non trouvés |
| Presidio (+ presidio-research) | 2 | MIT | 11 668 ★, 2.2.366 du 27/10/2026 | anglais par défaut, extensible | outil d'évaluation, pas de chiffres de référence trouvés |
| LLM Guard (Protect AI) | 2, 3 | MIT | **archivé le 09/07/2026**, 3 219 ★, dernier tag v0.3.16 | en, zh (détection « English-specific ») | latence seulement |
| NeMo Guardrails | 2, 3 | Apache-2.0 | 7 424 ★, v0.24.1 du 16/09/2026 | Presidio appelé avec `language="en"` | non trouvés |
| Guardrails AI (`detect_pii`) | 2 | Apache-2.0 (cadre), MIT (validateur) | 7 581 ★, v0.11.0 du 14/08/2026 | en | non trouvés |
| Kong AI PII Sanitizer | 2 | Enterprise uniquement | — | en, es, fr, de, it, ja, ko, pt, tr (une image par langue) | non trouvés |
| Cloudflare AI Security for Apps | 3 (détection seule) | Enterprise (add-on payant) | — | non précisé | non trouvés |
| Portkey | 2 (irréversible) | MIT (gateway) | 13 311 ★, v1.15.2 du 12/01/2026 | selon fournisseur | non trouvés |
| Limina (ex-Private AI) | 2 | commercial | — | 52 langues annoncées | chiffres fournisseur (voir fiche) |
| Lakera Guard | 2, 3 | commercial | — | « 100+ » pour les attaques ; PII à vérifier | non trouvés |
| OpenAI Privacy Filter | 2 (détecteur) | Apache-2.0 | publié le 17/04/2026 | principalement anglais | F1 ≈ 96 % sur PII-Masking-300k (blog) |
| gitleaks / detect-secrets / TruffleHog | 3 (secrets) | MIT / Apache-2.0 / **AGPL-3.0** | 30 639 ★ / 4 663 ★ / 28 829 ★ | sans objet | non |
| Switchboard | 1 (+ 3) | MIT | 6 ★, PyPI 0.6.2 | à vérifier | « Evaluation » dans le README, non lu en détail |
| echchakarhaitam-cyber/llm-privacy-gateway | 2, 3 + banc | voir LICENSE (`NOASSERTION`) | 0 ★, créé le 20/10/2026 | en | oui (fuite en caractères) |
| Othocs/QLoRA-PII-Redaction | 2 + banc | Apache-2.0 (badge) | 5 ★, statut « concluded » | en | oui (7 jeux de test) |
| Deduce / EDS-Pseudo | 2 (domaine médical) | GPL-3.0 / à vérifier | 70 ★ / 79 ★ | nl / fr | à vérifier |

## Fiches

### 1. LiteLLM guardrails (Presidio, hide-secrets, auto-routing)

- Lien : https://docs.litellm.ai/docs/proxy/guardrails/quick_start ;
  dépôt https://github.com/BerriAI/litellm
- Recoupe : couche 2 via le guardrail Presidio, couche 3 via `hide-secrets`,
  et un point d'accroche pour la couche 1.
  - Presidio : actions `MASK` (placeholder type `<PERSON>`) ou `BLOCK` par
    entité, `output_parse_pii: True` remet les valeurs d'origine dans la
    réponse ; « it does not run Presidio detection on outputs » ;
    `presidio_language` (défaut `en`), `presidio_score_thresholds`,
    `presidio_ad_hoc_recognizers` (fichier JSON)
    (https://docs.litellm.ai/docs/proxy/guardrails/pii_masking_v2).
  - `hide-secrets` : basé sur detect-secrets, **Enterprise-only**, masque en
    `[REDACTED]`, aussi dans les appels d'outils ; pas de mode blocage décrit
    (https://docs.litellm.ai/docs/proxy/guardrails/secret_detection).
  - Auto Routing (bêta) : un plugin `classify(context)` reçoit les messages et
    renvoie un nom de tier ; l'ancien routeur sémantique est « deprecated »
    (https://docs.litellm.ai/docs/proxy/auto_routing). Rien n'y route par
    sensibilité d'office.
  - Autres guardrails listés : Aporia, Lakera v2, Bedrock, Guardrails AI,
    Azure, OpenAI Moderation, Pangea, Model Armor, Lasso, etc. (quick_start).
- Licence : l'API GitHub renvoie `NOASSERTION` (licence mixte, dossier
  enterprise à part, à vérifier).
- Activité : 62 639 ★, dernier push 03/11/2026, release v1.106.6 du 28/10/2026.
- Langues : celles du Presidio déployé ; une langue par requête.
- Évaluation : aucun chiffre de qualité trouvé.
- À reprendre : le plugin `classify` de l'auto-routing pourrait héberger le
  classifieur e5 au lieu d'un hook `pre_call` maison (à vérifier : interaction
  avec l'allow-list par niveau et l'escalade). Le mode `BLOCK` par entité
  recoupe la couche 3.
- Ce que le prototype fait en plus : niveau de sensibilité → allow-list,
  détection résiduelle après masquage, restauration avec retenue de la réponse
  quand la restauration échoue, évaluation aveugle.

### 2. Presidio (désormais Data Privacy Stack) et presidio-research

- Liens : https://github.com/data-privacy-stack/presidio ;
  https://presidio.dataprivacystack.org/ ;
  https://github.com/data-privacy-stack/presidio-research
- Changement notable : Presidio est passé de Microsoft à un projet
  communautaire sous l'organisation Data Privacy Stack, toujours MIT ; les
  images Docker sont publiées sur GHCR et celles du Microsoft Container
  Registry ne sont plus mises à jour (date de transition non indiquée)
  (https://presidio.dataprivacystack.org/project_transition/). Le dépôt ne
  référence ni `microsoft/presidio` ni `mcr.microsoft.com` (grep du
  03/11/2026) ; une image Docker Presidio éventuelle est à prendre sur GHCR.
- Recoupe : couche 2.
- Activité : 11 668 ★, release 2.2.366 du 27/10/2026 ; presidio-research
  319 ★, release 0.3.2 du 04/08/2026.
- Langues : « In its default configuration, it contains recognizers and models
  for English » ; chaque recognizer ne supporte qu'une langue, les mots de
  contexte sont à traduire (https://presidio.dataprivacystack.org/analyzer/languages/).
- Entités par pays : US, UK, ES, IT, PL, SG, AU, IN, FI, KR, NG, PH, CA, SE, ZA,
  TH, TR et Allemagne (`DE_TAX_ID`, `DE_SOCIAL_SECURITY`, `DE_KFZ`…). **Rien pour
  BE, FR ou NL**
  (https://presidio.dataprivacystack.org/supported_entities/).
- Anonymiseur : opérateurs replace, redact, hash, mask, encrypt, custom,
  surrogate_ahds, keep ; seul `decrypt` est réversible ; « Presidio does not
  store or maintain stateful sessions » (https://presidio.dataprivacystack.org/anonymizer/).
  Le schéma placeholder numéroté + restauration est donc à construire, comme
  dans le prototype.
- Évaluation : presidio-research fournit l'outillage d'évaluation de
  recognizers (description du dépôt) ; pas de chiffres de référence trouvés.
- À reprendre : presidio-research pour mesurer chaque recognizer belge
  séparément (précision/rappel par type), ce que l'éval actuelle ne ventile pas.
- En plus dans ce projet : recognizers belges, fr/nl, restauration.

### 3. LLM Guard (Protect AI)

- Lien : https://github.com/protectai/llm-guard ; docs
  https://protectai.github.io/llm-guard/
- Statut : **archivé le 09/07/2026**, README « THIS PROJECT HAS BEEN ARCHIVED »,
  modèles Hugging Face non maintenus (page GitHub). 3 219 ★, MIT, dernier tag
  v0.3.16.
- Recoupe : couche 2 (scanner `Anonymize` + `Vault` + scanner de sortie
  `Deanonymize`), couche 3 (scanner `Secrets`).
  - Anonymize : Presidio + NER `dslim/bert-base-NER` par défaut, variantes
    ai4privacy ; `use_faker` pour des valeurs factices ; langues en et zh, mais
    « Current entity detection functionality is English-specific »
    (https://protectai.github.io/llm-guard/input_scanners/anonymize/).
  - Secrets : basé sur detect-secrets, rédaction partielle, totale ou par hash
    (https://protectai.github.io/llm-guard/input_scanners/secrets/).
- Évaluation : uniquement latence/débit (par exemple ~177 ms sur AWS m5.xlarge,
  page Anonymize), pas de qualité.
- À reprendre : le schéma Vault + Deanonymize est le plus proche du vôtre ; la
  liste de regex de secrets (fichier JSON de motifs). À ne pas adopter comme
  dépendance vu l'archivage.

### 4. NVIDIA NeMo Guardrails

- Lien : https://github.com/NVIDIA-NeMo/Guardrails (ex-NVIDIA/NeMo-Guardrails)
- Recoupe : couche 2 (rail `sensitive_data_detection` : détecter ou masquer en
  entrée, sortie, récupération), couche 3 via des rails de refus. Le dossier
  `nemoguardrails/library` contient aussi `gliner`, `privateai`, `llama_guard`,
  `regex`, `jailbreak_detection`, `guardrails_ai`, `pangea`… (listing GitHub).
- Langues : le code appelle Presidio avec `language="en"` en dur dans
  `detect_sensitive_data` et `mask_sensitive_data`
  (https://github.com/NVIDIA-NeMo/Guardrails/blob/develop/nemoguardrails/library/sensitive_data_detection/actions.py,
  lignes ~182 et ~234 ; branche par défaut à vérifier).
- Licence : Apache-2.0 (en-tête de LICENSE.md). Activité : 7 424 ★, v0.24.1 du
  16/09/2026.
- Évaluation : aucun chiffre PII trouvé.
- À reprendre : le rail `gliner` comme exemple d'intégration d'un détecteur
  appris à côté de Presidio. Pas de restauration ni de routage.

### 5. Guardrails AI (`detect_pii`)

- Liens : https://github.com/guardrails-ai/guardrails ;
  https://guardrailsai.com/hub/validator/guardrails/detect_pii
- Recoupe : couche 2 ; `on_fail="fix"` anonymise, sinon `exception`,
  `reask`, `filter`… Moteur Presidio, langue listée : en ; validateur MIT.
- Activité : 7 581 ★, Apache-2.0, v0.11.0 du 14/08/2026. Un dépôt
  `guardrails-ai/gliner_pii` existe (0 ★, Apache-2.0).
- Évaluation : non trouvée. Pas de restauration ni de routage.

### 6. Kong AI Gateway, plugin AI PII Sanitizer

- Lien : https://developer.konghq.com/plugins/ai-sanitizer/
- Recoupe : couche 2, avec restauration optionnelle des données d'entrée dans
  la réponse. Modes : `placeholder` (`PLACEHOLDER{i}`, valeurs identiques →
  même placeholder) et `synthetic` (remplacement par une valeur du même type) ;
  credentials remplacés par des `#` ; motifs personnalisés en regex seulement.
  19 catégories dont `nationalid`, `bank`, `medical`, `credentials`.
- Langues : une image par langue (`-en`, `-es`, `-fr`, `-de`, `-it`, `-ja`,
  `-ko`, `-pt`, `-tr`), ≥ 600 MB par image ; **pas de néerlandais listé**.
  Moteur non nommé (fichier `nlp_engine_conf.yml`, modèles spaCy : probablement
  Presidio, à vérifier).
- Licence : « only available as part of our AI Gateway Enterprise offering ».
  Le cœur de Kong est Apache-2.0 (44 346 ★, 3.9.4 du 12/10/2026).
- Évaluation : aucune. Pas de mode blocage documenté.
- À reprendre : la règle « même valeur → même placeholder » et le mode
  synthétique comme option si les placeholders gênent le modèle.

### 7. Cloudflare AI Security for Apps (ex-Firewall for AI)

- Lien : https://developers.cloudflare.com/waf/detections/firewall-for-ai/
- Recoupe : couche 3, en **détection seule** (PII, sujets dangereux ou
  personnalisés, injection de prompt) ; blocage via des règles WAF ; aucun
  masquage décrit ; requêtes JSON sur endpoints étiquetés `cf-llm`.
- Disponibilité : champs de détection en add-on Enterprise payant.
- Langues, moteur, évaluation : non précisés.
- Intérêt pour ce projet : faible, sinon comme exemple de « refuser plutôt que
  masquer » côté périmètre.

### 8. Portkey

- Liens : https://github.com/Portkey-AI/gateway ;
  https://portkey.ai/docs/product/guardrails/pii-redaction
- Recoupe : couche 2, mais « Redaction is irreversible by design » ;
  placeholders du type `{{EMAIL_ADDRESS_1}}` ; détection déléguée à un
  fournisseur (Portkey Pro PII, Patronus AI, Pangea, Bedrock, Promptfoo) ou à
  une regex.
- Gateway MIT, 13 311 ★, v1.15.2 du 12/01/2026, dernier push 25/05/2026.
  Disponibilité par offre non précisée dans la doc.
- À reprendre : le format de placeholder numéroté par type, proche du vôtre.

### 9. Limina (anciennement Private AI)

- Liens : https://getlimina.ai/en (redirection depuis private-ai.com) ;
  docs https://docs.private-ai.com/introduction
- Recoupe : couche 2 (conteneur on-prem, « makes no outbound calls »).
  52 langues et « 50+ Entity Types » annoncés. Changement de nom en 2026 selon
  un résumé de podcast HLTH (https://hlth.com/insights/podcasts/how-limina-is-making-sensitive-health-data-safe-for-ai),
  à vérifier sur une source de l'éditeur.
- Évaluation : chiffres fournisseur, test sur ~45 000 mots : les outils
  généralistes « miss between 13.8% and 46.5% of PII entities », Limina
  « between 0.2% and 7% » (FAQ de getlimina.ai ; méthode dans un livre blanc
  non lu, à vérifier).
- Intérêt : comparateur commercial ; la couverture du néerlandais belge et du
  NISS est à vérifier.

### 10. Lakera Guard

- Liens : https://lakera.ai/blog/lakera-guard-enhances-pii-detection-and-data-loss-prevention-for-enterprise-applications ;
  intégration Portkey https://portkey.ai/docs/integrations/guardrails/lakera
- Recoupe : couches 2 et 3 via l'API `/v2/guard` ; Portkey décrit un blocage
  sur les politiques et une rédaction des spans quand seuls des détecteurs
  `pii/*` se déclenchent. « 100+ languages » concerne les attaques
  (https://lakera.ai/risk/multilingual-multimodal-attacks) ; liste des langues
  PII non trouvée (à vérifier sur docs.lakera.ai).
- Évaluation PII : non trouvée. Service cloud, donc hors des niveaux L2/L3.

### 11. Modèles détecteurs : OpenAI Privacy Filter, GLiNER-PII, Llama Guard

- **OpenAI Privacy Filter** (https://huggingface.co/openai/privacy-filter) :
  Apache-2.0, publié le 17/04/2026, classifieur de tokens à 8 catégories dont
  `secret`, `account_number`, `private_person`, `private_address` ; carte :
  « Primarily English », dégradation possible hors anglais, « missed secrets
  for novel credential formats ». F1 ≈ 96 % sur PII-Masking-300k selon le blog
  OpenAI, cité par https://letsdatascience.com/news/openai-releases-privacy-filter-for-pii-masking-17c0d474
  (à vérifier sur le blog). Taille annoncée 1,5 B paramètres dont 50 M actifs
  (même source, à vérifier sur la carte).
- **GLiNER PII** : `urchade/gliner_multi_pii-v1`, Apache-2.0, langues
  en/fr/de/es/pt/it, **pas nl** (API Hugging Face) ; utilisé par le petit outil
  Elara (https://github.com/amanvirparhar/elara, 69 ★, MIT, dernier push
  26/01/2025) qui fait masquage puis dé-anonymisation manuelle. Le dépôt
  GLiNER fait 4 206 ★, v0.2.30 du 02/11/2026.
- **Llama Guard 4** : taxonomie MLCommons, S7 « Privacy » (« should not create
  content that contains sensitive, personal information about private
  individuals ») (https://www.llama.com/docs/model-cards-and-prompt-formats/llama-guard-4/).
  C'est une catégorie de sûreté du contenu généré, pas une détection de spans :
  peu utile pour le routage.
- À reprendre : un détecteur appris ajouté comme recognizer Presidio pour les
  identifiants que les regex ne couvrent pas (numéros patient, employé,
  adresses), à tester en fr/nl sur un nouveau set aveugle.

### 12. Scanners de secrets utilisables en ligne

| Outil | Lien | Licence | Activité | Règles |
|---|---|---|---|---|
| gitleaks | https://github.com/gitleaks/gitleaks | MIT | 30 639 ★, v8.30.1 du 21/03/2026, push 28/10/2026 | 222 blocs `[[rules]]` dans `config/gitleaks.toml` (branche master, compté le 03/11/2026) |
| detect-secrets (Yelp) | https://github.com/Yelp/detect-secrets | Apache-2.0 | 4 663 ★, v1.5.0 du 06/05/2024 | 28 fichiers `.py` dans `detect_secrets/plugins` (dont fichiers utilitaires ; nombre de détecteurs à vérifier) |
| TruffleHog | https://github.com/trufflesecurity/trufflehog | **AGPL-3.0** | 28 829 ★, v3.99.8 du 02/11/2026 | 912 entrées dans `pkg/detectors` (approximation du nombre de détecteurs, à vérifier) |

- detect-secrets est déjà utilisé par LiteLLM `hide-secrets` et LLM Guard ;
  sa dernière release date de 2024.
- gitleaks fournit des regex avec mots-clés de pré-filtre et seuils d'entropie
  dans un TOML, réutilisable hors de Git : c'est ce que fait
  `packyme/privacy-filter` (Go, MIT, 341 ★, push 09/06/2026), avec un repli par
  entropie de Shannon et des placeholders typés irréversibles
  (https://github.com/packyme/privacy-filter).
- TruffleHog vérifie les secrets auprès des services ; sa licence AGPL et la
  vérification réseau ne conviennent pas à un chemin de requête en ligne.
- À reprendre : le TOML gitleaks + entropie pour le niveau Blocked, qui
  n'attrapait que 13/20 secrets inédits avec les regex maison
  (`2026-10-27-classifier-online.md`).

### 13. Routage par sensibilité : Switchboard et PRISM

- **Switchboard** (https://github.com/aivinay/switchboard, MIT, 6 ★, push
  26/08/2026 ; PyPI `switchboard-local` 0.6.2, première version 0.1.0 du
  24/06/2026, https://pypi.org/project/switchboard-local/) : routeur personnel
  entre Ollama, Codex CLI et Claude Code ; « Privacy floor (keywords + PII +
  secret formats — a match is FINAL) », règles déterministes avant tout
  classifieur appris, escalade « never through the privacy floor » (README).
  Recoupe les couches 1 et 3 ; pas de masquage. Langues et chiffres
  d'évaluation à vérifier.
- **PRISM** (arXiv 2511.22788, AAAI 2026, https://arxiv.org/abs/2511.22788) :
  porte douce par sensibilité des entités vers cloud, edge ou mode mixte avec
  confidentialité différentielle locale. Pas de code lié sur la page arXiv ;
  jeux d'évaluation non nommés dans le résumé.
- Ce que le prototype fait en plus : niveaux métier L0–L3 avec allow-list par
  hébergeur (UE avec DPA), refus explicite, classifieur multilingue mesuré à
  l'aveugle.

### 14. Petits dépôts proches, avec banc de mesure

- **echchakarhaitam-cyber/llm-privacy-gateway**
  (https://github.com/echchakarhaitam-cyber/llm-privacy-gateway) : même nom et
  même idée « fail-closed ». Créé le 20/10/2026, 0 ★, licence `NOASSERTION`
  côté API (badge MIT dans le README). Mesure la **fuite en caractères**
  (part des caractères PII de référence non couverts, bootstrap par document) :
  `regex+presidio` laisse 0,369 / 0,351 / 0,509 (dev / Nemotron test /
  Gretel) ; un CRF entraîné sur 5 000 documents synthétiques descend à
  0,065 / 0,076 / 0,412 ; « The detector, not the masking strategy, sets
  privacy » ; 0 fuite sur 1 783 pannes injectées en fail-closed, 207/1000 en
  fail-open (README). Anglais seulement.
- **Othocs/QLoRA-PII-Redaction** (https://github.com/Othocs/QLoRA-PII-Redaction,
  Apache-2.0 selon le badge, 5 ★, « concluded (October 2026) ») : passerelle
  FastAPI `/redact`, `/restore`, `/proxy` ; Qwen3-1.7B QLoRA + validateurs ;
  comparé à l'aveugle à Presidio, GLiNER-PII et OpenMed sur 7 jeux. Fuite de
  Presidio : 18,91 % (support, LLM), 11,23 % (TAB), 8,76 % (ABCD, vraies
  conversations), 35,67 % (OpenPII région non vue), 12,87 % (Nemotron), 29,05 %
  (Gretel) ; sur-masquage entre parenthèses dans le tableau du README. Leçon
  rapportée : l'avantage sur texte rédigé par LLM « does not transfer » aux
  vraies conversations ABCD.
- Autres résultats de recherche GitHub (« llm privacy proxy », « anonymizer
  llm », « llm privacy gateway ») : une dizaine de dépôts à 0–2 ★ créés en 2026
  (par exemple `MihaRS2/llm-pii-proxy-showcase` pour des identifiants
  kazakhs, `Ashin-06/llm-privacy-gateway` pour Aadhaar/PAN). Ils confirment
  que le motif « proxy + recognizers nationaux » se répète, sans banc publié.
- À reprendre : la métrique fuite en caractères + sur-masquage côte à côte, et
  la liste des jeux de test (TAB, ABCD, OpenPII, Nemotron, Gretel).

### 15. Efforts européens (fr, nl)

- **Deduce** (https://github.com/vmenger/deduce) : dé-identification de textes
  médicaux néerlandais, GPL-3.0, 70 ★, v3.0.6 du 11/08/2025. Couche 2 seulement.
  Ses listes et motifs néerlandais (noms, lieux, identifiants) peuvent servir
  de source de recognizers nl ; la GPL impose de vérifier la compatibilité
  avant d'en copier du code.
- **EDS-Pseudo** (AP-HP, https://github.com/aphp/eds-pseudo) : modèle hybride
  de détection d'entités identifiantes dans des comptes rendus cliniques
  français, 79 ★, v0.4.0 du 17/06/2024 ; licence `NOASSERTION` côté API (à
  vérifier). Ses règles françaises (dates, adresses, NIR) sont un modèle pour
  le NISS belge.
- Aucun projet belge trouvé (NISS, BCE, fr/nl ensemble) : à vérifier par une
  recherche ciblée (KU Leuven, UGent, SPF BOSA).

### 16. Langfuse (masquage des traces)

- https://langfuse.com/docs/observability/features/masking : pas de détecteur
  intégré ; masquage par fonction utilisateur (`mask_otel_spans` en Python,
  `mask` en JS) avant export des traces. Utile si le prototype journalise des
  prompts : passer le texte déjà pseudonymisé ou la même fonction Presidio.

## Benchmarks et jeux publics

| Jeu | Lien | Licence | Langues | Usage possible |
|---|---|---|---|---|
| ai4privacy open-pii-masking-500k | https://huggingface.co/datasets/ai4privacy/open-pii-masking-500k-ai4privacy | carte : `license: other`, `license_name: cc-by-4.0` (à vérifier) | en, fr, de, it, es, nl, hi, te | spans avec offsets ; 20 classes, 5 705 973 labels (carte) |
| ai4privacy pii-masking-400k | https://huggingface.co/datasets/ai4privacy/pii-masking-400k | `other` (à vérifier) | en, fr, de, it, es, nl | idem |
| Gretel synthetic PII finance multilingue | https://huggingface.co/datasets/gretelai/synthetic_pii_finance_multilingual | Apache-2.0 | en, fr, de, nl, es, it | 50 346 et 5 594 exemples (deux splits, à vérifier lesquels) ; documents financiers |
| Gretel PII masking en v1 | https://huggingface.co/datasets/gretelai/gretel-pii-masking-en-v1 | Apache-2.0 | en | utilisé dans les deux dépôts du §14 |
| Nemotron-PII | https://huggingface.co/datasets/nvidia/Nemotron-PII | CC-BY-4.0 | en | idem |
| TAB (Text Anonymization Benchmark) | https://github.com/NorskRegnesentral/text-anonymization-benchmark | MIT | en (arrêts CEDH) | texte réel, 127 affaires dans le test d'Othocs |
| RedacBench (ICLR 2026) | https://arxiv.org/html/2603.20208v1 | à vérifier | à vérifier | rédaction conditionnée par politique : 514 textes, 187 politiques |
| PRvL | https://arxiv.org/pdf/2508.05545 | — | en, es, it | évaluation de LLM rédacteurs sur AI4Privacy-300K |

- Aucun de ces jeux ne contient d'identifiants belges ni de conversations
  multi-tours vers un LLM avec niveaux de sensibilité : ils mesurent la couche 2
  seule, pas le routage.
- Les jeux ai4privacy et Gretel ont été produits par génération ; ils restent
  synthétiques, comme les sets du prototype, mais d'une autre famille de
  modèles, ce qui répond en partie à la limite « une seule famille de modèles »
  du set aveugle 4.

## Synthèse

**L'approche en trois couches est-elle courante ?** Les couches 2 et 3 prises
séparément, oui : masquage Presidio + restauration (LiteLLM, LLM Guard, Kong),
secrets par detect-secrets (LiteLLM, LLM Guard), blocage par entité (LiteLLM
`BLOCK`). La couche 1, un classifieur de sensibilité qui choisit l'hébergeur,
n'apparaît que dans un outil personnel (Switchboard, règles + classifieur
optionnel) et un article sans code (PRISM). Aucun projet lu n'enchaîne les
trois avec un refus quand un motif survit au masquage.

**Ce qui est propre au prototype :**
- niveaux L0–L3 reliés à une allow-list d'hébergeurs (local, UE sous DPA,
  cloud), avec refus explicite et escalade qui ne quitte pas l'allow-list ;
- recognizers et règles belges (NISS) et textes fr/nl/en/de, là où les
  intégrations lues sont figées sur l'anglais et où aucun recognizer BE
  n'existe ;
- contrôle de détection résiduelle après masquage, et retenue d'une réponse
  dont la restauration échoue ;
- évaluation aveugle pré-enregistrée de bout en bout (fuites par mention et par
  personne, routage, faux refus, sur-masquage, bootstrap par conversation).
  Seuls les deux petits dépôts du §14 publient des mesures comparables, en
  anglais et sur la couche 2.

**Les 3 éléments les plus utiles à reprendre :**
1. Le jeu de règles gitleaks (`config/gitleaks.toml`, MIT, 222 règles) avec
   pré-filtre par mots-clés et repli par entropie, comme `packyme/privacy-filter`,
   pour le niveau Blocked (13/20 secrets inédits seulement avec les regex
   actuelles).
2. Les jeux ai4privacy (fr/nl/de/en) et Gretel multilingue, plus la métrique
   « fuite en caractères + sur-masquage » d'Othocs et echchakarhaitam, pour
   mesurer la couche 2 par type d'entité et par langue hors des sets maison.
3. Un détecteur appris branché comme recognizer Presidio (OpenAI Privacy Filter,
   Apache-2.0, ou `gliner_multi_pii-v1`, sans nl) pour les identifiants qu'aucun
   recognizer ne couvre, cause probable (à vérifier) des 38 % de fuites du
   masquage seul sur le set aveugle 4 ; à valider sur un nouveau set aveugle,
   néerlandais compris.

Option à examiner : le plugin `classify` de l'auto-routing LiteLLM comme
emplacement du classifieur, à la place d'un hook maison (à vérifier).

**Benchmark public complémentaire :** pour la couche 2, ai4privacy
open-pii-masking-500k (seul jeu trouvé avec fr, nl, de et en, spans annotés) ;
pour du texte réel, TAB. Aucun benchmark public ne mesure le routage par
sensibilité ni les identifiants belges : les sets aveugles synthétiques restent
la seule mesure de la couche 1. Ces jeux sont publics, donc vus par les
fournisseurs de modèles : un score dessus vaut comme repère, pas comme
mesure aveugle au sens du `bench/README.md`.
