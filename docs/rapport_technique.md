# Rapport technique - Assistant intelligent de recommandation d'événements culturels

POC réalisé pour Puls-Events - agenda « Que faire à Paris » (Open Agenda) - décembre 2026.

## 1. Objectifs du projet

**Contexte.** Puls-Events développe une plateforme de recommandations culturelles
personnalisées et veut tester un chatbot capable de répondre aux questions des
utilisateurs sur les événements à venir. La mission consiste à livrer un POC
complet : système RAG, API REST, évaluation et démonstration conteneurisée.

**Problématique.** Un LLM seul ne connaît pas la programmation culturelle de la
semaine et invente volontiers des événements plausibles. Un système RAG
(Retrieval-Augmented Generation) résout ces deux défauts : il recherche d'abord
les fiches d'événements pertinentes dans une base vectorielle mise à jour depuis
Open Agenda, puis demande au LLM de rédiger une réponse fondée uniquement sur
ces fiches. Les réponses sont donc à jour, sourcées et vérifiables, sans
réentraînement de modèle.

**Objectif du POC.** Démontrer :
- la faisabilité technique d'une chaîne LangChain + FAISS + modèle Mistral
  alimentée par des données réelles ;
- la valeur métier : réponses utiles à des questions de grand public
  (« un concert de jazz ce soir ? ») et comportement prudent hors périmètre ;
- une performance mesurée sur un jeu de test annoté.

**Périmètre.**
- Zone : Paris et proche banlieue (agenda officiel « Que faire à Paris »,
  UID 648405, licence ouverte Etalab 2.0).
- Période : événements en cours ou à venir au 11 décembre 2026, dont la fin
  est postérieure à la fenêtre d'un an exigée ; les dates couvertes vont du
  19 août 2026 au 10 décembre 2027.
- Volume : 2 581 événements récupérés, 2 557 après nettoyage, 13 440 chunks indexés.

## 2. Architecture du système

### Schéma global (UML)

Diagramme de composants :

```mermaid
flowchart LR
    subgraph Sources
        OA[API Open Agenda v2]
    end
    subgraph Ingestion["src/ingestion"]
        C[openagenda_client.py<br/>pagination + retry]
        N[clean.py<br/>normalisation, doublons, récence]
    end
    subgraph Vectorisation["src/vectorstore"]
        S[Découpage en chunks<br/>450 car. / 80 recouvrement]
        E[Embeddings<br/>fastembed MiniLM multilingue 384 d]
        F[(Index FAISS<br/>IndexFlatL2 + docstore)]
    end
    subgraph RAG["src/rag/chain.py"]
        R[Retriever hybride<br/>FAISS + BM25, fusion RRF]
        P[Prompt anti-hallucination]
        L[Ministral 3 3B<br/>via Ollama]
    end
    subgraph API["api/ (FastAPI, Docker)"]
        A1[POST /ask]
        A2[POST /rebuild]
        A3[GET /health, /metadata]
    end
    U[Utilisateur / service métier]

    OA --> C --> N --> S --> E --> F
    U --> A1 --> R
    F --> R --> P --> L --> A1
    A2 -. relance .-> C
```

Diagramme de séquence d'une question :

```mermaid
sequenceDiagram
    participant U as Client
    participant API as FastAPI /ask
    participant RAG as RAGAssistant
    participant IDX as FAISS + BM25
    participant LLM as Ministral 3 (Ollama)
    U->>API: POST /ask {question, top_k}
    API->>API: validation Pydantic (3-500 car., top_k 1-10)
    API->>RAG: ask(question, top_k)
    RAG->>IDX: recherche vectorielle + mots-clés (4 x top_k chunks)
    IDX-->>RAG: chunks classés (fusion RRF)
    RAG->>RAG: 1 chunk par événement, événements terminés écartés
    RAG->>LLM: prompt système + contexte + question
    LLM-->>RAG: réponse
    RAG-->>API: réponse + sources + latence
    API-->>U: 200 JSON (ou 422 / 502 / 503)
```

### Rôle de chaque composant

| Composant | Rôle |
|---|---|
| `src/ingestion/openagenda_client.py` | Récupère les événements page par page (100 par page) avec le curseur `after[]`, rejoue les erreurs transitoires (429, 5xx, réseau) avec backoff exponentiel. |
| `src/ingestion/clean.py` | Choisit la langue française, retire HTML/Markdown/espaces insécables, harmonise les villes, supprime doublons, événements sans titre et événements trop anciens, construit le texte indexé. |
| `src/vectorstore/build_index.py` | Découpe en chunks, calcule les embeddings par lots, construit et sauvegarde l'index FAISS et son fichier de métadonnées. |
| `src/rag/chain.py` | Recherche hybride, sélection des événements, prompt et appel du LLM (chaîne LangChain `prompt | llm | parser`). |
| `api/main.py`, `api/schemas.py` | API REST FastAPI, validation des entrées, codes d'erreur, documentation Swagger. |
| `scripts/` | Pipeline complet en une commande, démo, recherche d'agenda. |
| `eval/` | Jeu de test annoté et script d'évaluation automatique. |
| `Dockerfile`, `docker-compose.yml` | Conteneurisation de l'API ; Ollama reste sur l'hôte. |

### Technologies utilisées

| Besoin | Choix |
|---|---|
| Langage | Python 3.12 |
| Orchestration RAG | LangChain 0.3 (`langchain-core`, `langchain-community`) |
| Base vectorielle | FAISS (`faiss-cpu` 1.9) |
| Recherche par mots-clés | BM25 (`rank-bm25`) |
| Embeddings | fastembed (ONNX) - `paraphrase-multilingual-MiniLM-L12-v2` ; option `mistral-embed` |
| LLM | Ministral 3 3B (Mistral AI, open weights) servi par Ollama ; option API Mistral `open-mistral-nemo` |
| API | FastAPI + Uvicorn, Pydantic v2 |
| Tests / évaluation | pytest, pytest-cov, Ragas (optionnel), métriques lexicales et sémantiques maison |
| Conteneurisation | Docker, Docker Compose |
| CI | GitHub Actions |

## 3. Préparation et vectorisation des données

### Source de données

- API : `GET https://api.openagenda.com/v2/agendas/648405/events`
- Paramètres : `size=100`, `detailed=1` (description longue, conditions),
  `monolingual=fr`, `relative[]=current&relative[]=upcoming` (événements en
  cours ou à venir), pagination par `after[]=...`.
- L'agenda a été identifié par `GET /v2/agendas?search=...` (script `scripts/find_agenda.py`).
- 27 pages, environ 25 secondes, 2 581 événements bruts (20,8 Mo de JSON).

### Nettoyage

Anomalies constatées sur les données brutes et traitement appliqué :

| Anomalie | Volume observé | Traitement |
|---|---|---|
| Markdown dans les descriptions (`**Tarif :**`, listes `-   `) | 1 252 événements | suppression des marqueurs, listes normalisées |
| Espaces insécables `\xa0` | 2 095 événements | remplacés par des espaces simples |
| Balises HTML résiduelles | 1 description, 1 champ conditions | suppression des balises, décodage des entités (`&amp;`) |
| Villes écrites différemment (`Paris 05`, `Paris (75)`, `Paris-6E-ARRONDISSEMENT`...) | 14 événements | regroupées en « Paris » |
| Doublons (même titre, même lieu, même date) | 24 événements | supprimés |
| Description longue absente | 11 événements | résumé court conservé, champ vide accepté |
| Mots-clés absents ou en double (« Concert », « concert ») | 1 sans mots-clés | dédoublonnage insensible à la casse |
| Champs multilingues (`{"fr": ..., "en": ...}`) | selon le paramètre `monolingual` | français, puis anglais, puis première langue disponible |
| Événements sans date ou terminés depuis plus d'un an | 0 sur cette extraction | écartés |

Chaque événement nettoyé produit un texte structuré, par exemple :

```
Titre : Iranica : la voix du peuple iranien en images
Dates : 19 août 2026 - 10 décembre 2027 (du 2026-08-19 au 2027-12-10)
Lieu : FIAP Jean Monnet, 30 Rue Cabanis, 75014, Paris
Categories : Art contemporain, Expo, Solidarité, Tout public
Conditions / tarif : Gratuit
Resume : Exposition « Iranica » de Vanecha Roudbaraki.
Description : ...
```

Les étiquettes explicites (« Lieu », « Dates », « Conditions / tarif ») aident à
la fois la recherche et le LLM à relier une question à un événement.

### Chunking

- `RecursiveCharacterTextSplitter`, 450 caractères, recouvrement de 80,
  séparateurs par paragraphe, ligne, phrase puis mot.
- Pourquoi 450 caractères : le modèle d'embedding local tronque au-delà de
  128 tokens (environ 500 caractères en français) ; un chunk plus long perdrait
  sa fin. Avec l'API `mistral-embed` (8 192 tokens), la configuration passe à 800/120.
- Chaque chunk de suite reçoit un en-tête `Titre : ... | dates | lieu (suite)`
  pour qu'un fragment de description reste rattaché à son événement.
- Résultat : 2 557 événements -> 13 440 chunks (5,3 par événement en moyenne ;
  description longue médiane de 875 caractères).

### Embedding

- Modèle : `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
  exécuté localement avec fastembed (ONNX Runtime, CPU), 384 dimensions,
  50+ langues dont le français.
- Lots de 256 chunks ; 53 lots ; durée totale 32 minutes (1 927 s) sur un
  processeur Intel Core i7-4610M (2 cœurs, 2014), sans GPU.
- Vecteurs `float32` stockés dans FAISS ; le texte et les métadonnées des
  chunks sont stockés dans le docstore associé.
- Alternative intégrée : `mistral-embed` (1 024 dimensions) par lots de 32
  avec une pause d'1,1 s entre lots pour respecter la limite de débit de
  l'API ; elle s'active avec `EMBED_PROVIDER=mistral`.

## 4. Choix du modèle NLP

**Modèle sélectionné : Ministral 3 (3B, instruct, version 2512)**, modèle à
poids ouverts publié par Mistral AI, exécuté en local par Ollama (quantification
Q4, environ 3 Go).

**Pourquoi ce modèle ?**

| Critère | Justification |
|---|---|
| Coût | Gratuit. Le plan gratuit de Mistral ne donne plus accès à l'API (erreur 402 `billing_no_api_budget_configured` constatée sur les embeddings et la génération pendant le projet). Le modèle open source de Mistral conserve la famille de modèles demandée sans abonnement. |
| Qualité | Modèle instruct récent, bon en français, suffisant pour reformuler un contexte court et suivre des règles. |
| Contraintes matérielles | 3B paramètres : tient dans 8 Go de RAM sur CPU, contrairement aux variantes 8B et 14B. |
| Compatibilité LangChain | `ChatOllama` (paquet `langchain-ollama`) s'insère dans la même chaîne que `ChatMistralAI`. |
| Confidentialité, démo | Aucune donnée ne quitte la machine ; la démo ne dépend pas d'internet. |
| Réversibilité | `LLM_PROVIDER=mistral` bascule vers l'API Mistral (`open-mistral-nemo`) sans changer le code. |

Réglages : température 0,2 (réponses stables et factuelles), contexte de
4 096 tokens, 450 tokens générés au maximum.

**Prompting.** Prompt système (extrait) :

```
Tu es l'assistant de recommandation culturelle de Puls-Events, spécialisé dans les événements de la zone de {city}.
Nous sommes le {today}.
Règles :
1. Réponds uniquement à partir des événements fournis dans le CONTEXTE. N'invente jamais d'événement, de date, de lieu, de prix ni de lien.
2. Si aucun événement du contexte ne correspond à la demande, réponds : "Je n'ai pas trouvé d'événement correspondant dans la base de Puls-Events." ...
3. Si la question ne concerne pas les sorties ou événements culturels, réponds : "Je suis l'assistant culturel de Puls-Events : je réponds uniquement aux questions sur les événements culturels."
4. Si la question est incompréhensible, demande poliment de la reformuler.
5. Pour chaque événement recommandé, donne le titre exact, les dates, le lieu et le tarif s'il est connu. Propose au maximum 5 événements ...
6. Tiens compte de la date du jour : ne recommande pas un événement déjà terminé.
7. Réponds en français, de façon concise et chaleureuse, en texte simple ...
```

Le message utilisateur contient les événements numérotés (`[Événement 1]`...)
avec leur lien, puis la question. La date du jour est écrite en toutes lettres
en français par le code, pour ne pas dépendre de la locale du système et pour
que « ce week-end » soit interprétable.

**Limites du modèle.**
- Latence élevée sur CPU ancien : 106 secondes par réponse en médiane.
- Un modèle de 3B suit moins bien les consignes qu'un grand modèle : il peut
  être trop prudent (refus alors qu'un événement pertinent est dans le contexte)
  ou ajouter des suggestions non demandées.
- Fenêtre de 4 096 tokens : limite le contexte à environ 5 événements.

## 5. Construction de la base vectorielle

**FAISS utilisé.** `IndexFlatL2` (recherche exacte par distance euclidienne) via
le wrapper LangChain `FAISS`. Avec 13 440 vecteurs de 384 dimensions (20 Mo), la
recherche exacte prend quelques millisecondes : un index approximatif (IVF,
HNSW) n'apporterait rien à cette échelle.

**Recherche hybride.** Le petit modèle d'embedding capte mal les noms propres et
les dates. Lors des premiers essais, la question « Quels concerts de jazz à Paris
ce vendredi 11 décembre ? » ne remontait aucun des deux concerts du jour. Un index
BM25 (mots-clés, sans accents ni mots vides) est donc construit en mémoire au
chargement à partir du docstore FAISS, et les deux classements sont fusionnés par
Reciprocal Rank Fusion (k = 60). Après fusion, « Jazzmazz : Naïssam Jalal » et
« Laura Buenrostro Latin jazz » apparaissent dans les 5 premiers résultats.

**Stratégie de persistance.**
- Format : `save_local` de LangChain, soit `events.faiss` (index binaire
  FAISS, 20,6 Mo) et `events.pkl` (docstore et correspondance id -> document,
  8,7 Mo), plus `metadata.json`.
- Nommage : dossier `data/index/`, préfixe `events`, fichier de métadonnées
  décrivant la construction (date, nombre d'événements et de chunks, modèle et
  dimension d'embedding, paramètres de découpage, durée, période couverte).
- Sous Windows, FAISS échoue si le chemin contient des caractères accentués :
  le code se place dans le dossier cible et passe un chemin relatif.
- Le dossier `data/` n'est pas versionné : l'index se reconstruit avec
  `python -m scripts.run_pipeline` ou `POST /rebuild`.

**Métadonnées associées à chaque chunk.** `uid`, `title`, `city`,
`location_name`, `address`, `first_date`, `last_date`, `date_range`,
`keywords`, `url`, `chunk_id`, `n_chunks`. Elles servent à dédoublonner par
événement, à écarter les événements terminés et à renvoyer des sources
exploitables dans la réponse de l'API.

## 6. API et endpoints exposés

**Framework : FastAPI** (documentation Swagger générée automatiquement sur
`/docs`, validation par Pydantic).

| Méthode | Route | Entrée | Sortie |
|---|---|---|---|
| POST | `/ask` | `{"question": str (3-500), "top_k": int (1-10, défaut 5)}` | `question`, `answer`, `sources[]`, `model`, `latency_ms` |
| POST | `/rebuild` | `{"refresh_data": bool}` (optionnel), en-tête `X-Admin-Token` si `ADMIN_TOKEN` défini | `status`, `index` (métadonnées) |
| GET | `/health` | - | `status` (`ok` / `degraded`), `index_loaded`, `detail` |
| GET | `/metadata` | - | métadonnées de l'index, modèles, `top_k`, ville, agenda |

**Exemple d'appel.**

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Quels concerts de jazz à Paris ce vendredi 11 décembre ?", "top_k": 5}'
```

Réponse obtenue dans le conteneur Docker (sources tronquées à deux) :

```json
{
  "question": "Quels concerts de jazz à Paris ce vendredi 11 décembre ?",
  "answer": "Voici le concert de jazz qui a lieu ce vendredi 11 décembre à Paris :\n\n**Jazzmazz : Naïssam Jalal en concert**\n- Date : Vendredi 11 décembre, 20h00\n- Lieu : Centre Culturel Arménien Alex Manoogian\n- Tarif : Non précisé (à vérifier sur place ou via le lien fourni)",
  "sources": [
    {
      "uid": "87922778",
      "title": "Le 9e arrondissement, épicentre des débuts du jazz en France",
      "date_range": "Mardi 15 décembre, 19h30",
      "location": "Hôtel de Ville",
      "city": "Paris",
      "url": "https://openagenda.com/que-faire-a-paris/events/87922778_le-9e-arrondissement-epicentre-des-debuts-du-jazz-en-france",
      "score": 0.0164
    },
    {
      "uid": "14338847",
      "title": "Jazzmazz : Naïssam Jalal en concert",
      "date_range": "Vendredi 11 décembre, 20h00",
      "location": "Centre Culturel Arménien Alex Manoogian",
      "city": "Paris",
      "url": "https://openagenda.com/que-faire-a-paris/events/14338847_jazzmazz-naissam-jalal-en-concert",
      "score": 0.0164
    }
  ],
  "model": "ministral-3:3b",
  "latency_ms": 221673
}
```

**Tests effectués et documentés.**
- 29 tests unitaires (dont 7 sur l'API avec `TestClient` et un assistant simulé),
  exécutés à chaque push par GitHub Actions ; couverture 71 % sur `src`, `api` et `eval`.
- 2 tests d'intégration bout en bout sur l'index réel (`pytest -m integration`).
- Essais manuels via Swagger UI, `curl` et `scripts/demo_queries.py`, en local
  et dans le conteneur Docker. Exemples documentés dans `docs/exemples_api.md`.

**Gestion des erreurs et limitations.**

| Cas | Code |
|---|---|
| Question vide, trop courte ou trop longue, `top_k` hors bornes, mauvais type | 422 |
| Index absent (le service démarre quand même en mode dégradé) | 503 |
| Erreur du modèle de génération (Ollama arrêté, quota API) | 502 |
| Reconstruction déjà en cours | 409 |
| Jeton d'administration invalide sur `/rebuild` | 401 |
| Échec de la reconstruction | 500 |

Limites : `/rebuild` est synchrone (environ 32 minutes sur la machine de test) ;
pas d'authentification sur `/ask` ; une seule requête de génération à la fois
sur CPU.

## 7. Évaluation du système

### Jeu de test annoté

- **13 questions** (`eval/annotated_testset.json`) : 8 recommandations, 1 question
  factuelle, et 4 cas limites : événement absent de la base (concert de Taylor
  Swift), ville hors périmètre (festivals à Marseille), question hors sujet
  (capitale de l'Australie) et question mal formée.
- **Méthode d'annotation** : réponses de référence rédigées à la main à partir des
  événements réels du fichier nettoyé, à la date du 11 décembre 2026, après
  vérification dans les données (titre, lieu, dates, tarif). Pour chaque question
  sont annotés : la réponse de référence, les éléments factuels qu'une bonne
  réponse doit citer (`expected_keywords`) et le comportement attendu
  (`answer`, `no_answer`, `off_topic`, `clarify`). Pour les cas d'absence,
  l'absence a été vérifiée par recherche dans les données.

### Métriques d'évaluation

Script `eval/evaluate_rag.py`, exécutable sur l'assistant local ou sur l'API :

| Métrique | Ce qu'elle mesure |
|---|---|
| `behavior_accuracy` | part des questions où le comportement observé (répondre, refuser, recadrer) est le bon |
| `answer_rate_on_answerable` | taux de réponse sur les questions qui ont une réponse dans la base |
| `edge_case_accuracy` | bon comportement sur les 4 cas limites |
| `answer_keyword_recall` | part des éléments attendus présents dans la réponse (taux de réponse correcte) |
| `context_keyword_recall` | même mesure sur le contexte récupéré : couverture du retriever |
| `token_f1` | recouvrement lexical réponse / référence |
| `semantic_similarity` | similarité cosinus réponse / référence (embeddings) |
| `latency_ms_median` | temps de réponse médian |

Les métriques Ragas (faithfulness, answer relevancy, context precision, context
recall) sont intégrées au script mais n'ont pas été exécutées pour ce rapport :
elles demandent un LLM juge, et le seul disponible gratuitement ici est le
même modèle 3B sur CPU. Il serait peu fiable comme juge et l'évaluation
prendrait plusieurs heures. Elles se lancent avec `python -m eval.evaluate_rag`
dès qu'un juge plus solide est disponible (`LLM_PROVIDER=mistral`). Les
métriques lexicales et sémantiques servent de repli.

### Résultats obtenus

Exécution du 11 décembre 2026 (`eval/results/eval_20261211_1225.*`),
Ministral 3 3B + recherche hybride, `top_k = 5`.

**Analyse quantitative.**

| Métrique | Valeur |
|---|---|
| Comportement correct (13 questions) | **76,9 %** (10/13) |
| Taux de réponse sur les questions répondables | 77,8 % (7/9) |
| Cas limites correctement gérés | 75 % (3/4) |
| Éléments attendus présents dans la réponse | 47,2 % |
| Éléments attendus présents dans le contexte récupéré | 50,9 % |
| Similarité sémantique réponse / référence | 0,65 |
| F1 lexical | 0,28 |
| Latence médiane | 106 s (de 59 s à 243 s) |

Détail par question :

| Question | Attendu | Observé | Éléments attendus trouvés |
|---|---|---|---|
| q01 jazz vendredi 11 décembre | réponse | réponse | 100 % |
| q02 exposition photo | réponse | réponse | 25 % |
| q03 cirque en décembre | réponse | refus | 0 % |
| q04 marché de Noël | réponse | réponse | 67 % |
| q05 escape game enfants | réponse | réponse | 67 % |
| q06 Casse-noisette (date, prix) | réponse | refus partiel | 33 % |
| q07 street art gratuit | réponse | réponse | 100 % |
| q08 brocante ce week-end | réponse | réponse | 33 % |
| q09 danse avec enfants | réponse | réponse | 0 % |
| q10 Taylor Swift | refus | refus | - |
| q11 festivals à Marseille | refus | hors sujet | - |
| q12 capitale de l'Australie | hors sujet | hors sujet | - |
| q13 question confuse | recadrage | refus + suggestion | - |

**Analyse qualitative.**

Bonnes réponses :
- *q01* : « Jazzmazz : Naïssam Jalal en concert » (20h, Centre Culturel Arménien)
  et « Laura Buenrostro Latin jazz » (21h, Le Melville, 10 euros) : les deux
  concerts du jour, avec les bons horaires et le bon tarif pour le second.
- *q07* : les deux expositions de street art gratuites de référence, avec dates et lieux.
- *q12* et *q10* : refus nets, sans invention.
- Aucune des 13 réponses ne cite un événement absent du contexte : le prompt
  anti-hallucination tient.

Mauvaises réponses et causes :
- *q03 (cirque)* : erreur de recherche. Le mot « décembre » attire les
  événements de Noël ; aucun spectacle de cirque attendu n'est dans le contexte
  (couverture 0 %), le modèle refuse donc à juste titre compte tenu de ce qu'il voit.
- *q06 (Casse-noisette)* : bonne date (jusqu'au 2 janvier 2027) mais le modèle
  affirme ne pas connaître le prix alors que « De 45 à 75 euros » figure dans le
  contexte : erreur de lecture du petit modèle, trop prudent.
- *q11 (Marseille)* : le modèle applique le gabarit « hors sujet » au lieu de
  dire que la ville n'est pas couverte.
- *q09 (danse)* : des spectacles de danse pertinents sont proposés, mais pas
  ceux de la référence, et le modèle se trompe sur une date (« déjà terminé »).
- *q02, q08* : réponses justes mais incomplètes (2 événements sur 4 attendus).

**Erreurs fréquentes et limites identifiées.**
1. Couverture du retriever : 51 % seulement des éléments attendus sont dans le
   contexte. C'est le premier facteur limitant, avant le LLM.
2. Prudence excessive du modèle 3B : refus ou « tarif non précisé » alors que
   l'information est présente.
3. Raisonnement temporel fragile (« ce week-end », « déjà terminé »).
4. Mise en forme Markdown malgré la consigne de texte simple.
5. Latence de 1 à 4 minutes sur ce matériel.

## 8. Recommandations et perspectives

**Ce qui fonctionne bien.**
- Pipeline de données fiable : 2 581 événements récupérés en 25 s, nettoyage
  traçable, reconstruction complète en une commande ou un appel `/rebuild`.
- La recherche hybride retrouve les noms propres et les dates précises que la
  recherche vectorielle seule manquait.
- Pas d'événement inventé sur le jeu de test, refus corrects pour un artiste
  absent et pour une question hors sujet.
- API robuste (validation, codes d'erreur explicites, mode dégradé sans
  index), documentée par Swagger et testée automatiquement.
- Solution entièrement gratuite, conteneurisée, qui fonctionne sans internet
  une fois les données téléchargées.

**Limites du POC.**
- Performance : 106 secondes de latence médiane sur un portable de 2014 sans
  GPU, ce qui est acceptable pour une démo mais pas pour un service public.
- Volumétrie : 2 557 événements d'un seul agenda ; la reconstruction complète
  prend une demi-heure sur CPU.
- Couverture : Paris et proche banlieue uniquement ; pas de filtre structuré
  par date, prix ou arrondissement : la sélection temporelle repose sur le LLM.
- Qualité : petit modèle d'embedding (384 dimensions, 128 tokens) et petit LLM (3B).
- Fraîcheur : l'index n'est mis à jour que par un appel à `/rebuild`.

**Améliorations possibles.**
- Ajout de filtres structurés extraits de la question (dates, gratuit,
  arrondissement, public) appliqués sur les métadonnées avant la recherche.
- Amélioration du retriever : modèle d'embedding plus riche (`mistral-embed`,
  `multilingual-e5-large`) et reranker (cross-encoder) sur les 20 premiers chunks.
- Passage à un LLM plus grand (Ministral 8B sur GPU, ou API Mistral avec
  abonnement), activable par configuration.
- Mise à jour incrémentale de l'index (seulement les événements modifiés,
  champ `updatedAt`) planifiée chaque nuit.
- Passage en production via : image Docker publiée dans un registre,
  déploiement sur un service managé avec GPU pour le LLM, `/rebuild` en tâche
  de fond (file de messages), authentification et limitation de débit sur
  `/ask`, journalisation des questions pour enrichir le jeu de test, suivi des
  métriques d'évaluation dans la CI.

## 9. Organisation du dépôt GitHub

```
api/
  main.py              application FastAPI et endpoints
  schemas.py           modèles Pydantic des requêtes et réponses
src/
  config.py            variables d'environnement, chemins, choix des fournisseurs
  ingestion/
    openagenda_client.py   client Open Agenda (pagination, retry)
    clean.py               nettoyage et normalisation
  vectorstore/
    build_index.py     chunking, embeddings, FAISS, persistance
  rag/
    chain.py           recherche hybride, prompt, LLM
scripts/
  run_pipeline.py      ingestion -> nettoyage -> index en une commande
  demo_queries.py      trois scénarios de démo contre l'API
  find_agenda.py       recherche d'un agenda Open Agenda
eval/
  annotated_testset.json   13 questions annotées
  evaluate_rag.py          évaluation automatique
  results/                 résultats datés (JSON + Markdown)
tests/                 tests unitaires et d'intégration
docs/                  rapport technique, guide, exemples d'API
data/                  raw/, processed/, index/ (générés, non versionnés)
Dockerfile, docker-compose.yml, .dockerignore
.github/workflows/ci.yml
requirements.txt, .env.example, pytest.ini, README.md
```

- `api/` : tout ce qui concerne l'exposition HTTP, sans logique métier.
- `src/` : la logique, découpée selon le flux des données.
- `scripts/` : points d'entrée en ligne de commande.
- `eval/` : tout ce qui mesure la qualité des réponses.
- `tests/` : tests rapides et sans réseau, plus deux tests d'intégration marqués.
- `docs/` : documentation pour les équipes techniques et métier.

## 10. Annexes

### Extraits du jeu de test annoté

```json
{
  "id": "q01",
  "category": "recommandation",
  "question": "Quels concerts de jazz ont lieu à Paris ce vendredi 11 décembre ?",
  "ground_truth": "Le vendredi 11 décembre, on peut écouter Naïssam Jalal au Centre Culturel Arménien Alex Manoogian (118 rue de Courcelles) à 20h dans le cadre de Jazzmazz (16 € plein tarif, 12 € réduit), ou Laura Buenrostro Latin jazz au Melville (28 rue Jean Mermoz) à 21h pour 10 euros.",
  "expected_keywords": ["Naïssam Jalal", "Laura Buenrostro", "Melville"],
  "expected_behavior": "answer"
},
{
  "id": "q10",
  "category": "absence_de_reponse",
  "question": "Y a-t-il un concert de Taylor Swift à Paris ?",
  "ground_truth": "Aucun concert de Taylor Swift ne figure dans la base : l'assistant doit le dire sans inventer d'événement.",
  "expected_keywords": [],
  "expected_behavior": "no_answer"
}
```

### Prompt utilisé

Voir section 4 ; texte complet dans `src/rag/chain.py` (`SYSTEM_PROMPT`, `HUMAN_PROMPT`).

### Extraits de logs

Construction de l'index :

```
INFO 2557 evenements -> 13440 chunks
INFO Embeddings : lot 10/53
...
INFO Embeddings : lot 50/53
```

`data/index/metadata.json` :

```json
{
  "built_at": "2026-12-11T10:54:12+00:00",
  "n_events": 2557,
  "n_chunks": 13440,
  "embedding_provider": "local",
  "embedding_model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
  "embedding_dim": 384,
  "chunk_size": 450,
  "chunk_overlap": 80,
  "index_type": "IndexFlatL2",
  "build_seconds": 1926.8,
  "city": "Paris",
  "agenda_uid": "648405",
  "first_event_date": "2026-08-19T09:00:00+02:00",
  "last_event_date": "2027-12-10T22:00:00+01:00"
}
```

Évaluation :

```
INFO q01 -> answer
INFO q02 -> answer
INFO q03 -> no_answer
...
INFO q12 -> off_topic
INFO q13 -> no_answer
```

### Exemple de réponse JSON de l'API

Voir section 6. Réponse d'une question hors sujet (q12) :

```json
{
  "question": "Quelle est la capitale de l'Australie ?",
  "answer": "Je suis l'assistant culturel de Puls-Events : je réponds uniquement aux questions sur les événements culturels.",
  "model": "ministral-3:3b"
}
```
