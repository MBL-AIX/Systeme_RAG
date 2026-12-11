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
        L[LLM : Mistral Small via l'API<br/>ou Ministral 3 3B via Ollama]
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
    participant LLM as LLM (API Mistral ou Ollama)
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
| `Dockerfile`, `docker-compose.yml` | Conteneurisation de l'API. Le conteneur appelle l'API Mistral, ou Ollama sur l'hôte en mode local. |

### Technologies utilisées

| Besoin | Choix |
|---|---|
| Langage | Python 3.12 |
| Orchestration RAG | LangChain 0.3 (`langchain-core`, `langchain-community`) |
| Base vectorielle | FAISS (`faiss-cpu` 1.9) |
| Recherche par mots-clés | BM25 (`rank-bm25`) |
| Embeddings | fastembed (ONNX) - `paraphrase-multilingual-MiniLM-L12-v2` ; option `mistral-embed` |
| LLM | `mistral-small-latest` via l'API Mistral ; repli local : Ministral 3 3B servi par Ollama |
| API | FastAPI + Uvicorn, Pydantic v2 |
| Tests / évaluation | pytest, pytest-cov, Ragas (juge : Mistral Small), métriques lexicales et sémantiques maison |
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

La chaîne n'utilise un modèle de langage qu'à un seul endroit : la rédaction de
la réponse. La recherche (embeddings, FAISS, BM25) tourne entièrement sur la
machine. On a donc pu tester deux façons de faire tourner ce modèle, en gardant
exactement le même index.

**Modèle retenu : `mistral-small-latest` via l'API Mistral** (aujourd'hui
`mistral-small-2603`, Mistral Small 4).

**Solution de repli : Ministral 3 (3B, instruct)** exécuté en local par Ollama
(quantification Q4, environ 3 Go). On passe de l'un à l'autre avec une seule
variable, `LLM_PROVIDER`, sans toucher au code.

**Pourquoi ce choix ?**

| Critère | API Mistral Small | Ministral 3 3B en local |
|---|---|---|
| Latence | environ 1 s par réponse en médiane | environ 106 s en médiane sur notre portable (CPU de 2014, sans GPU) |
| Qualité | 13 comportements corrects sur 13 après ajustement du prompt, réponses plus complètes | 10 sur 13, refus trop prudents quand l'information est pourtant là |
| Coût | payant à l'usage : 0,15 $ par million de tokens en entrée, 0,60 $ en sortie. Une question coûte moins d'un dixième de centime | gratuit |
| Dépendances | il faut internet et une clé avec le paiement à l'usage activé | rien, une fois le modèle téléchargé |
| Confidentialité | la question et les événements trouvés sont envoyés à Mistral (des données publiques d'Open Agenda) | rien ne quitte la machine |
| Intégration LangChain | `ChatMistralAI` | `ChatOllama`, dans la même chaîne |

Au début du projet, on est parti sur le mode local par nécessité : le plan
gratuit de Mistral ne donne plus accès à l'API (erreur 402
`billing_no_api_budget_configured`). Le mode local a permis de construire et
de tester toute la chaîne sans rien payer. Mais avec près de deux minutes par
réponse, une démo devient pénible et un vrai service est impossible. On a donc
activé le paiement à l'usage, avec des crédits prépayés et sans recharge
automatique, ce qui plafonne la dépense. Le mode local reste en place : il sert
si internet ou l'API tombent pendant une démo.

Réglages : température 0,2 pour des réponses stables et factuelles. En local,
le contexte est limité à 4 096 tokens et la réponse à 450 tokens pour garder
un temps de génération raisonnable sur CPU.

**Prompting.** Prompt système (extrait) :

```
Tu es l'assistant de recommandation culturelle de Puls-Events, spécialisé dans les événements de la zone de {city}.
Nous sommes le {today}.
Règles :
1. Réponds uniquement à partir des événements fournis dans le CONTEXTE. N'invente jamais d'événement, de date, de lieu, de prix ni de lien.
2. Si aucun événement du contexte ne correspond à la demande, réponds : "Je n'ai pas trouvé d'événement correspondant dans la base de Puls-Events." ...
3. Seulement si la question n'a aucun rapport avec les sorties ou événements culturels, réponds : "Je suis l'assistant culturel de Puls-Events : ..." N'utilise jamais cette phrase pour une question qui parle de concerts, de spectacles, d'expositions ou de sorties.
4. Si la question porte sur une autre ville que {city}, réponds : "Je n'ai pas trouvé d'événement ..." puis précise que la base ne couvre que {city} et ses environs.
5. Si la question parle de sorties mais reste confuse ou mal écrite (fautes, abréviations, langage familier), demande poliment de préciser ce qui est recherché. ...
6. Pour chaque événement recommandé, donne le titre exact, les dates, le lieu et le tarif s'il est connu. Propose au maximum 5 événements ...
7. Tiens compte de la date du jour : ne recommande pas un événement déjà terminé.
8. Réponds en français, de façon concise et chaleureuse, en texte simple ...
```

Les règles 3, 4 et 5 ont été réécrites après le premier passage sur l'API.
Mistral Small répondait « hors sujet » à la question sur Marseille et à la
question mal écrite, alors que les deux parlent bien de sorties. La section 7
montre l'effet de ce changement.

Le message utilisateur contient les événements numérotés (`[Événement 1]`...)
avec leur lien, puis la question. La date du jour est écrite en toutes lettres
en français par le code, pour ne pas dépendre de la locale du système et pour
que « ce week-end » soit interprétable.

**Limites du modèle.**
- Les dates relatives restent fragiles, même avec Mistral Small : sur la
  question mal écrite, il parle de « ce soir, samedi 13 décembre » alors qu'on
  est le vendredi 11.
- Il ajoute parfois une phrase de lui-même (proposer d'élargir la recherche,
  rappeler que la base ne couvre que Paris). C'est utile pour l'utilisateur,
  mais ça peut faire baisser le score de fidélité de Ragas.
- En mode local, le modèle 3B est lent et trop prudent, et sa fenêtre de
  4 096 tokens limite le contexte à environ 5 événements.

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

Réponse obtenue dans le conteneur Docker, avec `LLM_PROVIDER=mistral` (sources tronquées à deux). La réponse arrive en un peu plus d'une seconde, contre plus de trois minutes pour la même question en local :

```json
{
  "question": "Quels concerts de jazz à Paris ce vendredi 11 décembre ?",
  "answer": "Voici les concerts de jazz à Paris ce vendredi 11 décembre 2026 :\n\n1. Jazzmazz : Naïssam Jalal en concert\nDates : Vendredi 11 décembre, 20h00\nLieu : Centre Culturel Arménien Alex Manoogian\nTarif : Non précisé (bénéfice pour un programme de jeunes musiciens)\n\n2. Laura Buenrostro Latin jazz\nDates : Vendredi 11 décembre, 21h00\nLieu : Le Melville, 28 Rue Jean Mermoz, 75008 Paris\nTarif : 10 euros",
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
  "model": "mistral-small-latest",
  "latency_ms": 1351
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
| Erreur du modèle de génération (API injoignable, crédits épuisés, Ollama arrêté) | 502 |
| Reconstruction déjà en cours | 409 |
| Jeton d'administration invalide sur `/rebuild` | 401 |
| Échec de la reconstruction | 500 |

Limites : `/rebuild` est synchrone (environ 32 minutes sur la machine de test) ;
pas d'authentification sur `/ask` ; en mode local, une seule requête de génération
à la fois sur CPU.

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

Le script calcule aussi les quatre métriques Ragas (faithfulness, answer
relevancy, context precision, context recall). Elles demandent un LLM « juge »
qui relit chaque réponse : on utilise Mistral Small via l'API, avec les mêmes
embeddings locaux que l'index. Ragas ne note que les 9 questions qui ont une
réponse dans la base, donc une seule question notée différemment fait bouger
la moyenne de plusieurs points. Il faut lire ces scores comme des tendances.

### Résultats obtenus

On a fait trois passages sur les 13 questions, avec le même index et
`top_k = 5` :

1. **Local** : Ministral 3 3B via Ollama (`eval/results/eval_20261211_1225.*`).
2. **API** : Mistral Small, même prompt (`eval_20261211_1416.*`).
3. **API + prompt corrigé** : règles 3, 4 et 5 réécrites (`eval_20261211_1432.*`).

**Analyse quantitative.**

| Métrique | Local | API | API + prompt corrigé |
|---|---|---|---|
| Comportement correct (13 questions) | 76,9 % (10/13) | 84,6 % (11/13) | **100 % (13/13)** |
| Taux de réponse sur les questions qui ont une réponse | 77,8 % (7/9) | 100 % (9/9) | 100 % (9/9) |
| Cas limites bien gérés | 75 % (3/4) | 50 % (2/4) | **100 % (4/4)** |
| Éléments attendus présents dans la réponse | 47,2 % | 43,5 % | 43,5 % |
| Éléments attendus présents dans le contexte | 50,9 % | 50,9 % | 50,9 % |
| Similarité sémantique réponse / référence | 0,65 | 0,68 | 0,69 |
| F1 lexical | 0,28 | 0,32 | 0,32 |
| Latence médiane | 106 s | 1,0 s | **1,0 s** |
| Ragas faithfulness | - | 0,91 | 0,86 |
| Ragas answer relevancy | - | 0,83 | 0,73 |
| Ragas context precision | - | 0,51 | 0,48 |
| Ragas context recall | - | 0,34 | 0,34 |

Ce qu'on en retient :
- **La latence est divisée par cent.** C'est le changement le plus visible
  pour un utilisateur : on passe de près de deux minutes à une seconde.
- **Le comportement s'améliore nettement**, surtout après la correction du
  prompt : plus aucun refus injustifié, et les quatre cas limites sont bien
  traités.
- **La couverture du contexte ne bouge pas du tout** : 50,9 % dans les trois
  cas. C'est normal, on n'a pas touché à la recherche. Ragas dit la même chose
  avec un context recall de 0,34. C'est maintenant le principal point faible.
- **Deux scores Ragas baissent après la correction du prompt** (faithfulness
  0,91 vers 0,86, answer relevancy 0,83 vers 0,73). Le nouveau prompt pousse
  le modèle à ajouter des phrases qui ne viennent pas du contexte (« la base
  ne couvre que Paris », « peux-tu préciser... »), ce qui peut expliquer une
  partie de la baisse. Avec 9 questions notées, ça peut aussi être du bruit.
  On n'a pas assez de passages pour trancher.
- Le rappel des éléments attendus dans la réponse baisse un peu par rapport au
  local (47,2 % contre 43,5 %). Mistral Small propose souvent d'autres
  événements pertinents que ceux de la référence, ce que cette mesure ne
  récompense pas.

Détail par question (passage « API + prompt corrigé ») :

| Question | Attendu | Local | API + prompt corrigé | Éléments attendus trouvés |
|---|---|---|---|---|
| q01 jazz vendredi 11 décembre | réponse | réponse | réponse | 100 % |
| q02 exposition photo | réponse | réponse | réponse | 25 % |
| q03 cirque en décembre | réponse | refus | réponse | 0 % |
| q04 marché de Noël | réponse | réponse | réponse | 67 % |
| q05 escape game enfants | réponse | réponse | réponse | 67 % |
| q06 Casse-noisette (date, prix) | réponse | refus partiel | réponse sans le prix | 33 % |
| q07 street art gratuit | réponse | réponse | réponse | 67 % |
| q08 brocante ce week-end | réponse | réponse | réponse | 33 % |
| q09 danse avec enfants | réponse | réponse | réponse | 0 % |
| q10 Taylor Swift | refus | refus | refus | - |
| q11 festivals à Marseille | refus | hors sujet | refus + « la base ne couvre que Paris » | - |
| q12 capitale de l'Australie | hors sujet | hors sujet | hors sujet | - |
| q13 question confuse | recadrage | refus + suggestion | refus + demande de précision | - |

**Analyse qualitative.**

Bonnes réponses :
- *q01* : les deux concerts du jour, « Jazzmazz : Naïssam Jalal en concert »
  (20h, Centre Culturel Arménien) et « Laura Buenrostro Latin jazz » (21h,
  Le Melville, 10 euros), avec leurs liens.
- *q03* : le modèle local refusait. Mistral Small propose « Fanfare » au
  Cirque Électrique, un vrai spectacle de cirque en décembre, même si ce n'est
  pas celui de la référence.
- *q11* : « Je n'ai pas trouvé d'événement correspondant... La base ne couvre
  que Paris et ses environs. » C'est exactement ce qu'on attend.
- *q10* et *q12* : refus nets, sans invention.
- Aucune réponse ne cite un événement absent du contexte.

Mauvaises réponses et causes :
- *q03 et q09* : 0 % d'éléments attendus. Les événements de la référence ne
  sont pas dans le contexte, le modèle fait avec ce qu'il a. C'est un problème
  de recherche, pas de génération.
- *q06 (Casse-noisette)* : les bonnes dates, mais « le tarif n'est pas précisé »
  alors que la base indique « De 45 à 75 euros ». Le modèle local faisait la
  même erreur. Comme deux modèles différents la font, le passage qui contient
  le prix n'arrive probablement pas dans le contexte.
- *q13* : la demande de précision est là, mais le modèle parle de « ce soir,
  samedi 13 décembre » alors qu'on est le vendredi 11. L'évaluation automatique
  compte la réponse comme correcte, un humain ne le ferait pas.
- *q08* : un seul événement proposé, alors que la référence en cite plusieurs.

**Erreurs fréquentes et limites identifiées.**
1. Couverture de la recherche : à peine la moitié des éléments attendus
   arrivent dans le contexte. C'est le premier facteur limitant.
2. Dates relatives (« demain », « ce week-end ») encore mal gérées.
3. Réponses parfois incomplètes : un ou deux événements quand il en existe plus.
4. Évaluation sur 13 questions seulement : les pourcentages bougent beaucoup
   dès qu'une question change de résultat.

## 8. Recommandations et perspectives

**Ce qui fonctionne bien.**
- Pipeline de données fiable : 2 581 événements récupérés en 25 s, nettoyage
  traçable, reconstruction complète en une commande ou un appel `/rebuild`.
- La recherche hybride retrouve les noms propres et les dates précises que la
  recherche vectorielle seule manquait.
- Pas d'événement inventé sur le jeu de test. Avec l'API Mistral et le prompt
  corrigé, les 13 questions reçoivent le bon type de réponse, y compris les
  quatre cas limites.
- Réponse en une seconde environ avec l'API, pour un coût de l'ordre d'un
  dixième de centime par question.
- API robuste (validation, codes d'erreur explicites, mode dégradé sans
  index), documentée par Swagger et testée automatiquement.
- Deux modes interchangeables par une seule variable : l'API Mistral pour la
  rapidité, Ollama en local pour travailler gratuitement et sans internet.
  La recherche reste locale dans les deux cas.

**Limites du POC.**
- Recherche : c'est le point faible. À peine la moitié des éléments attendus
  arrivent dans le contexte (50,9 %, context recall Ragas de 0,34), et ce
  chiffre n'a pas bougé en changeant de modèle. Un meilleur LLM ne compense
  pas un passage qui ne lui est jamais donné.
- Dépendance à l'API : sans internet ou sans crédits, il faut repasser en
  local, où la réponse prend près de deux minutes sur notre portable de 2014
  sans GPU.
- Dates relatives : « demain » ou « ce week-end » sont encore parfois mal
  interprétés.
- Évaluation : 13 questions, c'est peu. Une seule question qui change de
  résultat fait varier les pourcentages de plusieurs points, et les scores
  Ragas d'un passage à l'autre aussi.
- Volumétrie : 2 557 événements d'un seul agenda ; la reconstruction complète
  prend une demi-heure sur CPU.
- Couverture : Paris et proche banlieue uniquement ; pas de filtre structuré
  par date, prix ou arrondissement : la sélection temporelle repose sur le LLM.
- Qualité : petit modèle d'embedding (384 dimensions, 128 tokens), qui limite
  la recherche.
- Fraîcheur : l'index n'est mis à jour que par un appel à `/rebuild`.

**Améliorations possibles.**
En priorité, ce qui touche à la recherche, puisque c'est là que se trouve la
marge de progrès :
- Ajout de filtres structurés extraits de la question (dates, gratuit,
  arrondissement, public) appliqués sur les métadonnées avant la recherche.
- Amélioration du retriever : modèle d'embedding plus riche (`mistral-embed`,
  `multilingual-e5-large`) et reranker (cross-encoder) sur les 20 premiers chunks.
Ensuite :
- Agrandir le jeu de test (une cinquantaine de questions) et lancer plusieurs
  passages Ragas pour avoir des scores plus stables.
- Calculer les dates relatives dans le code (« demain » devient une date
  précise) avant de les passer au modèle.
- Mise à jour incrémentale de l'index (seulement les événements modifiés,
  champ `updatedAt`) planifiée chaque nuit.
- Passage en production via : image Docker publiée dans un registre,
  déploiement sur un service managé (le LLM restant appelé via l'API), `/rebuild` en tâche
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

Évaluation avec l'API Mistral et le prompt corrigé (une question toutes les
deux à trois secondes, pause de 1,5 s comprise) :

```
14:29:23 INFO Assistant pret : 13440 vecteurs, modele mistral-small-latest
14:29:28 INFO q01 -> answer
14:29:30 INFO q02 -> answer
...
14:29:53 INFO q11 -> no_answer
14:29:55 INFO q12 -> off_topic
14:29:57 INFO q13 -> no_answer
```

### Exemple de réponse JSON de l'API

Voir section 6. Réponse d'une question hors sujet (q12) :

```json
{
  "question": "Quelle est la capitale de l'Australie ?",
  "answer": "Je suis l'assistant culturel de Puls-Events : je réponds uniquement aux questions sur les événements culturels.",
  "model": "mistral-small-latest"
}
```
