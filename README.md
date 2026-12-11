# Puls-Events - Assistant RAG de recommandation culturelle

POC d'un chatbot qui recommande des événements culturels à Paris en s'appuyant
sur les données réelles de l'agenda Open Agenda « Que faire à Paris ».
Les descriptions d'événements sont vectorisées, indexées dans FAISS, puis
interrogées par une chaîne LangChain qui fait générer la réponse par un modèle
Mistral. Le tout est exposé par une API FastAPI conteneurisée.

La recherche se fait entièrement sur la machine : les embeddings sont calculés
sur CPU avec fastembed, et FAISS est combiné à BM25 pour retrouver aussi les
noms propres. Seule la rédaction de la réponse passe par un modèle de langage,
et on a deux façons de le faire tourner :

- **API Mistral** (`mistral-small-latest`) : la réponse arrive en une à deux
  secondes. C'est le mode qu'on utilise pour la démo. Il faut une clé Mistral
  avec le paiement à l'usage activé, mais ça coûte quelques centimes.
- **Ollama en local** (`ministral-3:3b`) : gratuit et sans internet, mais il
  faut compter près de deux minutes par question sur un portable sans GPU.
  On le garde comme solution de secours.

On passe de l'un à l'autre en changeant une seule ligne du `.env`
(`LLM_PROVIDER`). L'index reste le même dans les deux cas.

```
Open Agenda --> ingestion --> nettoyage --> chunks --> embeddings --> FAISS
                                                                          |
utilisateur --> POST /ask --> FAISS + BM25 (top-k) --> prompt + LLM --> réponse + sources
```

Documentation détaillée : [rapport technique](docs/rapport_technique.md) et
[guide pas à pas](docs/GUIDE_PROJET.md).

## Installation

Prérequis : Python 3.12, une clé Open Agenda (gratuite) et une clé Mistral.
Pour le mode local, il faut en plus [Ollama](https://ollama.com).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # puis renseigner les clés et l'UID d'agenda
ollama pull ministral-3:3b         # seulement pour le mode local, environ 3 Go
```

Le fichier `.env.example` est déjà réglé sur l'API Mistral. Pour travailler
sans internet, il suffit de mettre `LLM_PROVIDER=ollama`.

Variables principales du `.env` :

| Variable | Rôle | Valeur par défaut |
|---|---|---|
| `OPENAGENDA_API_KEY` | lecture de l'agenda | - |
| `OPENAGENDA_AGENDA_UID` | agenda ciblé | `648405` (Que faire à Paris) |
| `LLM_PROVIDER` | `mistral` (API) ou `ollama` (local) | `ollama` dans le code, `mistral` dans `.env.example` |
| `MISTRAL_LLM_MODEL` | modèle de génération via l'API | `mistral-small-latest` |
| `OLLAMA_MODEL` | modèle de génération local | `ministral-3:3b` |
| `EMBED_PROVIDER` | `local` (fastembed) ou `mistral` (API) | `local` |
| `LOCAL_EMBED_MODEL` | modèle d'embedding local | `paraphrase-multilingual-MiniLM-L12-v2` |
| `MISTRAL_API_KEY` | nécessaire avec `LLM_PROVIDER=mistral` | - |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | découpage | `450` / `80` en local |
| `RETRIEVER_TOP_K` | événements passés au LLM | `5` |
| `MAX_EVENTS` | limite d'ingestion (0 = tout) | `0` |
| `ADMIN_TOKEN` | protège `/rebuild` si défini | vide |

## Utilisation

### 1. Construire la base vectorielle

```bash
python -m scripts.run_pipeline              # Open Agenda -> nettoyage -> index FAISS
python -m scripts.run_pipeline --skip-fetch # reconstruit l'index sans rappeler Open Agenda
```

Les étapes peuvent aussi être lancées séparément :
`python -m src.ingestion.openagenda_client`, `python -m src.ingestion.clean`,
`python -m src.vectorstore.build_index`.

### 2. Lancer l'API

```bash
uvicorn api.main:app --reload
```

Swagger UI : <http://localhost:8000/docs>

### 3. Avec Docker

```bash
docker compose up --build
```

Le dossier `data/` est monté dans le conteneur : un index construit sur l'hôte
est directement utilisé, et un `/rebuild` lancé dans le conteneur persiste.
Le conteneur lit le même `.env` : avec `LLM_PROVIDER=mistral`, il appelle
directement l'API. En mode local, Ollama tourne sur la machine hôte et le
conteneur le joint via `host.docker.internal`.

## Endpoints

| Méthode | Route | Description |
|---|---|---|
| `POST` | `/ask` | question -> réponse générée + événements sources |
| `POST` | `/rebuild` | reconstruit l'index (option `refresh_data` pour rappeler Open Agenda) |
| `GET` | `/health` | état du service et chargement de l'index |
| `GET` | `/metadata` | taille de l'index, modèles, date de construction |

Exemple :

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Quels concerts de jazz à Paris cette semaine ?", "top_k": 5}'
```

```python
import requests
r = requests.post("http://localhost:8000/ask", json={"question": "Une expo photo à voir ?"})
print(r.json()["answer"])
```

Codes d'erreur : `422` question invalide (vide, trop courte, plus de 500
caractères, `top_k` hors de 1-10), `503` index non chargé, `502` erreur du
modèle de génération, `409` reconstruction déjà en cours, `401` jeton d'administration
invalide. Plus d'exemples dans [docs/exemples_api.md](docs/exemples_api.md).

Démonstration en trois questions contre l'API lancée :

```bash
python -m scripts.demo_queries
```

## Tests et évaluation

```bash
pytest -m "not integration"     # tests unitaires, sans réseau ni clé
pytest -m integration           # bout en bout sur l'index réel (API Mistral ou Ollama)
python -m eval.evaluate_rag     # évaluation sur le jeu de test annoté
```

Les tests unitaires tournent aussi en CI (GitHub Actions) à chaque push et
pull request. Les résultats d'évaluation sont écrits dans `eval/results/`
(JSON détaillé et synthèse Markdown).

Derniers résultats sur les 13 questions du jeu de test, avec l'API Mistral :
13 comportements corrects sur 13, une seconde de réponse en médiane, et un
score de fidélité Ragas de 0,86. Le point faible reste la recherche : les
bons passages ne remontent qu'environ une fois sur deux. Le détail et la
comparaison avec le mode local sont dans le rapport technique, section 7.

## Structure du dépôt

```
api/                 API FastAPI (main.py, schemas.py)
src/
  config.py          lecture du .env, chemins de données
  ingestion/         client Open Agenda, nettoyage des événements
  vectorstore/       chunking, embeddings (local ou Mistral), index FAISS
  rag/               chaîne LangChain (retriever + prompt + LLM)
scripts/             pipeline complet, démo, recherche d'agenda
eval/                jeu de test annoté, script d'évaluation, résultats
tests/               tests unitaires et d'intégration (pytest)
docs/                rapport technique, guide, exemples d'API
data/                données brutes, nettoyées et index (non versionnées)
Dockerfile, docker-compose.yml, .github/workflows/ci.yml
```
