# Guide du projet, étape par étape

Ce guide explique simplement ce que fait chaque partie du projet, dans l'ordre
où les données circulent. Il s'adresse aussi bien à un profil technique qu'à
une personne qui découvre le RAG.

## Qu'est-ce qu'un RAG ?

Un modèle de langage (LLM) ne connaît pas les événements de la semaine : ses
connaissances s'arrêtent à la date de son entraînement, et il peut inventer des
réponses plausibles mais fausses. Le RAG (Retrieval-Augmented Generation)
corrige ce défaut en deux temps :

1. **Recherche** : on retrouve dans une base de documents les passages les plus
   proches de la question (ici, les fiches d'événements).
2. **Génération** : on donne ces passages au LLM en lui demandant de répondre
   uniquement à partir d'eux.

Résultat : des réponses à jour, vérifiables (chaque réponse cite ses sources)
et sans réentraîner de modèle.

## Étape 1 - Choisir la source de données

Open Agenda publie des agendas d'événements via une API. L'agenda retenu est
« Que faire à Paris » (UID `648405`), l'agenda officiel de la Ville de Paris :
plus de 2 500 événements en cours ou à venir, licence ouverte Etalab 2.0.
Le script `scripts/find_agenda.py` permet de chercher un autre agenda par mot-clé.

## Étape 2 - Récupérer les événements

`src/ingestion/openagenda_client.py` interroge l'API page par page (100
événements par page). L'API renvoie un curseur `after` qu'il faut renvoyer
sous forme de liste pour obtenir la page suivante. Les erreurs passagères
(coupure réseau, surcharge) sont rejouées automatiquement avec une attente
croissante. Résultat : `data/raw/events_raw.json`.

## Étape 3 - Nettoyer

`src/ingestion/clean.py` transforme chaque événement brut en fiche propre :

- choix du texte en français quand plusieurs langues sont proposées ;
- suppression des balises HTML, du Markdown et des espaces insécables ;
- harmonisation des villes (« Paris 05 » devient « Paris ») ;
- suppression des doublons (même identifiant, ou même titre au même lieu le même jour) ;
- suppression des événements sans titre ou terminés depuis plus d'un an ;
- construction d'un texte unique par événement (titre, dates, lieu, catégories,
  tarif, description) qui servira à la recherche.

Résultat : `data/processed/events_clean.json`.

## Étape 4 - Vectoriser

`src/vectorstore/build_index.py` :

1. découpe les textes longs en morceaux (« chunks ») d'environ 450 caractères
   avec 80 caractères de recouvrement, pour que chaque morceau reste précis ;
   les morceaux de suite reçoivent un rappel du titre, des dates et du lieu ;
2. transforme chaque morceau en vecteur de 384 nombres avec un modèle
   multilingue exécuté sur le processeur (fastembed) : deux textes de sens
   proche donnent des vecteurs proches. L'API `mistral-embed` (1 024
   dimensions) peut le remplacer via `EMBED_PROVIDER=mistral` ;
3. range ces vecteurs dans un index FAISS, sauvegardé dans `data/index/`.

## Étape 5 - Répondre aux questions

`src/rag/chain.py` assemble la chaîne LangChain :

1. la question est vectorisée sur la machine, puis FAISS (proximité de sens) et
   BM25 (mots exacts, utile pour les noms propres) cherchent les morceaux les
   plus proches ; les deux listes sont fusionnées ;
2. on ne garde qu'un morceau par événement et on écarte les événements terminés ;
3. les 5 meilleurs événements sont insérés dans un prompt qui impose de
   répondre uniquement à partir de ce contexte, de dire clairement quand rien
   ne correspond et de refuser les questions hors sujet ;
4. un modèle Mistral rédige la réponse. C'est la seule étape qui peut sortir
   de la machine.

Deux façons de faire tourner ce modèle, au choix dans le `.env` :

- `LLM_PROVIDER=mistral` : l'API Mistral (`mistral-small-latest`). La réponse
  arrive en une seconde environ. C'est ce qu'on utilise pour la démo.
- `LLM_PROVIDER=ollama` : Ministral 3 (3B) en local avec Ollama. C'est gratuit
  et ça marche sans internet, mais il faut compter près de deux minutes par
  réponse sur un portable sans GPU.

Pourquoi les deux ? Le projet a commencé en local parce que le plan gratuit de
Mistral ne donne plus accès à l'API. Ça a permis de tout construire sans rien
payer. Pour la démo, deux minutes d'attente par question, c'était trop : on a
activé le paiement à l'usage, avec des crédits prépayés et sans recharge
automatique. Une question coûte moins d'un dixième de centime. Le mode local
reste prêt au cas où internet ou l'API ne répondent pas le jour J.

## Étape 6 - Exposer une API

`api/main.py` (FastAPI) rend l'assistant utilisable par d'autres services :
`/ask` pour poser une question, `/rebuild` pour reconstruire l'index,
`/health` et `/metadata` pour la supervision. La documentation interactive est
générée automatiquement sur `/docs`.

## Étape 7 - Tester

- **Tests unitaires** (`tests/`) : chaque brique est testée sans réseau grâce à
  des simulations (API Open Agenda, embeddings, LLM). Ils tournent en quelques
  secondes et à chaque push via GitHub Actions.
- **Tests d'intégration** : vérifient la chaîne complète sur l'index réel
  quand il est construit, avec l'API Mistral ou Ollama selon le `.env`.

## Étape 8 - Évaluer la qualité

`eval/annotated_testset.json` contient 13 questions avec une réponse de
référence rédigée à la main à partir des vrais événements, dont des cas
pièges : événement absent, ville hors périmètre, question hors sujet, question
confuse. `eval/evaluate_rag.py` pose ces questions à l'assistant et calcule :

- le respect du comportement attendu (répondre, refuser, recadrer) ;
- la présence des éléments clés attendus dans la réponse et dans le contexte ;
- la similarité sémantique entre réponse et référence ;
- les métriques Ragas (fidélité au contexte, pertinence, précision et rappel du contexte),
  avec Mistral Small comme juge.

Avec l'API Mistral, une évaluation complète prend quelques minutes. Les
résultats sont comparés au mode local dans le rapport technique, section 7.

## Étape 9 - Conteneuriser

Le `Dockerfile` construit une image avec l'API ; `docker-compose.yml` la lance
en montant le dossier `data/` et en lisant les clés dans `.env`.
Une seule commande suffit : `docker compose up --build`.

## Commandes utiles

| Objectif | Commande |
|---|---|
| installer le modèle local (repli) | `ollama pull ministral-3:3b` |
| changer de mode | `LLM_PROVIDER=mistral` ou `ollama` dans `.env` |
| tout reconstruire | `python -m scripts.run_pipeline` |
| lancer l'API | `uvicorn api.main:app` |
| démo | `python -m scripts.demo_queries` |
| tests unitaires | `pytest -m "not integration"` |
| évaluation | `python -m eval.evaluate_rag` |
| Docker | `docker compose up --build` |
