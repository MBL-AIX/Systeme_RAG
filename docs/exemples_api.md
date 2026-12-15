# Exemples d'appels à l'API

L'API doit être lancée (`uvicorn api.main:app` ou `docker compose up`).
Toutes les routes sont documentées et testables depuis Swagger UI :
<http://localhost:8000/docs>.

## GET /health

```bash
curl http://localhost:8000/health
```

```json
{"status": "ok", "index_loaded": true, "detail": null}
```

Si l'index n'a pas encore été construit, le service démarre quand même en mode
dégradé, ce qui permet de lancer `/rebuild` :

```json
{"status": "degraded", "index_loaded": false, "detail": "Index FAISS introuvable dans /app/data/index"}
```

## GET /metadata

```bash
curl http://localhost:8000/metadata
```

Renvoie le contenu de `data/index/metadata.json` (nombre d'événements et de
chunks, dimension des vecteurs, date de construction, période couverte) ainsi
que les modèles utilisés.

## POST /ask

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Quel spectacle de cirque voir en décembre ?", "top_k": 3}'
```

| Champ | Type | Contraintes |
|---|---|---|
| `question` | texte | 3 à 500 caractères non vides |
| `top_k` | entier | 1 à 10, défaut 5 |

Réponse :

| Champ | Contenu |
|---|---|
| `question` | question nettoyée |
| `answer` | réponse générée |
| `sources` | événements utilisés : `uid`, `title`, `date_range`, `location`, `city`, `url` ; liste vide quand l'assistant refuse (hors sujet ou aucun événement) |
| `model` | modèle de génération |
| `latency_ms` | temps de traitement |

Erreurs :

```bash
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" -d '{"question": "  "}'
# 422 : la question doit contenir au moins 3 caractères non vides
```

## POST /rebuild

```bash
# Reconstruit l'index à partir des données déjà téléchargées
curl -X POST http://localhost:8000/rebuild

# Rappelle d'abord Open Agenda, puis reconstruit
curl -X POST http://localhost:8000/rebuild \
  -H "Content-Type: application/json" \
  -H "X-Admin-Token: $ADMIN_TOKEN" \
  -d '{"refresh_data": true}'
```

La reconstruction est synchrone : environ 6 minutes pour l'agenda complet,
le temps de calculer les embeddings avec `mistral-embed`. Un second appel pendant une
reconstruction renvoie `409`. L'assistant est rechargé automatiquement à la fin.

## Client Python

```python
import requests

BASE = "http://localhost:8000"
response = requests.post(f"{BASE}/ask", json={"question": "Une sortie gratuite ce week-end ?"}, timeout=120)
response.raise_for_status()
data = response.json()
print(data["answer"])
for source in data["sources"]:
    print("-", source["title"], source["date_range"], source["url"])
```
