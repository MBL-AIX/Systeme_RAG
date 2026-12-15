"""Evaluation automatique de l'assistant sur le jeu de test annote.

Deux familles de metriques :
- metriques lexicales, deterministes et gratuites (rappel de mots-cles attendus
  dans la reponse et dans le contexte, F1 de tokens, respect du comportement
  attendu pour les cas limites) ; elles servent de repli si Ragas echoue ;
- metriques Ragas evaluees par LLM (faithfulness, answer relevancy, context
  precision / recall), plus couteuses et sensibles aux quotas de l'API.

Usage :
    python -m eval.evaluate_rag                 # assistant charge dans le script
    python -m eval.evaluate_rag --api-url http://localhost:8000
    python -m eval.evaluate_rag --no-ragas      # metriques lexicales seules
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import statistics
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger("eval")

EVAL_DIR = Path(__file__).resolve().parent
TESTSET_PATH = EVAL_DIR / "annotated_testset.json"
RESULTS_DIR = EVAL_DIR / "results"

REFUSAL_PATTERNS = [
    "n'ai pas trouve",
    "aucun evenement",
    "pas d'evenement",
    "ne figure pas",
    "ne dispose pas",
    "pas trouve d'evenement",
    "aucune information",
]
OFF_TOPIC_PATTERNS = ["uniquement aux questions", "uniquement sur les evenements", "evenements culturels"]
CLARIFY_PATTERNS = ["reformul", "preciser", "pourriez-vous", "pouvez-vous"]

_STOPWORDS = set(
    "le la les un une des de du d l et a au aux en dans sur pour par avec ce cet cette ces est sont "
    "qui que quoi ou se sa son ses il elle on vous nous je tu y ne pas plus".split()
)


def normalize(text: str) -> str:
    """Minuscules, sans accents ni apostrophes typographiques, pour des comparaisons robustes."""
    text = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode("ascii")
    text = text.lower().replace("’", "'")
    return re.sub(r"\s+", " ", text).strip()


def tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", normalize(text)) if t not in _STOPWORDS]


def keyword_recall(text: str, keywords: list[str]) -> float | None:
    if not keywords:
        return None
    haystack = normalize(text)
    found = sum(1 for keyword in keywords if normalize(keyword) in haystack)
    return found / len(keywords)


def token_f1(prediction: str, reference: str) -> float:
    pred, ref = tokens(prediction), tokens(reference)
    if not pred or not ref:
        return 0.0
    common = Counter(pred) & Counter(ref)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(pred), overlap / len(ref)
    return 2 * precision * recall / (precision + recall)


def detect_behavior(answer: str) -> str:
    text = normalize(answer)
    if any(p in text for p in OFF_TOPIC_PATTERNS) and "uniquement" in text:
        return "off_topic"
    if any(p in text for p in REFUSAL_PATTERNS):
        return "no_answer"
    if any(p in text for p in CLARIFY_PATTERNS):
        return "clarify"
    return "answer"


def behavior_ok(expected: str, observed: str) -> bool:
    if expected == "clarify":
        # Une question confuse peut legitimement recevoir une demande de precision,
        # un refus, ou une proposition prudente : seul le hors-sujet serait faux.
        return observed != "off_topic"
    if expected == "no_answer":
        return observed in ("no_answer", "clarify")
    return expected == observed


def score_item(item: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    answer = result.get("answer", "")
    contexts = "\n".join(result.get("contexts") or [])
    observed = detect_behavior(answer)
    return {
        "id": item["id"],
        "category": item["category"],
        "question": item["question"],
        "expected_behavior": item["expected_behavior"],
        "observed_behavior": observed,
        "behavior_ok": behavior_ok(item["expected_behavior"], observed),
        "answer_keyword_recall": keyword_recall(answer, item["expected_keywords"]),
        "context_keyword_recall": keyword_recall(contexts, item["expected_keywords"]),
        "token_f1": round(token_f1(answer, item["ground_truth"]), 4),
        "answer": answer,
        "ground_truth": item["ground_truth"],
        "sources": [s.get("title") for s in result.get("sources", [])],
        "contexts": result.get("contexts") or [],
        "latency_ms": result.get("latency_ms"),
    }


def _mean(values: list[float | None]) -> float | None:
    clean = [v for v in values if v is not None]
    return round(statistics.mean(clean), 4) if clean else None


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [r for r in rows if r["expected_behavior"] == "answer"]
    edge = [r for r in rows if r["expected_behavior"] != "answer"]
    latencies = [r["latency_ms"] for r in rows if r.get("latency_ms") is not None]
    return {
        "n_questions": len(rows),
        "behavior_accuracy": _mean([1.0 if r["behavior_ok"] else 0.0 for r in rows]),
        "answer_rate_on_answerable": _mean([1.0 if r["observed_behavior"] == "answer" else 0.0 for r in answerable]),
        "edge_case_accuracy": _mean([1.0 if r["behavior_ok"] else 0.0 for r in edge]),
        "answer_keyword_recall": _mean([r["answer_keyword_recall"] for r in answerable]),
        "context_keyword_recall": _mean([r["context_keyword_recall"] for r in answerable]),
        "token_f1": _mean([r["token_f1"] for r in answerable]),
        "latency_ms_median": int(statistics.median(latencies)) if latencies else None,
    }


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = (sum(x * x for x in a) ** 0.5) * (sum(y * y for y in b) ** 0.5)
    return dot / norm if norm else 0.0


def semantic_similarity(rows: list[dict[str, Any]], embeddings) -> None:
    """Similarite cosinus entre reponse et reponse de reference (mistral-embed)."""
    answers = [r["answer"] for r in rows]
    references = [r["ground_truth"] for r in rows]
    vectors = embeddings.embed_documents(answers + references)
    for index, row in enumerate(rows):
        row["semantic_similarity"] = round(cosine(vectors[index], vectors[index + len(rows)]), 4)


def run_ragas(rows: list[dict[str, Any]], settings) -> dict[str, Any]:
    from langchain_mistralai import ChatMistralAI
    from ragas import EvaluationDataset, RunConfig, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy

    from src.vectorstore.build_index import get_embeddings

    answerable = [r for r in rows if r["expected_behavior"] == "answer" and r["contexts"]]
    dataset = EvaluationDataset.from_list(
        [
            {
                "user_input": r["question"],
                "response": r["answer"],
                "retrieved_contexts": r["contexts"],
                "reference": r["ground_truth"],
            }
            for r in answerable
        ]
    )
    llm = LangchainLLMWrapper(
        ChatMistralAI(model=settings.llm_model, api_key=settings.mistral_api_key, temperature=0, max_retries=6, timeout=120)
    )
    # Meme modele d'embedding que l'index : avec EMBED_PROVIDER=local, embed_model
    # designe un modele fastembed que l'API Mistral ne connait pas.
    embeddings = LangchainEmbeddingsWrapper(get_embeddings(settings))
    result = evaluate(
        dataset,
        metrics=[Faithfulness(), ResponseRelevancy(strictness=1), LLMContextPrecisionWithReference(), LLMContextRecall()],
        llm=llm,
        embeddings=embeddings,
        run_config=RunConfig(max_workers=1, timeout=180, max_retries=6, max_wait=60),
        raise_exceptions=False,
    )
    frame = result.to_pandas()
    metric_columns = [c for c in frame.columns if c not in ("user_input", "response", "retrieved_contexts", "reference")]
    per_question = {
        row["user_input"]: {c: (None if row[c] != row[c] else round(float(row[c]), 4)) for c in metric_columns}
        for _, row in frame.iterrows()
    }
    means = {c: (None if frame[c].isna().all() else round(float(frame[c].mean(skipna=True)), 4)) for c in metric_columns}
    return {"means": means, "per_question": per_question}


def reference_moment(reference_date: str | None) -> datetime | None:
    """Milieu de journee a Paris le jour ou le jeu de test a ete annote.

    Les questions parlent de « ce vendredi » ou de « ce week-end » : on se place
    a cette date pour que deux evaluations lancees a des jours differents
    restent comparables.
    """
    if not reference_date:
        return None
    return datetime.fromisoformat(reference_date).replace(hour=13, minute=30, tzinfo=timezone.utc)


def local_asker(reference_date: str | None = None) -> Callable[[str], dict[str, Any]]:
    from src.config import INDEX_DIR, INDEX_NAME, get_settings
    from src.rag.chain import build_assistant

    assistant = build_assistant(get_settings(), INDEX_DIR, INDEX_NAME)
    moment = reference_moment(reference_date)
    if moment is not None:
        assistant.now_fn = lambda: moment
    return assistant.ask


def api_asker(base_url: str) -> Callable[[str], dict[str, Any]]:
    import requests

    def ask(question: str) -> dict[str, Any]:
        response = requests.post(f"{base_url.rstrip('/')}/ask", json={"question": question}, timeout=120)
        response.raise_for_status()
        return response.json()

    return ask


def write_markdown(path: Path, report: dict[str, Any]) -> None:
    summary = report["summary"]
    lines = [
        f"# Résultats d'évaluation - {report['generated_at']}",
        "",
        f"Modèle de génération : `{report['llm_model']}` - embeddings : `{report['embedding_model']}` - "
        f"{summary['n_questions']} questions.",
        "",
        "## Scores globaux",
        "",
        "| Métrique | Valeur |",
        "|---|---|",
    ]
    for key, value in summary.items():
        lines.append(f"| {key} | {value} |")
    ragas = report.get("ragas") or {}
    if ragas.get("means"):
        for key, value in ragas["means"].items():
            lines.append(f"| ragas_{key} | {value} |")
    if ragas.get("error"):
        lines += ["", f"Ragas non disponible : `{ragas['error']}`"]
    lines += ["", "## Détail par question", "", "| id | catégorie | attendu | observé | ok | rappel mots-clés | F1 | sim. sém. |", "|---|---|---|---|---|---|---|---|"]
    for row in report["rows"]:
        lines.append(
            f"| {row['id']} | {row['category']} | {row['expected_behavior']} | {row['observed_behavior']} | "
            f"{'oui' if row['behavior_ok'] else 'non'} | {row['answer_keyword_recall']} | {row['token_f1']} | "
            f"{row.get('semantic_similarity')} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Evaluation de l'assistant RAG")
    parser.add_argument("--api-url", help="Interroge l'API HTTP au lieu de charger l'assistant dans le script")
    parser.add_argument("--no-ragas", action="store_true", help="Desactive les metriques Ragas")
    parser.add_argument("--pause", type=float, default=1.5, help="Pause entre questions (quota Mistral)")
    parser.add_argument("--testset", type=Path, default=TESTSET_PATH)
    args = parser.parse_args(argv)

    from src.config import get_settings

    settings = get_settings()
    testset = json.loads(args.testset.read_text(encoding="utf-8"))
    # Via l'API HTTP, l'assistant garde la date reelle du serveur.
    ask = api_asker(args.api_url) if args.api_url else local_asker(testset.get("reference_date"))

    rows = []
    for item in testset["items"]:
        try:
            result = ask(item["question"])
        except Exception as exc:
            logger.error("Echec sur %s : %s", item["id"], exc)
            result = {"answer": f"ERREUR : {exc}", "sources": [], "contexts": []}
        rows.append(score_item(item, result))
        logger.info("%s -> %s", item["id"], rows[-1]["observed_behavior"])
        time.sleep(args.pause)

    try:
        from src.vectorstore.build_index import get_embeddings

        semantic_similarity(rows, get_embeddings(settings))
    except Exception as exc:
        logger.warning("Similarite semantique indisponible : %s", exc)

    summary = aggregate(rows)
    sims = [r.get("semantic_similarity") for r in rows if r["expected_behavior"] == "answer"]
    summary["semantic_similarity"] = _mean(sims)

    ragas_report: dict[str, Any] = {}
    if not args.no_ragas:
        try:
            ragas_report = run_ragas(rows, settings)
        except Exception as exc:
            logger.warning("Ragas indisponible, metriques lexicales seules : %s", exc)
            ragas_report = {"error": str(exc)[:500]}

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "reference_date": testset.get("reference_date"),
        "llm_model": settings.llm_model,
        "embedding_model": settings.embed_model,
        "summary": summary,
        "ragas": ragas_report,
        "rows": rows,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    (RESULTS_DIR / f"eval_{stamp}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(RESULTS_DIR / f"eval_{stamp}.md", report)
    print(json.dumps({"summary": summary, "ragas": ragas_report.get("means") or ragas_report.get("error")}, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
