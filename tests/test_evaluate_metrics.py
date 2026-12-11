"""Tests des metriques d'evaluation et de la coherence du jeu de test annote."""

import json

import pytest

from eval import evaluate_rag as ev
from src.rag.chain import NO_ANSWER, OFF_TOPIC


def test_normalize_removes_accents_and_case():
    assert ev.normalize("  Éléphant  À  Paris ") == "elephant a paris"


def test_keyword_recall():
    assert ev.keyword_recall("Concert au Mélville avec Laura", ["melville", "Laura", "Chaillot"]) == pytest.approx(2 / 3)
    assert ev.keyword_recall("texte", []) is None


def test_token_f1_bounds():
    assert ev.token_f1("concert jazz paris", "concert jazz paris") == pytest.approx(1.0)
    assert ev.token_f1("cirque", "jazz") == 0.0
    assert ev.token_f1("", "jazz") == 0.0
    assert 0 < ev.token_f1("concert de jazz au Melville", "jazz au Melville le vendredi") < 1


@pytest.mark.parametrize(
    "answer, expected",
    [
        (NO_ANSWER, "no_answer"),
        (OFF_TOPIC, "off_topic"),
        ("Pourriez-vous reformuler votre question ?", "clarify"),
        ("Je vous recommande Gravity & Other Myths à La Villette.", "answer"),
    ],
)
def test_detect_behavior_matches_assistant_templates(answer, expected):
    assert ev.detect_behavior(answer) == expected


def test_behavior_ok_rules():
    assert ev.behavior_ok("answer", "answer")
    assert not ev.behavior_ok("answer", "no_answer")
    assert ev.behavior_ok("no_answer", "clarify")
    assert ev.behavior_ok("clarify", "answer")
    assert not ev.behavior_ok("clarify", "off_topic")
    assert not ev.behavior_ok("off_topic", "answer")


def test_score_and_aggregate():
    items = [
        {"id": "a", "category": "reco", "question": "q", "ground_truth": "Jazz au Melville",
         "expected_keywords": ["Melville"], "expected_behavior": "answer"},
        {"id": "b", "category": "absence", "question": "q2", "ground_truth": "rien",
         "expected_keywords": [], "expected_behavior": "no_answer"},
    ]
    rows = [
        ev.score_item(items[0], {"answer": "Allez au Melville", "contexts": ["Le Melville"], "sources": [{"title": "X"}], "latency_ms": 100}),
        ev.score_item(items[1], {"answer": NO_ANSWER, "contexts": [], "sources": [], "latency_ms": 300}),
    ]
    summary = ev.aggregate(rows)
    assert summary["behavior_accuracy"] == 1.0
    assert summary["answer_keyword_recall"] == 1.0
    assert summary["context_keyword_recall"] == 1.0
    assert summary["edge_case_accuracy"] == 1.0
    assert summary["latency_ms_median"] == 200


def test_cosine():
    assert ev.cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert ev.cosine([1, 0], [0, 1]) == pytest.approx(0.0)
    assert ev.cosine([0, 0], [1, 1]) == 0.0


def test_annotated_testset_is_well_formed():
    data = json.loads(ev.TESTSET_PATH.read_text(encoding="utf-8"))
    items = data["items"]
    assert 10 <= len(items) <= 15
    assert len({i["id"] for i in items}) == len(items)
    behaviors = {i["expected_behavior"] for i in items}
    assert {"answer", "no_answer", "off_topic", "clarify"} <= behaviors
    for item in items:
        assert item["question"].strip() and item["ground_truth"].strip()
        if item["expected_behavior"] == "answer":
            assert item["expected_keywords"], item["id"]


def test_write_markdown(tmp_path):
    report = {
        "generated_at": "2026-12-11T10:00:00",
        "llm_model": "m",
        "embedding_model": "e",
        "summary": {"n_questions": 1, "behavior_accuracy": 1.0},
        "ragas": {"means": {"faithfulness": 0.9}},
        "rows": [{"id": "a", "category": "c", "expected_behavior": "answer", "observed_behavior": "answer",
                  "behavior_ok": True, "answer_keyword_recall": 1.0, "token_f1": 0.5}],
    }
    path = tmp_path / "r.md"
    ev.write_markdown(path, report)
    content = path.read_text(encoding="utf-8")
    assert "ragas_faithfulness | 0.9" in content
    assert "| a | c | answer | answer | oui |" in content
