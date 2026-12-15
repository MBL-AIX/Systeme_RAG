import json

from eval import evaluate_rag as ev
from src.rag.chain import NO_ANSWER, OFF_TOPIC


def test_keyword_recall_ignores_accents():
    assert ev.keyword_recall("Concert au Mélville avec Laura", ["melville", "Laura", "Chaillot"]) == 2 / 3


def test_token_f1():
    assert ev.token_f1("concert jazz paris", "concert jazz paris") == 1.0
    assert ev.token_f1("cirque", "jazz") == 0.0


def test_detect_behavior():
    assert ev.detect_behavior(NO_ANSWER) == "no_answer"
    assert ev.detect_behavior(OFF_TOPIC) == "off_topic"
    assert ev.detect_behavior("Je vous conseille Gravity & Other Myths.") == "answer"


def test_testset_covers_edge_cases():
    items = json.loads(ev.TESTSET_PATH.read_text(encoding="utf-8"))["items"]
    assert len(items) >= 10
    assert {"answer", "no_answer", "off_topic", "clarify"} <= {i["expected_behavior"] for i in items}


def test_reference_moment_fixes_the_day_of_the_testset():
    moment = ev.reference_moment("2026-12-11")
    assert (moment.year, moment.month, moment.day) == (2026, 12, 11)
    assert moment.tzinfo is not None
    assert ev.reference_moment(None) is None
