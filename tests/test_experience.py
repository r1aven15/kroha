"""Тесты «агент учится на задачах»: журнал, веса слов, реакции, порядок шаблонов."""

from __future__ import annotations

from pathlib import Path

import pytest

from kroha.agent import Agent
from kroha.experience import MAX_JOURNAL, MAX_TOKENS, MIN_SCORE, Experience

DATA = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture()
def exp(tmp_path):
    return Experience(tmp_path)


@pytest.fixture()
def agent(tmp_path):
    a = Agent(tmp_path / "kroha")
    for path in sorted(DATA.glob("*.txt")):
        a.learn_file(path)
    a.train()
    return a


def test_success_raises_weight_and_teaches_suggestion(exp):
    assert exp.suggest("сделай отчёт по продажам csv") is None
    exp.record("напиши отчёт по продажам csv", "make_code", ok=True)
    exp.record("сделай отчёт по продажам csv", "make_code", ok=True)

    assert exp.suggest("отчёт по продажам csv") == "make_code"
    assert exp.tally["make_code"]["ok"] == 2


def test_single_case_is_not_enough(exp):
    """Один удачный разбор — не привычка: подсказка должна набрать вес."""
    exp.record("напиши отчёт по продажам csv", "make_code", ok=True)
    assert exp.suggest("отчёт по продажам csv") is None
    assert exp.assoc["отчёт"]["make_code"] < MIN_SCORE


def test_questions_are_never_hijacked(exp):
    for _ in range(3):
        exp.record("напиши отчёт по продажам csv", "make_code", ok=True)
    assert exp.suggest("что такое отчёт по продажам csv?") is None
    assert exp.suggest("как сделать отчёт по продажам csv") is None


def test_complaint_lowers_weight_and_is_remembered(exp):
    exp.record("напиши отчёт по продажам csv", "make_code", ok=True)
    before = exp.assoc["отчёт"]["make_code"]

    assert exp.react("это не так, переделай") == "bad"
    assert exp.assoc["отчёт"]["make_code"] < before
    assert exp.last["ok"] is False
    assert exp.tally["make_code"]["fail"] == 1
    assert "жалоба" in exp.report()


def test_praise_is_recorded(exp):
    exp.record("напиши отчёт по csv", "make_code", ok=True)
    assert exp.react("спасибо, то что надо") == "good"
    assert exp.tally["make_code"]["ok"] == 2


def test_order_prefers_what_worked(exp):
    for _ in range(3):
        exp.note_attempt("csv_report", True)
    exp.note_attempt("cli_tool", False)

    assert exp.order(["cli_tool", "csv_report"])[0] == "csv_report"
    assert exp.order(["cli_tool", "csv_report"])[1] == "cli_tool"


def test_state_is_capped(exp):
    """Опыт не должен расти бесконечно: иначе он съест ту память, которую экономит."""
    for i in range(MAX_JOURNAL + 40):
        exp.record(f"задача {i} про отчёты и таблицы", "make_code", ok=True)
    for i in range(MAX_TOKENS + 100):
        exp.record(f"уникальноеслово{i} в задаче", "make_code", ok=True)

    assert len(exp.journal) == MAX_JOURNAL
    assert len(exp.assoc) <= MAX_TOKENS


def test_state_survives_restart(tmp_path):
    first = Experience(tmp_path)
    first.record("напиши отчёт по продажам csv", "make_code", ok=True)
    first.record("сделай отчёт по продажам csv", "make_code", ok=True)

    again = Experience(tmp_path)

    assert again.tally["make_code"]["ok"] == 2
    assert again.suggest("отчёт по продажам csv") == "make_code"


def test_agent_records_task_and_learns_from_complaint(agent):
    agent.respond("напиши код для отчёта по csv")
    entry = agent.experience.journal[-1]
    assert entry["skill"] == "make_code" and entry["ok"] is True

    agent.respond("это не так")
    assert agent.experience.tally["make_code"]["fail"] == 1


def test_empty_memory_is_a_miss(tmp_path):
    empty = Agent(tmp_path / "kroha")
    empty.respond("посоветуй фильм на вечер")
    assert any(e["skill"] == "fallback" and not e["ok"] for e in empty.experience.journal)


def test_report_is_reachable_by_phrase(agent):
    agent.respond("напиши код для отчёта по csv")
    reply = agent.respond("чему ты научился")
    assert reply["intent"] == "self_report"
    assert "make_code" in reply["answer"]


def test_classifier_learns_phrases_in_batches(agent):
    """Пять разобранных правилами фраз — новые примеры для классификатора."""
    before = len(agent.intents.examples)
    for _ in range(5):
        agent.respond("напиши код для отчёта по csv")
    assert len(agent.intents.examples) > before
