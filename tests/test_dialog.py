"""Тесты диалогового слоя, навыков и роста агента."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from kroha import dialog
from kroha.agent import Agent
from kroha.intent import IntentModel

DATA = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture()
def agent(tmp_path):
    a = Agent(tmp_path / "kroha")
    for path in sorted(DATA.glob("*.txt")):
        a.learn_file(path)
    a.train()
    return a


def test_greeting_is_a_greeting_not_a_memory_dump(agent):
    result = agent.respond("привет")
    assert result["intent"] == "greeting"
    assert result["answer"].startswith(("Привет", "Здравствуй"))
    assert "Байкал" not in result["answer"] and "кофеин" not in result["answer"].lower()


@pytest.mark.parametrize(
    "message,intent",
    [
        ("спасибо", "thanks"),
        ("как дела", "how_are_you"),
        ("кто ты", "identity"),
        ("пока", "bye"),
        ("привет, как тебя зовут", "identity"),
    ],
)
def test_small_talk_is_handled_without_memory(agent, message, intent):
    result = agent.respond(message)
    assert result["intent"] in (intent, "greeting")
    assert len(result["answer"]) < 400


def test_dialog_normalisation_covers_typos_of_case_and_punctuation(agent):
    for phrase in ("ПРИВЕТ!!!", "  привет  ", "Привет."):
        assert agent.respond(phrase)["intent"] == "greeting"
    assert dialog.match("привет") is not None


def test_capabilities_and_stats_skills(agent):
    caps = agent.respond("что ты умеешь")
    assert "умею" in caps["answer"].lower() and "напомин" in caps["answer"].lower()
    stats = agent.respond("сколько памяти ты занимаешь")
    assert "16" in stats["answer"]


@pytest.mark.parametrize(
    "message,expected",
    [
        ("сколько будет 2+2*2", "6"),
        ("посчитай 17 процентов от 300", "51"),
        ("сколько будет 2 в степени 10", "1024"),
        ("посчитай два плюс три", "5"),
    ],
)
def test_calc_skill(agent, message, expected):
    result = agent.respond(message)
    assert result["intent"] == "calc"
    assert result["answer"].rstrip().endswith(expected)


def test_calc_rejects_code(agent):
    result = agent.respond("посчитай __import__('os').system('echo hi')")
    assert result["intent"] != "calc" or "=" not in result["answer"]


def test_note_is_saved_listed_and_found_by_question(agent):
    agent.respond("запомни, что молоко закончилось")
    listing = agent.respond("что ты помнишь")
    assert "молоко" in listing["answer"].lower()
    assert agent.notes() == ["молоко закончилось"]

    found = agent.respond("что закончилось из еды")
    assert "молоко" in found["answer"].lower()


def test_reminder_fires_on_next_message(agent):
    agent.respond("напомни через 0 секунд позвонить маме")
    result = agent.respond("привет")
    assert "позвонить маме" in result["answer"]
    assert not agent.reminders


def test_taught_rule_wins_over_everything(agent):
    agent.respond("когда я скажу работа, отвечай иду на работу")
    assert agent.respond("работа")["answer"] == "иду на работу"
    assert agent.respond("Работа!")["intent"] == "rule"


def test_unknown_message_falls_back_without_inventing(agent):
    result = agent.respond("блабла каракатица")
    assert result["intent"] in ("fallback", "memory")
    assert "не понял" in result["answer"].lower() or result["confidence"] > 0


def test_memory_questions_still_reach_the_index(agent):
    result = agent.respond("какая максимальная глубина Байкала")
    assert result["intent"] == "memory"
    assert "глубин" in result["answer"].lower()
    assert result["docs"] and result["docs"][0]["sketch"]


def test_trace_shows_the_steps(agent):
    result = agent.respond("сколько будет 2+2")
    assert result["trace"] and "calc" in " ".join(result["trace"])


def test_intent_model_generalises_on_held_out_phrases():
    model = IntentModel().load_builtin()
    rng = random.Random(0)
    by_intent: dict[str, list[str]] = {}
    for text, intent in model.examples:
        by_intent.setdefault(intent, []).append(text)

    train, test = [], []
    for intent, phrases in by_intent.items():
        rng.shuffle(phrases)
        cut = max(1, len(phrases) // 3)
        test += [(p, intent) for p in phrases[:cut]]
        train += [(p, intent) for p in phrases[cut:]]

    model.examples = train
    model.fit()

    # Модель на 190 примерах не обязана угадывать всё: важно, что она отвечает
    # только при явном перевесе, а в остальном честно молчит.
    decided = [(model.decide(text), intent) for text, intent in test]
    decided = [(d, intent) for d, intent in decided if d]
    assert len(decided) >= 0.15 * len(test), "модель молчит почти всегда"
    precision = sum(d[0] == intent for d, intent in decided) / len(decided)
    assert precision >= 0.75, f"precision {precision:.2f} on {len(decided)} decided"


def test_teaching_a_new_intent_works_immediately(agent):
    before = agent.intents.predict("вруби свет на кухне")[0]
    assert before != "light_on"
    for phrase in ("включи свет", "зажги лампу", "вруби свет на кухне", "сделай светло"):
        agent.teach(phrase, "light_on")
    assert agent.intents.predict("включи свет")[0] == "light_on"
    assert agent.intents.predict("вруби свет на кухне")[0] == "light_on"


def test_state_survives_restart(tmp_path):
    home = tmp_path / "kroha"
    a = Agent(home)
    a.learn_file(sorted(DATA.glob("*.txt"))[0])
    a.train()
    a.respond("запомни, что забрать посылку в 18:00")
    a.respond("когда я скажу устал, отвечай отдохни")
    a.respond("напомни через 600 секунд полить цветы")

    b = Agent(home)
    assert b.respond("устал")["answer"] == "отдохни"
    assert "посылку" in b.respond("что ты помнишь")["answer"].lower()
    assert b.reminders and "полить цветы" in b.reminders[0]["text"]


def test_forget_clears_everything(agent):
    agent.respond("запомни, что тестовая заметка")
    assert agent.notes()
    agent.respond("забудь всё")
    assert not len(agent.bank) and not agent.notes()
