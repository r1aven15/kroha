"""Тесты «агент пишет код»: файл появляется, запускается и правится по замечанию.

Главное здесь — не текст ответа, а то, что сгенерированная программа реально
исполняется: каждый шаблон прогоняется через `verify()` настоящим подпроцессом.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from kroha import codegen
from kroha.agent import Agent

DATA = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture()
def agent(tmp_path):
    a = Agent(tmp_path / "kroha")
    for path in sorted(DATA.glob("*.txt")):
        a.learn_file(path)
    a.train()
    return a


def _run(path: Path, flag: str = "--demo") -> subprocess.CompletedProcess:
    command = ["node", str(path), flag] if path.suffix == ".js" else [sys.executable, str(path), flag]
    return subprocess.run(command, cwd=path.parent, capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("kind", sorted(codegen.KINDS))
def test_every_template_is_a_running_program(tmp_path, kind):
    info = codegen.KINDS[kind]
    spec = {"title": info.title, "filename": info.filename, "mods": [], "task": "проверка"}
    path = tmp_path / info.filename
    path.write_text(codegen._fill(info.source, spec), encoding="utf-8")

    ok, output, error = codegen.verify(path, info.lang)

    assert ok, error
    assert output.strip()


@pytest.mark.parametrize(
    "task,expected",
    [
        ("отчёт по csv", "csv_report"),
        ("частотный анализ слов", "text_stats"),
        ("отфильтровать json по полю", "json_filter"),
        ("текст со страницы по ссылке", "web_text"),
        ("разложить файлы в папке", "file_cleanup"),
        ("сервер api с маршрутами", "api_server"),
        ("класс для корзины товаров", "class_scaffold"),
    ],
)
def test_template_is_chosen_by_task(task, expected):
    assert codegen.pick(task)[0] == expected


def test_javascript_is_chosen_when_asked():
    assert codegen.pick("подсчёт слов на js", lang="js") == ["js_tool"]


def test_agent_writes_a_file_that_runs(agent):
    reply = agent.respond("напиши код для отчёта по csv")

    assert reply["intent"] == "make_code"
    code = reply["code"]
    assert code["name"] == "report.py" and code["ran"] is True

    written = agent.projects / agent.current_code() / code["name"]
    assert written.exists()
    assert "argparse" in written.read_text(encoding="utf-8")
    done = _run(written)
    assert done.returncode == 0 and "итого" in done.stdout


def test_code_phrasings_are_all_planned(agent):
    for phrase in (
        "напиши код для отчёта по csv",
        "сделай скрипт, который считает слова в тексте",
        "напиши программу на python для json",
        "нужен код для сервера api",
        "напиши класс для корзины",
    ):
        steps = agent.skills.plan(phrase)
        assert steps and steps[0][0] == "make_code", phrase


def test_site_is_still_a_site(agent):
    steps = agent.skills.plan("сделай сайт для пекарни")
    assert steps and steps[0][0] == "make_site"


def test_revision_adds_saving_and_tests(agent):
    agent.respond("напиши код для отчёта по csv")
    path = agent.projects / agent.current_code() / "report.py"

    assert agent.respond("добавь сохранение в файл")["intent"] == "revise_code"
    assert '"report.txt"' in path.read_text(encoding="utf-8")

    assert agent.respond("добавь тесты")["intent"] == "revise_code"
    assert "_self_test" in path.read_text(encoding="utf-8")
    done = _run(path, "--test")
    assert done.returncode == 0, done.stderr
    assert "самопроверка пройдена" in done.stdout


def test_js_revision_switches_language(agent):
    agent.respond("напиши код для отчёта по csv")
    agent.respond("перепиши на js")
    assert (agent.projects / agent.current_code() / "tool.js").exists()


def test_browser_verifies_by_compile_only(tmp_path, monkeypatch):
    monkeypatch.setattr(codegen, "_BROWSER", True)
    path = tmp_path / "main.py"
    path.write_text("print('привет')\n", encoding="utf-8")
    assert codegen.verify(path, "py")[0] is True

    path.write_text("print('привет'\n", encoding="utf-8")
    ok, _, error = codegen.verify(path, "py")
    assert ok is False and "синтаксис" in error


def test_failed_template_falls_through_to_next(tmp_path, monkeypatch):
    """Сломанный шаблон не должен выдаваться за готовую программу."""
    broken = codegen.Kind("csv_report", "Сломанный", "py", codegen.KINDS["csv_report"].pattern,
                          "def broken(:\n", "report.py")
    monkeypatch.setitem(codegen.KINDS, "csv_report", broken)

    a = Agent(tmp_path / "kroha")
    result = codegen.build(a, "отчёт по csv")

    assert result.kind != "csv_report"
    assert result.ran is True
    assert any("csv_report" in step for step in result.tried)
