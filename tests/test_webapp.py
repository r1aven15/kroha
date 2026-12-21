"""Проверка склейки браузерной версии: код INIT из web/app.html должен работать.

Страница исполняет этот код в Pyodide, где корень — /home/pyodide. Тест
подменяет корень на временный каталог и прогоняет сценарий: обучение,
сохранение состояния, восстановление после «перезагрузки».
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "web" / "app.html"


def _init_source() -> str:
    html = APP.read_text(encoding="utf-8")
    match = re.search(r"const INIT = `(.*?)`;", html, re.S)
    assert match, "в web/app.html не найден блок INIT"
    return match.group(1)


@pytest.fixture()
def browser(tmp_path, monkeypatch):
    root = tmp_path / "pyodide"
    (root / "data").mkdir(parents=True)
    (root / ".kroha").mkdir(parents=True)
    for path in sorted((ROOT / "data").glob("*.txt")):
        shutil.copy2(path, root / "data" / path.name)
    monkeypatch.chdir(ROOT)  # чтобы import kroha находил пакет

    source = _init_source().replace("/home/pyodide", str(root))
    namespace: dict = {"__name__": "browser_runtime"}
    exec(compile(source, "INIT", "exec"), namespace)
    return namespace, root


def test_bootstrap_reads_corpus(browser):
    ns, _ = browser
    info = json.loads(ns["bootstrap"]())
    assert info["docs"] > 5
    assert ns["bootstrap"]()  # повторный вызов не падает


def test_chat_builds_site_and_returns_html(browser):
    ns, _ = browser
    ns["bootstrap"]()
    result = json.loads(ns["chat"]("создай сайт для кофейни"))
    assert result["intent"] == "make_site"
    assert "<!doctype html>" in result["html"].lower()
    assert "сайт" in result["answer"].lower()


def test_learned_link_survives_reload(browser):
    ns, _ = browser
    ns["bootstrap"]()
    before = json.loads(ns["memory_info"]())["docs"]

    text = (
        "Как открыть кофейню\n\n"
        "1. Выберите помещение рядом с потоком людей и проверьте аренду.\n"
        "2. Закупите кофемашину и подпишите договор с поставщиком зерна.\n"
        "3. Наймите бариста и обучите его на своём оборудовании.\n"
    )
    learned = json.loads(ns["learn_url_text"]("https://example.com/coffee", "Как открыть кофейню", text))
    assert learned["intent"] == "learn_url"
    after = json.loads(ns["memory_info"]())["docs"]
    assert after > before

    blob = ns["save_state"]()

    # новая сессия: пустая файловая система (как после перезагрузки страницы)
    fresh_root = browser[1].parent / "pyodide-reloaded"
    (fresh_root / "data").mkdir(parents=True)
    for path in sorted((ROOT / "data").glob("*.txt")):
        shutil.copy2(path, fresh_root / "data" / path.name)
    source = _init_source().replace("/home/pyodide", str(fresh_root))
    fresh: dict = {"__name__": "browser_runtime_reloaded"}
    exec(compile(source, "INIT", "exec"), fresh)
    assert json.loads(fresh["memory_info"]())["docs"] == 0  # до восстановления пусто

    restored = json.loads(fresh["restore_state"](blob))
    assert restored["docs"] == after

    sources = json.loads(fresh["sources"]())
    assert sources.get("https://example.com/coffee") == "Как открыть кофейню"


def test_state_zip_contains_bank_and_projects(browser):
    ns, root = browser
    ns["bootstrap"]()
    ns["chat"]("создай сайт для кофейни")
    import base64
    import io
    import zipfile

    blob = base64.b64decode(ns["save_state"]())

    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        names = archive.namelist()
    assert any(name.startswith(".kroha/bank/") for name in names)
    assert any("/index.html" in name for name in names)
