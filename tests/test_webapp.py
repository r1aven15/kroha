"""Проверка склейки браузерной версии: код INIT из web/app.html должен работать.

Страница исполняет этот код в Pyodide, где корень — /home/pyodide. Тест
подменяет корень на временный каталог и прогоняет сценарий: обучение,
сохранение состояния, восстановление после «перезагрузки».
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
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


def test_chat_returns_code_for_browser_card(browser):
    """Код должен приезжать в ответе: в браузере его проверяет compile, а скачивает карточка."""
    ns, root = browser
    ns["bootstrap"]()
    result = json.loads(ns["chat"]("напиши код для отчёта по csv"))

    assert result["intent"] == "make_code"
    assert result["code"]["name"] == "report.py"
    assert "argparse" in result["code"]["text"]
    assert result["html"] == ""  # код и сайт в одном ответе не смешиваем
    assert (root / ".kroha" / "projects").exists()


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


def test_uploaded_markdown_is_learned(browser):
    ns, _ = browser
    ns["bootstrap"]()
    before = json.loads(ns["memory_info"]())["docs"]
    text = (
        "# Пекарня с нуля\n\n"
        "1. Выберите помещение с отдельным входом и вентиляцией.\n"
        "2. Купите печь и тестомес, проверьте электрику.\n"
        "3. Наймите пекаря и договоритесь о ночных сменах.\n"
    )
    result = json.loads(ns["learn_doc"]("пекарня.md", text))
    assert result["intent"] == "learn_file"
    assert "пекарня.md" in result["answer"]
    assert json.loads(ns["memory_info"]())["docs"] > before
    assert "file:пекарня.md" in json.loads(ns["sources"]())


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


def test_inline_js_is_syntactically_valid(tmp_path):
    """Одна опечатка в скрипте — и страница не запускается вовсе."""
    node = shutil.which("node")
    if not node:
        pytest.skip("node не установлен")
    html = APP.read_text(encoding="utf-8")
    blocks = re.findall(r"<script(?![^>]*src=)[^>]*>(.*?)</script>", html, re.S)
    assert blocks, "в странице нет встроенного скрипта"
    script = tmp_path / "inline.js"
    script.write_text(blocks[-1], encoding="utf-8")
    done = subprocess.run([node, "--check", str(script)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_page_offers_files_and_native_bridge():
    html = APP.read_text(encoding="utf-8")
    assert 'id="fileInput"' in html and 'accept=".txt,.md' in html
    assert "learnDoc" in html, "кнопка «файл» должна звать learn_doc"
    assert "KrohaNative" in html, "в APK ссылки читаются через мост"
    assert "readLink(" in html and "READERS" in html, "нужна цепочка читалок"


def test_native_bridge_contract_matches_android_sources():
    """Страница и APK должны звать одни и те же имена — иначе мост молчит."""
    html = APP.read_text(encoding="utf-8")
    java = (ROOT / "android" / "src" / "ru" / "kroha" / "app" / "NativeBridge.java").read_text(encoding="utf-8")
    activity = (ROOT / "android" / "src" / "ru" / "kroha" / "app" / "MainActivity.java").read_text(encoding="utf-8")
    bridge = re.search(r'addJavascriptInterface\([^,]+,\s*"(\w+)"\)', activity)
    assert bridge, "мост не зарегистрирован в MainActivity"
    assert f'window.{bridge.group(1)}' in html, "страница ждёт другое имя моста"
    for method in re.findall(r"NATIVE\.(\w+)\(", html):
        assert f"public String {method}(" in java or f"public boolean {method}(" in java, method
