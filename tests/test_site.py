"""Тесты «агент делает»: рецепт из прочитанного, сборка сайта, правки по замечаниям."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kroha import recipes, site
from kroha.agent import Agent

DATA = Path(__file__).resolve().parent.parent / "data"
LANDING = (DATA / "06_landing.txt").read_text(encoding="utf-8")


@pytest.fixture()
def agent(tmp_path):
    a = Agent(tmp_path / "kroha")
    for path in sorted(DATA.glob("*.txt")):
        a.learn_file(path)
    a.train()
    return a


def test_steps_are_extracted_from_numbered_list():
    steps = recipes.extract_steps(LANDING)
    assert len(steps) >= 6
    assert any("Сверстайте" in s for s in steps)
    assert all(len(s) > 12 for s in steps)


def test_steps_survive_inline_numbering():
    text = "Вступление. 1. Создайте файл index.html и разметку. 2. Подключите стили и шрифты."
    steps = recipes.extract_steps(text)
    assert len(steps) == 2 and steps[0].startswith("Создайте")


def test_recipe_is_found_in_learned_material(agent):
    recipe = recipes.find_recipe(agent, "сайт лендинг")
    assert recipe is not None
    assert "06_landing" in recipe.source
    assert len(recipe.steps) >= 6


def test_recipe_is_none_without_material(tmp_path):
    a = Agent(tmp_path / "empty")
    a.learn("Байкал — самое глубокое озеро планеты.", source="baikal.txt")
    a.train()
    assert recipes.find_recipe(a, "сайт лендинг") is None


def test_last_read_material_wins_over_older_guides(agent):
    agent.learn(
        "Как сделать сайт-визитку.\n1. Возьмите имя, услуги и телефон.\n"
        "2. Соберите один экран с заголовком и кнопкой связи.\n3. Проверьте на телефоне.",
        source="vizitka.html",
        title="Визитка",
    )
    agent.train()
    result = agent.respond("создай сайт для мастера маникюра")
    assert "vizitka.html" in result["answer"] or "3 шага" in result["answer"]
    html = (agent.projects / "dlya-mastera-manikyura" / "index.html").read_text(encoding="utf-8")
    assert "Соберите один экран" in html


def test_several_books_are_merged_and_offtopic_is_ignored(tmp_path):
    a = Agent(tmp_path / "kroha")
    a.learn(
        "Книга про сайты.\n1. Определите аудиторию и её боль.\n"
        "2. Напишите оффер одной строкой.\n3. Соберите прототип на бумаге.",
        source="kniga-sayty.txt",
    )
    a.learn(
        "Книга про вёрстку сайта.\n1. Разметьте страницу семантическими тегами.\n"
        "2. Подключите один файл стилей.\n3. Проверьте вёрстку на ширине 375 пикселей.",
        source="kniga-verstka.txt",
    )
    a.learn(
        "Книга про борщ.\n1. Сварите бульон на мясе.\n"
        "2. Добавьте свёклу и капусту.\n3. Дайте настояться 20 минут.",
        source="kniga-borsh.txt",
    )
    a.train()

    recipe = recipes.find_recipe(a, "сайт лендинг для кофейни")
    assert recipe is not None
    assert len(recipe.sources) == 2, "две книги по теме должны объединиться"
    assert "kniga-borsh.txt" not in recipe.sources, "книга про борщ планом для сайта не является"
    assert any("оффер" in step for step in recipe.steps)
    assert any("стилей" in step for step in recipe.steps)


def test_offtopic_last_read_does_not_hijack_the_plan(agent):
    agent.learn(
        "Книга про борщ.\n1. Сварите бульон на мясе.\n2. Добавьте свёклу и капусту.",
        source="borsh.txt",
    )
    agent.train()
    result = agent.respond("создай сайт для кофейни")
    assert "borsh.txt" not in result["answer"]
    html = (agent.projects / "dlya-kofeyni" / "index.html").read_text(encoding="utf-8")
    assert "Сварите бульон" not in html


def test_site_is_built_from_the_recipe(agent):
    result = agent.respond("создай сайт для кофейни")
    assert result["intent"] == "make_site"
    assert "8 шагов" in result["answer"] or "шага" in result["answer"]

    html = (agent.projects / "dlya-kofeyni" / "index.html").read_text(encoding="utf-8")
    assert "Сайт для кофейни" in html
    assert "Сверстайте страницу" in html
    assert html.count('class="card"') >= 6
    assert "06_landing" in html


def test_revision_changes_color_theme_and_sections(agent):
    agent.respond("создай сайт для кофейни")
    assert "кнопка" in agent.respond("сделай кнопку красной")["answer"]
    assert "светлая тема" in agent.respond("светлая тема")["answer"]
    assert "Отзывы" in agent.respond("добавь раздел Отзывы")["answer"]

    html = (agent.projects / "dlya-kofeyni" / "index.html").read_text(encoding="utf-8")
    assert "#e5484d" in html
    assert "Отзывы" in html
    prefs = json.loads((agent.projects / "dlya-kofeyni" / "prefs.json").read_text(encoding="utf-8"))
    assert prefs["theme"] == "light"


def test_revision_without_details_asks_for_details(agent):
    agent.respond("создай сайт для кофейни")
    result = agent.respond("это не так")
    assert result["intent"] == "revise_site"
    assert "точнее" in result["answer"]


def test_revision_of_missing_section_is_honest(agent):
    agent.respond("создай сайт для кофейни")
    assert "нет" in agent.respond("убери раздел Такого")["answer"]


def test_revision_without_any_site_does_not_crash(tmp_path):
    a = Agent(tmp_path / "k")
    result = a.respond("исправь заголовок")
    assert result["answer"]
    assert result["intent"] != "revise_site"


def test_project_and_taste_survive_restart(tmp_path):
    home = tmp_path / "kroha"
    first = Agent(home)
    first.learn_file(DATA / "06_landing.txt")
    first.train()
    first.respond("создай сайт для кофейни")
    first.respond("сделай кнопку красной")

    second = Agent(home)
    assert second.current_project() == "dlya-kofeyni"
    assert second.load_prefs()["button"] == "#e5484d"

    second.respond("создай сайт для пекарни")
    html = (home / "projects" / "dlya-pekarni" / "index.html").read_text(encoding="utf-8")
    assert "#e5484d" in html, "вкус должен переноситься на новый проект"


def test_slug_is_readable_transliteration():
    assert site.slugify("Сайт для кофейни") == "sayt-dlya-kofeyni"


@pytest.mark.parametrize(
    "feedback,key",
    [
        ("сделай кнопку красной", "button"),
        ("акцент синий", "accent"),
        ("крупнее текст", "scale"),
        ("добавь раздел Цены", "add_section"),
        ("заголовок «Кофейня у дома»", "title"),
        ("сделай фон тёмным", "theme"),
    ],
)
def test_feedback_parsing(feedback, key):
    assert key in site.parse_feedback(feedback)


def test_render_keeps_contrast_for_light_and_dark():
    project = site.SiteProject(Path("/tmp"), "contrast")
    project.prefs.update({"theme": "light", "title": "Тест", "button": "#fde047"})
    light = project.render()
    assert "--btn-fg:#0b0f14" in light  # тёмный текст на светлой кнопке

    project.prefs["button"] = "#1e293b"
    dark = project.render()
    assert "--btn-fg:#ffffff" in dark  # светлый текст на тёмной кнопке


@pytest.mark.parametrize(
    "phrase",
    [
        "сделай сайт",
        "собери сайт для пекарни",
        "напиши сайт",
        "нужен сайт для студии",
        "хочу сайт про кофе",
        "как собрать сайт",
        "свёрстай страницу для мастера",
    ],
)
def test_any_site_phrasing_builds_a_page(agent, phrase):
    """Просьбу «сделай сайт» нельзя удовлетворять инструкцией — нужен файл."""
    result = agent.respond(phrase)
    assert result["intent"] == "make_site", result["answer"]
    slug = agent.current_project()
    assert slug and (agent.projects / slug / "index.html").exists()
    assert "<html" in (agent.projects / slug / "index.html").read_text(encoding="utf-8")


def test_site_phrase_with_follow_up_revision(agent):
    """Одна фраза — два действия: собрать и сразу поправить."""
    result = agent.respond("создай сайт для кофейни, потом сделай кнопку красной")
    assert "Готово" in result["answer"] and "Поправил" in result["answer"]
    slug = agent.current_project()
    assert slug == "dlya-kofeyni"
    page = (agent.projects / slug / "index.html").read_text(encoding="utf-8")
    assert "#e5484d" in page


def test_bare_link_is_read_without_the_word_read(agent):
    plan = agent.skills.plan("https://example.com/article")
    assert plan == [("learn_url", {"url": "https://example.com/article"})]


def test_question_about_landing_is_not_a_build_request(agent):
    names = [name for name, _ in agent.skills.plan("что такое лендинг")]
    assert "make_site" not in names
