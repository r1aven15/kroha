"""Навыки агента: то, что превращает поиск в действие.

Каждый навык — пара «шаблон → исполнение». Планировщик умеет собрать из одной
фразы цепочку шагов («прочитай ссылку и расскажи кратко»), а трассировка
показывает, что именно агент сделал.
"""

from __future__ import annotations

import ast
import re
import time
from dataclasses import dataclass, field

from . import codegen, recipes, site

URL_RE = re.compile(r"https?://[^\s<>\"'«»]+")
_SUMMARY_HINT = re.compile(r"(кратко|коротко|о ч[её]м|суммир|перескаж|что (?:там|внутри)|тезис)", re.I)

# «сделай сайт», «собери лендинг для пекарни», «нужен сайт про кофе», «как сверстать страницу»
_SITE_WORD = r"(?:сайт\w*|лендинг\w*|страниц\w*|визитк\w*|портфолио|одностраничник\w*)"
_SITE_VERB = re.compile(
    r"(созда|сдела|сгенерир|сверста|построй|нарису|напиш|собер|собра|замут|запил|"
    r"хочу|нуж[её]н|нужн|требует|давай|дай|как|помоги)",
    re.I,
)
_CODE_WORD = re.compile(
    r"\b(?:код|кода|коду|кодом|коде|скрипт\w*|программ\w*|прогу|функци\w*|класс\w*|"
    r"модул\w*|утилит\w*|парсер\w*|бота?|боту|ботом)\b",
    re.I,
)
_CODE_VERB = re.compile(
    r"(напиш|напис|сдела|созда|сгенерир|сочин|запрограмм|реализу|собра|дай|нужен|"
    r"нужна|хочу|помоги|можешь|перепиш)",
    re.I,
)
_CODE_MOD = re.compile(
    r"(в файл|сохран\w* в файл|тест\w*|самопроверк\w*|проверк\w*|"
    r"на js|javascript|на ноде|node|аргумент\w*|комментар\w*)",
    re.I,
)
_SELF_REPORT = re.compile(
    r"(чему (ты )?научил|как ты учишься|твой опыт|что ты выучил|как ты улучша|"
    r"статистик\w* задач|что (у тебя )?получается|твои ошибки|журнал задач)",
    re.I,
)
_REVISE_HINT = re.compile(
    r"(это не так|не так|исправ|поправ|передел|поменя|"
    r"сделай (?:его |ее |кнопк|фон|текст|заголов|акцент|цвет)|акцент\w*|"
    r"добавь раздел|убери раздел|заголов|крупнее|мельче|светл\w* тем|темн\w* тем|"
    r"кнопк\w*|цвет\w*|фон\w*|шрифт\w*)",
    re.I,
)

NUM_WORDS = {
    "ноль": 0, "один": 1, "одна": 1, "два": 2, "две": 2, "три": 3, "четыре": 4, "пять": 5,
    "шесть": 6, "семь": 7, "восемь": 8, "девять": 9, "десять": 10, "двадцать": 20,
    "тридцать": 30, "сорок": 40, "пятьдесят": 50, "сто": 100, "тысяча": 1000,
}

_WEEKDAYS = ["понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье"]
_ALLOWED_AST = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Add, ast.Sub, ast.Mult,
    ast.Div, ast.Pow, ast.Mod, ast.FloorDiv, ast.USub, ast.UAdd,
)


def _recipe_note(recipe) -> str:
    parts = recipe.breakdown or [(recipe.source, len(recipe.steps))]
    total = len(recipe.steps)
    if len(parts) == 1:
        return f"Взял {total} {_steps_word(total)} из «{_short_source(parts[0][0])}»."
    pieces = ", ".join(f"{count} из «{_short_source(source)}»" for source, count in parts)
    return f"Собрал {total} {_steps_word(total)}: {pieces}."


def _short_source(source: str) -> str:
    name = source.rstrip("/").rsplit("/", 1)[-1]
    return name[:40]


def _steps_word(n: int) -> str:
    if n % 10 == 1 and n % 100 != 11:
        return "шаг"
    if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        return "шага"
    return "шагов"


_SLOT_FREE = {"time", "date", "stats", "capabilities", "note_list", "forget", "self_report"}


def _needs_slots(name: str) -> bool:
    """Навыки, которым нужен разобранный запрос, по подсказке опыта не зовём."""
    return name not in _SLOT_FREE


@dataclass
class SkillResult:
    answer: str
    sources: list[str] = field(default_factory=list)
    data: dict = field(default_factory=dict)
    ok: bool = True


def _to_expression(text: str) -> str:
    t = text.lower().replace("ё", "е")
    for word, value in NUM_WORDS.items():
        t = re.sub(rf"\b{word}\b", str(value), t)
    percent = re.search(r"(\d+(?:[.,]\d+)?)\s*процент\w*\s+от\s+(\d+(?:[.,]\d+)?)", t)
    if percent:
        return f"{percent.group(1)}/100*{percent.group(2)}".replace(",", ".")
    t = re.sub(r"\b(умножить|умнож)\s+на\b", "*", t)
    t = re.sub(r"\b(разделить|делить|поделить)\s+на\b", "/", t)
    t = re.sub(r"\bв\s+степени\b", "**", t)
    t = re.sub(r"\bплюс\b", "+", t)
    t = re.sub(r"\bминус\b", "-", t)
    t = re.sub(r"\bумножить\b", "*", t)
    t = re.sub(r"\b(разделить|делить|поделить)\b", "/", t)
    t = re.sub(r"[^0-9+\-*/().]", "", t).replace(",", ".")
    return t.strip("+*/")


def _eval_math(expr: str) -> float:
    tree = ast.parse(expr, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_AST):
            raise ValueError("unsupported expression")
    return eval(compile(tree, "<calc>", "eval"), {"__builtins__": {}}, {})


def _format_number(value: float) -> str:
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.6g}"


class Skills:
    def __init__(self, agent):
        self.agent = agent
        self.registry = {
            "learn_url": self.learn_url,
            "remind": self.remind,
            "note_add": self.note_add,
            "note_list": self.note_list,
            "forget": self.forget,
            "stats": self.stats,
            "capabilities": self.capabilities,
            "time": self.time,
            "date": self.date,
            "calc": self.calc,
            "make_site": self.make_site,
            "revise_site": self.revise_site,
            "make_code": self.make_code,
            "revise_code": self.revise_code,
            "self_report": self.self_report,
            "summarize": self.summarize,
        }

    # ------------------------------------------------------------- планировщик
    def plan(self, text: str) -> list[tuple[str, dict]]:
        low = text.lower().replace("ё", "е")
        url = URL_RE.search(text)
        if url and re.search(r"(прочитай|прочти|изучи|выучи|загрузи|запомни|открой)", low):
            steps = [("learn_url", {"url": url.group(0)})]
            if _SUMMARY_HINT.search(low):
                steps.append(("summarize", {"query": "", "source": url.group(0)}))
            return steps

        m = re.search(
            r"напомни(?:ть)?\s*(?:мне)?\s*(?:через\s+(\d+)\s*(секунд\w*|минут\w*|час\w*|мин|сек|ч)\s*)?(?:что|о|про)?\s*(.+)",
            low,
        )
        if m:
            amount = int(m.group(1)) if m.group(1) else 5
            unit = m.group(2) or "минут"
            seconds = amount * (1 if unit.startswith("сек") else 3600 if unit.startswith("ч") else 60)
            return [("remind", {"seconds": seconds, "text": m.group(3).strip()})]

        if re.search(r"(забудь всё|забудь все|очисти память|сотри память|удали свою память)", low):
            return [("forget", {})]
        if re.search(r"(что ты помнишь|покажи заметки|мои заметки|список заметок|что я просил запомнить|что ты записал)", low):
            return [("note_list", {})]
        if _SELF_REPORT.search(low):
            return [("self_report", {})]
        if re.search(r"(сколько (ты )?занимаешь|сколько памяти|размер памяти|сколько весишь|твои размеры|статистика памяти)", low):
            return [("stats", {})]
        if re.search(r"(что ты умеешь|что ты можешь|твои возможности|^помощь$|^help$|какие у тебя навыки|список команд)", low):
            return [("capabilities", {})]
        if re.search(r"(который час|сколько времени|какое (сейчас )?время|подскажи время)", low):
            return [("time", {})]
        if re.search(r"(какое сегодня число|какая (сегодня )?дата|какой сегодня день|какое число)", low):
            return [("date", {})]

        if _CODE_WORD.search(low) and _CODE_VERB.search(low):
            return self._code_plan(text)

        m = re.search(_SITE_WORD + r"\s*(.*)$", low)
        if m and _SITE_VERB.search(low):
            return self._site_plan(m.group(1))

        if self.agent.current_project() and _REVISE_HINT.search(low):
            return [("revise_site", {"feedback": text})]

        if self.agent.current_code() and _CODE_MOD.search(low):
            return [("revise_code", {"feedback": text})]

        m = re.match(r"^(?:запомни|запиши|сохрани|отметь|добавь в заметки)[,:]?\s*(?:что\s+)?(.+)$", text, re.I)
        if m:
            return [("note_add", {"text": m.group(1).strip()})]

        m = re.match(r"^(?:посчитай|вычисли|сколько будет|сколько)\s+(.+)$", low)
        if m and re.search(r"\d|" + "|".join(NUM_WORDS), m.group(1)):
            expr = _to_expression(m.group(1))
            if expr and re.search(r"\d", expr):
                return [("calc", {"expr": expr, "raw": m.group(1)})]
        if re.fullmatch(r"[\d\s+\-*/().,]+", low) and re.search(r"\d", low):
            return [("calc", {"expr": _to_expression(low), "raw": low})]

        m = re.match(
            r"^(?:о ч[её]м|расскажи (?:кратко |коротко )?(?:про|о)|что известно про|что ты знаешь про|суммируй|перескажи)\s*(.*)$",
            low,
        )
        if m:
            return [("summarize", {"query": m.group(1).strip()})]

        # голая ссылка без «прочитай» — всё равно читаем, человек её за этим и присылал
        if url:
            return [("learn_url", {"url": url.group(0)})]

        # правил не хватило — спрашиваем опыт: что обычно делают по таким словам
        suggested = self.agent.experience.suggest(text) if hasattr(self.agent, "experience") else None
        if suggested == "make_code":
            return [("make_code", {"task": text})]
        if suggested == "make_site":
            return self._site_plan("")
        if suggested in self.registry and not _needs_slots(suggested):
            return [(suggested, {})]
        return []

    def _code_plan(self, text: str) -> list[tuple[str, dict]]:
        """«напиши код, который считает слова» → задача для генератора."""
        match = _CODE_WORD.search(text)
        tail = text[match.end():].strip(" .,:;—–-\n") if match else text
        tail = re.sub(r"^(?:для|на|по|под|котор\w*|что\w*|про|чтобы)\s+", "", tail, flags=re.I)
        if _CODE_MOD.search(tail) and not re.search(r"(csv|json|текст|слов|файл|сервер|класс|парс)", tail, re.I):
            tail = ""
        return [("make_code", {"task": tail})]

    def _site_plan(self, tail: str) -> list[tuple[str, dict]]:
        """«сайт для кофейни, потом сделай кнопку красной» → сборка + правка."""
        chunks = [c.strip(" .!?") for c in re.split(r"[,;]|\s+(?:потом|затем|после этого)\s+", tail)]
        chunks = [c for c in chunks if c]
        topic = chunks[0] if chunks else ""
        steps: list[tuple[str, dict]] = [("make_site", {"topic": topic})]
        for extra in chunks[1:]:
            if _REVISE_HINT.search(extra):
                steps.append(("revise_site", {"feedback": extra}))
        return steps

    def run(self, name: str, slots: dict, allow_network: bool = True) -> SkillResult:
        handler = self.registry.get(name)
        if handler is None:
            return SkillResult("Такого навыка у меня нет.")
        return handler(allow_network=allow_network, **slots)

    # ----------------------------------------------------------------- навыки
    def time(self, allow_network: bool = True) -> SkillResult:
        return SkillResult(f"Сейчас {time.strftime('%H:%M')}.")

    def date(self, allow_network: bool = True) -> SkillResult:
        now = time.localtime()
        return SkillResult(f"Сегодня {time.strftime('%d.%m.%Y', now)}, {_WEEKDAYS[now.tm_wday]}.")

    def calc(self, expr: str, raw: str = "", allow_network: bool = True) -> SkillResult:
        try:
            value = _eval_math(expr)
        except Exception:
            return SkillResult(f"Не смог посчитать «{raw or expr}». Напиши числами, например: 2+2*2.")
        return SkillResult(f"{raw or expr} = {_format_number(value)}")

    def note_add(self, text: str, allow_network: bool = True) -> SkillResult:
        text = text.strip().strip(".,")
        if len(text) < 3:
            return SkillResult("Не понял, что запомнить. Скажи: «запомни, что …».")
        self.agent.learn(text, source="заметка", title="заметка", kind="note")
        self.agent.train(refit=False)
        return SkillResult(f"Запомнил: «{text}». Найдётся по вопросу и в списке заметок.")

    def note_list(self, allow_network: bool = True) -> SkillResult:
        notes = self.agent.notes()
        if not notes:
            return SkillResult("Заметок пока нет. Скажи: «запомни, что …».")
        lines = "\n".join(f"• {note}" for note in notes[-10:])
        return SkillResult(f"Мои заметки ({len(notes)}):\n{lines}")

    def remind(self, seconds: int, text: str, allow_network: bool = True) -> SkillResult:
        if not text:
            return SkillResult("Что напомнить? Скажи: «напомни через 10 минут позвонить маме».")
        self.agent.add_reminder(seconds, text)
        when = f"через {seconds // 60} мин" if seconds >= 60 else f"через {seconds} с"
        return SkillResult(f"Хорошо, напомню {when}: {text}.")

    def learn_url(self, url: str, allow_network: bool = True) -> SkillResult:
        if not allow_network:
            return SkillResult("Не могу сходить в сеть: сейчас офлайн-режим.", ok=False)
        try:
            count = self.agent.learn_url(url)
            stats = self.agent.train()
        except Exception as exc:  # сеть, кодировка, таймаут
            return SkillResult(f"Не смог прочитать {url}: {exc}", ok=False)
        if not count:
            return SkillResult(f"Страница {url} прочитана, но текста для запоминания не нашлось.")
        title = self.agent.bank.meta[-1].get("title") or url
        return SkillResult(
            f"Прочитал «{title}»: {count} фрагментов. В памяти теперь {stats['docs']} документов.",
            sources=[url],
        )

    def summarize(self, query: str = "", source: str = "", allow_network: bool = True) -> SkillResult:
        if not len(self.agent.bank):
            return SkillResult("Я ещё ничего не читал, пересказывать нечего.")
        if source:
            docs = [
                d for d in (self.agent.ask(query or "о чём это", allow_network=allow_network)["docs"])
                if d.get("source") == source
            ]
            sentences = [d["sentence"] for d in docs if d.get("sentence")]
            if not sentences:
                return SkillResult("Прочитал, но короткого пересказа не получилось.")
            return SkillResult("Коротко:\n" + "\n".join(f"• {s}" for s in sentences[:3]), sources=[source])

        result = self.agent.ask(query, allow_network=allow_network)
        sentences: list[str] = []
        sources: list[str] = []
        for doc in result["docs"]:
            sentence = doc.get("sentence")
            if sentence and sentence not in sentences:
                sentences.append(sentence)
                sources.append(doc.get("source", ""))
            if len(sentences) == 3:
                break
        if not sentences:
            return SkillResult(f"Про «{query}» в памяти ничего нет.")
        return SkillResult("Коротко:\n" + "\n".join(f"• {s}" for s in sentences), sources=sources)

    def make_site(self, topic: str = "", allow_network: bool = True) -> SkillResult:
        tail = topic.strip(" .")
        recipe = (
            recipes.find_recipe(self.agent, f"сайт лендинг {tail}".strip())
            or recipes.find_recipe(self.agent, "сайт лендинг")
        )
        if tail.lower().startswith(("для ", "про ", "о ", "по ")):
            title = "Сайт " + tail
        elif tail:
            title = "Сайт: " + tail
        else:
            title = "Моя страница"
        project = site.SiteProject(self.agent.projects, site.slugify(tail or title))
        project.prefs.update(self.agent.load_prefs())
        if recipe:
            project.prefs["steps"] = recipe.steps  # материал обновился — шаги тоже
            project.prefs["source"] = recipe.source
        if project.is_new:
            project.prefs["title"] = title
        project.save()
        self.agent.set_current_project(project.slug)

        if recipe:
            note = _recipe_note(recipe)
        else:
            note = (
                "Материала про это в памяти нет — собрал по общему шаблону. "
                "Скинь ссылку («прочитай https://…»), и я переделаю по ней."
            )
        return SkillResult(
            f"Готово: «{project.prefs['title']}». {note}\n"
            f"Открыть: /site/{project.slug}/\n"
            f"Что поправить? Например: «сделай кнопку красной», «добавь раздел Отзывы», "
            f"«заголовок «Кофейня у дома»», «крупнее текст».",
            sources=[recipe.source] if recipe and recipe.source else [],
        )

    def revise_site(self, feedback: str = "", allow_network: bool = True) -> SkillResult:
        slug = self.agent.current_project()
        if not slug:
            return SkillResult("Пока нет сайта, который можно править. Скажи «создай сайт …».")
        project = site.SiteProject(self.agent.projects, slug)
        changes = site.parse_feedback(feedback)
        applied = project.apply(changes) if changes else []
        if not applied and "remove_section" in changes:
            return SkillResult(f"Раздела «{changes['remove_section']}» на странице нет — убирать нечего.")
        if not applied:
            return SkillResult(
                ok=False,
                answer="Понял, что что-то не так, но не понял что именно. Скажи точнее: "
                "«сделай кнопку красной», «добавь раздел Отзывы», «крупнее текст», "
                "«заголовок «Новое название»», «светлая тема»."
            )
        project.save()
        project.log(feedback, applied)
        if "theme" in changes:
            self.agent.save_prefs({"bg": None, "text": None})
        self.agent.save_prefs({k: project.prefs[k] for k in ("accent", "theme", "scale") if k in project.prefs}
                              | {k: project.prefs[k] for k in ("button", "bg", "text") if k in project.prefs})
        return SkillResult(
            "Поправил:\n" + "\n".join(f"• {item}" for item in applied) + f"\nОткрыть: /site/{slug}/"
        )

    def make_code(self, task: str = "", allow_network: bool = True) -> SkillResult:
        """Написать программу: файл, проверка запуском, что дальше править."""
        result = codegen.build(self.agent, task)
        kind_title = codegen.KINDS[result.kind].title
        payload = {
            "name": result.name,
            "lang": codegen.KINDS[result.kind].lang,
            "text": result.source,
            "ran": result.ran,
            "output": result.output[:400],
        }
        if not result.source:
            return SkillResult(
                f"Собрать не вышло: {result.error}.\nПопробовал: {', '.join(result.tried)}.",
                data={"code": payload},
                ok=False,
            )
        head = f"Написал {result.name} — {kind_title}."
        if result.ran:
            first = result.output.splitlines()[0] if result.output else ""
            head += f" Проверил запуском: работает.\n{first}"
        elif result.error.startswith("в браузере"):
            head += " Синтаксис в порядке; запустить здесь нечем — скачай файл и запусти у себя."
        else:
            head += f" Запустить не удалось: {result.error or 'нет подпроцессов'}."
        tail = (
            f"\nЛежит в projects/{self.agent.current_code()}/{result.name}.\n"
            f"Что дальше: «добавь сохранение в файл», «добавь тесты», «перепиши на js»."
        )
        preview = codegen.preview(result.source, limit=12)
        return SkillResult(f"{head}\n\n{preview}\n{tail}", data={"code": payload})

    def revise_code(self, feedback: str = "", allow_network: bool = True) -> SkillResult:
        result, applied = codegen.revise(self.agent, feedback)
        if result is None:
            return SkillResult(
                "Пока нет программы, которую можно править. Скажи «напиши код для …».",
                ok=False,
            )
        if result.ran:
            state = "перезапустил — работает"
        elif result.error.startswith("в браузере"):
            state = "пересобрал, синтаксис в порядке"
        else:
            state = f"запуск не удался: {result.error}"
        payload = {
            "name": result.name,
            "lang": codegen.KINDS[result.kind].lang,
            "text": result.source,
            "ran": result.ran,
            "output": result.output[:400],
        }
        return SkillResult(
            "Поправил:\n" + "\n".join(f"• {item}" for item in applied) + f"\n{result.name}: {state}",
            data={"code": payload},
        )

    def self_report(self, allow_network: bool = True) -> SkillResult:
        """Что агент понял про свою работу: без этого «улучшаюсь» не проверить."""
        return SkillResult(self.agent.experience.report())

    def stats(self, allow_network: bool = True) -> SkillResult:
        s = self.agent.stats()
        models = sum(s["model_bytes"].values()) / 1024
        return SkillResult(
            f"Документов: {s['docs']}, индекс {s['index_bytes'] / 1024:.1f} КБ "
            f"({s['bytes_per_doc_index']} Б на документ).\n"
            f"Тексты: {s['payload_bytes'] / 1024:.1f} КБ, модели: {models:.0f} КБ, "
            f"всего: {s['total_kb']} КБ.\n"
            f"Для сравнения, обычные float32-векторы заняли бы {s['float32_baseline_kb']} КБ."
        )

    def capabilities(self, allow_network: bool = True) -> SkillResult:
        return SkillResult(
            "Я умею:\n"
            "• искать в своей памяти — просто задай вопрос\n"
            "• читать страницы — «прочитай https://…»\n"
            "• запоминать — «запомни, что …», показывать — «что ты помнишь»\n"
            "• напоминать — «напомни через 10 минут позвонить маме»\n"
            "• считать — «сколько будет 17 процентов от 300»\n"
            "• пересказывать — «о чём …»\n"
            "• показывать размер памяти — «сколько памяти ты занимаешь»\n"
            "• учиться правилам — «когда я скажу X, отвечай Y»\n"
            "• писать код — «напиши скрипт для отчёта по csv»: соберу файл и запущу его\n"
            "• учиться на задачах — «чему ты научился» покажет журнал и что получается\n"
            "Чего не умею: рассуждать как большая модель. Я ищу и делаю, а не сочиняю."
        )

    def forget(self, allow_network: bool = True) -> SkillResult:
        self.agent.forget_all()
        return SkillResult("Память очищена. Я снова пустой — можешь учить заново.")
