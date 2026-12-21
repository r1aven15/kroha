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

URL_RE = re.compile(r"https?://[^\s<>\"'«»]+")
_SUMMARY_HINT = re.compile(r"(кратко|коротко|о ч[её]м|суммир|перескаж|что (?:там|внутри)|тезис)", re.I)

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


@dataclass
class SkillResult:
    answer: str
    sources: list[str] = field(default_factory=list)
    data: dict = field(default_factory=dict)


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
        if re.search(r"(сколько (ты )?занимаешь|сколько памяти|размер памяти|сколько весишь|твои размеры|статистика памяти)", low):
            return [("stats", {})]
        if re.search(r"(что ты умеешь|что ты можешь|твои возможности|^помощь$|^help$|какие у тебя навыки|список команд)", low):
            return [("capabilities", {})]
        if re.search(r"(который час|сколько времени|какое (сейчас )?время|подскажи время)", low):
            return [("time", {})]
        if re.search(r"(какое сегодня число|какая (сегодня )?дата|какой сегодня день|какое число)", low):
            return [("date", {})]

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

        return []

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
            return SkillResult("Не могу сходить в сеть: сейчас офлайн-режим.")
        try:
            count = self.agent.learn_url(url)
            stats = self.agent.train()
        except Exception as exc:  # сеть, кодировка, таймаут
            return SkillResult(f"Не смог прочитать {url}: {exc}")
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
            "Чего не умею: рассуждать как большая модель. Я ищу и делаю, а не сочиняю."
        )

    def forget(self, allow_network: bool = True) -> SkillResult:
        self.agent.forget_all()
        return SkillResult("Память очищена. Я снова пустой — можешь учить заново.")
