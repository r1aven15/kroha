"""Рецепты: как достать из прочитанного текста последовательность действий.

Агент умеет не только цитировать статью, но и вытащить из неё «что делать» —
список шагов. Именно этот список он потом исполняет или показывает как план.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .hashing import content_tokens

_NUM = re.compile(r"^\s*(?:шаг\s*)?\d{1,2}[.)]\s*(.+)$", re.I)
_BULLET = re.compile(r"^\s*[-–—•*]\s*(.+)$")
_VERB = re.compile(
    r"^(созда|откр|добав|сохран|подключ|установ|напиш|встав|выбер|настро|провер|запуст|"
    r"скопир|перейд|нажм|использ|сдела|укаж|заполн|скача|размест|опублик|зарегистр|"
    r"загруз|оформ|верста|сверст)",
    re.I,
)
_SENT = re.compile(r"(?<=[.!?…])\s+")


@dataclass
class Recipe:
    topic: str
    steps: list[str]
    source: str = ""
    title: str = ""
    tags: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.steps)


def _clean(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip().rstrip(";:")


def extract_steps(text: str, limit: int = 8) -> list[str]:
    """Нумерованные пункты, маркеры, а если их нет — предложения с глаголом действия."""
    # фрагменты склеиваются в строку: вернём переносы перед «7. Сделайте …»
    text = re.sub(r"(?<=[^\n])\s+(?=\d{1,2}[.)]\s+[А-ЯЁA-Z])", "\n", text)
    steps: list[str] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        match = _NUM.match(lines[i]) or _BULLET.match(lines[i])
        if not match:
            i += 1
            continue
        step = _clean(match.group(1))
        i += 1
        # фрагмент мог разрезать пункт: доклеиваем продолжение до конца фразы
        while i < len(lines) and not (_NUM.match(lines[i]) or _BULLET.match(lines[i])):
            nxt = _clean(lines[i])
            if not nxt:
                break
            step = _clean(f"{step} {nxt}")
            i += 1
        if 12 <= len(step) <= 320:
            steps.append(step)
    if len(steps) < 2:
        for sentence in _SENT.split(text):
            sentence = _clean(sentence)
            if 20 <= len(sentence) <= 200 and _VERB.match(sentence):
                steps.append(sentence)
    unique: list[str] = []
    for step in steps:
        if step not in unique:
            unique.append(step)
    return unique[:limit]


def find_recipe(agent, topic: str, extra: str = "сайт лендинг страница создать сделай") -> Recipe | None:
    """Найти документ с планом действий: сначала по словам, потом по смыслу."""
    if not len(agent.bank):
        return None

    recent = agent.last_read() if hasattr(agent, "last_read") else None
    if recent:
        steps = extract_steps(agent.doc_text(recent))
        if len(steps) >= 2:
            return Recipe(topic=topic, steps=steps, source=recent, title=recent.rsplit("/", 1)[-1])

    tokens = [t for t in content_tokens(f"{topic} {extra}") if len(t) > 2]
    for idx in agent.search_lexical(tokens, limit=6):
        meta = agent.bank.meta[idx]
        text = agent.doc_text(meta.get("source", "")) or agent.bank.get_text(idx)
        if not text:
            continue
        steps = extract_steps(text)
        if len(steps) >= 2:
            return Recipe(
                topic=topic,
                steps=steps,
                source=meta.get("source", ""),
                title=meta.get("title", ""),
            )

    result = agent.ask(topic, allow_network=False)
    for doc in result["docs"]:
        source = doc.get("source", "")
        text = agent.doc_text(source) if source else ""
        if not text:
            text = doc.get("text") or ""
        steps = extract_steps(text)
        if len(steps) >= 2:
            return Recipe(
                topic=topic,
                steps=steps,
                source=source,
                title=doc.get("title", ""),
            )
    return None
