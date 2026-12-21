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
    sources: list[str] = field(default_factory=list)
    breakdown: list[tuple[str, int]] = field(default_factory=list)
    score: float = 0.0
    tags: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.steps)


def _clean(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip().rstrip(";:")


def _shorten(step: str, limit: int = 420) -> str:
    """Длинный пункт обрезаем по границе фразы, а не выбрасываем целиком."""
    if len(step) <= limit:
        return step
    cut = step[:limit]
    for mark in (". ", "! ", "? ", "; ", ", "):
        pos = cut.rfind(mark)
        if pos > limit * 0.55:
            return cut[: pos + 1].strip()
    return cut.rstrip() + "…"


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
        if len(step) >= 12:
            steps.append(_shorten(step))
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


def _stems(tokens) -> set[str]:
    # 4 символа, а не 5: «сайт» и «сайты» должны сойтись
    return {token[:4] for token in tokens if len(token) > 2}


def _topic_match(text: str, topic_stems: set[str]) -> float:
    """Насколько документ вообще про то, что просят: доля слов темы, найденных в тексте."""
    if not topic_stems:
        return 0.0
    found = _stems(content_tokens(text)) & topic_stems
    return len(found) / min(len(topic_stems), 3)


def _collect_sources(agent, topic: str, extra: str, limit: int = 16) -> list[str]:
    sources: list[str] = []

    def add(src: str | None) -> None:
        if src and src not in sources:
            sources.append(src)

    if hasattr(agent, "last_read"):
        add(agent.last_read())

    query = [token for token in content_tokens(f"{topic} {extra}") if len(token) > 2]
    for idx in agent.search_lexical(query, limit=limit):
        add(agent.bank.meta[idx].get("source", ""))

    try:
        for doc in agent.ask(topic, allow_network=False)["docs"]:
            add(doc.get("source", ""))
    except Exception:
        pass
    return sources


def _dedupe(steps: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for step in steps:
        key = re.sub(r"\W+", "", step.lower())[:60]
        if key and key not in seen:
            seen.add(key)
            unique.append(step)
    return unique


def find_recipe(
    agent,
    topic: str,
    extra: str = "сайт лендинг страница создать сделай",
    min_score: float = 0.30,
    max_steps: int = 10,
) -> Recipe | None:
    """Выбрать лучший план из всех подходящих документов, а не последний прочитанный.

    Оценка = совпадение с темой (0.55) + полнота плана (0.35) + свежесть (0.10).
    Документ без шагов не участвует: энциклопедическая статья планом не является.
    Если только что прочитанный материал сам содержит план, он идёт первым,
    а остальные подходящие документы дополняют его шагами.
    """
    if not len(agent.bank):
        return None

    topic_stems = _stems(content_tokens(topic))
    recent = agent.last_read() if hasattr(agent, "last_read") else None

    scored: list[tuple[float, str, list[str]]] = []
    for source in _collect_sources(agent, topic, extra):
        text = agent.doc_text(source) or ""
        if len(text) < 40:
            continue
        steps = extract_steps(text, limit=max_steps)
        if len(steps) < 2:
            continue
        match = _topic_match(text, topic_stems)
        if topic_stems and match == 0:
            continue  # про борщ планом для сайта не станет, сколько бы шагов там ни было
        score = 0.55 * match + 0.35 * min(len(steps), 6) / 6
        if source == recent:
            score += 0.10
        scored.append((score, source, steps))

    if not scored:
        return None
    scored.sort(key=lambda item: -item[0])
    best_score, best_source, best_steps = scored[0]
    if best_score < min_score:
        return None

    primary = next((item for item in scored if item[1] == recent), None)
    if primary and primary[0] >= 0.7 * best_score:
        pass
    else:
        primary = scored[0]

    chosen = [(primary[1], primary[2])]
    for score, source, steps in scored:
        if source == primary[1] or len(chosen) >= 3:
            continue
        if score < 0.7 * best_score:
            continue
        chosen.append((source, steps))

    merged: list[str] = []
    seen: set[str] = set()
    counts: dict[str, int] = {}
    for source, source_steps in chosen:
        for step in _dedupe(source_steps):
            key = re.sub(r"\W+", "", step.lower())[:60]
            if not key or key in seen or len(merged) >= max_steps:
                continue
            seen.add(key)
            merged.append(step)
            counts[source] = counts.get(source, 0) + 1

    return Recipe(
        topic=topic,
        steps=merged,
        source=primary[1],
        title=primary[1].rsplit("/", 1)[-1],
        sources=[source for source, _ in chosen],
        breakdown=[(source, count) for source, count in counts.items()],
        score=round(primary[0], 3),
    )
