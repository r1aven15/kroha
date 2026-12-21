"""Опыт: агент запоминает, что сработало, и в следующий раз выбирает это первым.

Три вещи, без которых «с каждой задачей лучше» — это обещание, а не поведение:

* журнал задач — что просили, чем закончилось, сколько заняло;
* таблица «слово → навык» с весами: успех прибавляет, жалоба вычитает;
* счётчик удач по шаблонам кода — следующий похожий заказ начинается с того,
  что уже доказало работоспособность.

Всё детерминировано и мало: последние 200 задач, 400 слов, один JSON-файл.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from .hashing import content_tokens

MAX_JOURNAL = 200
MAX_TOKENS = 400
MAX_WEIGHT = 12.0
GOOD = 1.0
BAD = 1.6
MIN_SCORE = 3.0
MIN_MARGIN = 1.5
STEM = 5

_BAD_RE = re.compile(
    r"(это не так|не так|не то|неправильно|не работает|не получилось|сломал|ошибк|"
    r"переделай|заново|ужас|плохо|не то что|ерунд|бред)",
    re.I,
)
_QUESTION_RE = re.compile(r"^\s*(что|как|почему|зачем|когда|где|кто|сколько|можно|есть|"
                          r"расскажи|объясни|чем)\b", re.I)
_GOOD_RE = re.compile(
    r"(спасибо|спс|благодар|отлично|супер|класс|то что надо|то, что надо|"
    r"как раз|идеально|получилось|круто|молодец|хорошо)",
    re.I,
)


def _stem(word: str) -> str:
    return word[:STEM]


@dataclass
class Experience:
    home: Path
    journal: list[dict] = field(default_factory=list)
    assoc: dict[str, dict[str, float]] = field(default_factory=dict)
    tally: dict[str, dict[str, int]] = field(default_factory=dict)
    last: dict | None = None

    def __post_init__(self) -> None:
        self.path = Path(self.home) / "experience.json"
        self._load()

    # ------------------------------------------------------------- хранение
    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            return
        self.journal = list(data.get("journal", []))[-MAX_JOURNAL:]
        self.assoc = {k: dict(v) for k, v in data.get("assoc", {}).items()}
        self.tally = {k: dict(v) for k, v in data.get("tally", {}).items()}
        self.last = data.get("last")

    def save(self) -> None:
        self.path.write_text(
            json.dumps(
                {"journal": self.journal, "assoc": self.assoc, "tally": self.tally, "last": self.last},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    # ------------------------------------------------------------- обучение
    def tokens(self, text: str) -> list[str]:
        return [_stem(w) for w in content_tokens(text) if len(w) >= 4]

    def record(self, request: str, skill: str, ok: bool = True, note: str = "", seconds: float = 0.0) -> None:
        entry = {
            "ts": round(time.time(), 1),
            "request": request[:160],
            "skill": skill,
            "ok": bool(ok),
            "note": note[:120],
            "s": round(seconds, 3),
        }
        self.journal.append(entry)
        self.journal = self.journal[-MAX_JOURNAL:]
        self.last = entry
        self._weigh(entry["request"], skill, GOOD if ok else -BAD)
        bucket = self.tally.setdefault(skill, {"ok": 0, "fail": 0})
        bucket["ok" if ok else "fail"] += 1
        self.save()

    def _weigh(self, request: str, skill: str, delta: float) -> None:
        for token in self.tokens(request):
            row = self.assoc.setdefault(token, {})
            row[skill] = round(max(-MAX_WEIGHT, min(MAX_WEIGHT, row.get(skill, 0.0) + delta)), 2)
            if row[skill] == 0:
                del row[skill]
        if len(self.assoc) > MAX_TOKENS:
            keep = sorted(
                self.assoc.items(),
                key=lambda kv: sum(abs(w) for w in kv[1].values()),
                reverse=True,
            )[:MAX_TOKENS]
            self.assoc = dict(keep)

    def note_attempt(self, name: str, ok: bool) -> None:
        """Удача/промах шаблона: только счётчик, без журнала и слов."""
        bucket = self.tally.setdefault(name, {"ok": 0, "fail": 0})
        bucket["ok" if ok else "fail"] += 1
        self.save()

    # ------------------------------------------------------------- реакция
    def react(self, message: str) -> str | None:
        """«не так» — минус прошлой задаче, «спасибо» — плюс. Остальное — не реакция."""
        if not self.last:
            return None
        if _BAD_RE.search(message):
            self._weigh(self.last["request"], self.last["skill"], -BAD)
            self.last["ok"] = False
            self.last["note"] = "жалоба: " + message[:80]
            bucket = self.tally.setdefault(self.last["skill"], {"ok": 0, "fail": 0})
            bucket["fail"] += 1
            bucket["ok"] = max(0, bucket["ok"] - 1)
            self.save()
            return "bad"
        if _GOOD_RE.search(message):
            self._weigh(self.last["request"], self.last["skill"], GOOD * 0.5)
            bucket = self.tally.setdefault(self.last["skill"], {"ok": 0, "fail": 0})
            bucket["ok"] += 1
            self.save()
            return "good"
        return None

    # ------------------------------------------------------------- подсказка
    def suggest(self, text: str) -> str | None:
        """Какое действие вероятнее всего ждут — по словам прошлых удачных задач."""
        if "?" in text or _QUESTION_RE.match(text):
            return None  # спрашивают — пусть отвечает память, а не привычка
        votes: dict[str, float] = {}
        for token in set(self.tokens(text)):
            for skill, weight in self.assoc.get(token, {}).items():
                if weight > 0:
                    votes[skill] = votes.get(skill, 0.0) + weight
        if not votes:
            return None
        ranked = sorted(votes.items(), key=lambda kv: -kv[1])
        best, score = ranked[0]
        runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
        if score >= MIN_SCORE and score - runner_up >= MIN_MARGIN:
            return best
        return None

    def order(self, candidates: list[str]) -> list[str]:
        """Шаблоны по надёжности: у кого доля удач выше, тот и пробуется первым."""
        def rate(name: str) -> float:
            stat = self.tally.get(name) or {}
            ok, fail = stat.get("ok", 0), stat.get("fail", 0)
            return (ok + 1) / (ok + fail + 2)  # сглаживание: без истории — 0.5

        return sorted(candidates, key=lambda name: (-rate(name), candidates.index(name)))

    # --------------------------------------------------------------- отчёт
    def report(self) -> str:
        if not self.journal:
            return (
                "Опыта пока нет: я не решил ни одной задачи. Скажи «напиши код для …» или "
                "«создай сайт …» — и я начну считать, что у меня получается."
            )
        lines = [f"Задач в журнале: {len(self.journal)}."]
        skills = sorted(self.tally.items(), key=lambda kv: -(kv[1].get("ok", 0) + kv[1].get("fail", 0)))
        if skills:
            lines.append("Что получается:")
            for name, stat in skills[:6]:
                ok, fail = stat.get("ok", 0), stat.get("fail", 0)
                total = ok + fail
                share = round(100 * ok / total) if total else 0
                lines.append(f"• {name}: удачно {ok} из {total} ({share}%)")
        lessons = [entry for entry in self.journal if entry.get("note", "").startswith("жалоба")]
        if lessons:
            lines.append("Последние замечания:")
            for entry in lessons[-3:]:
                lines.append(f"• «{entry['request'][:60]}» — {entry['note'][:80]}")
        learned = [
            (token, skill, weight)
            for token, row in self.assoc.items()
            for skill, weight in row.items()
            if weight >= MIN_SCORE
        ]
        learned.sort(key=lambda item: -item[2])
        if learned:
            lines.append("Связал слова с действиями:")
            for token, skill, weight in learned[:6]:
                lines.append(f"• «{token}…» → {skill} ({weight:g})")
        return "\n".join(lines)
