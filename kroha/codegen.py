"""Пишем код: собираем рабочую программу из проверенных заготовок и запускаем её.

Никакой генерации «из головы»: заготовка — это настоящая программа на stdlib,
с демо-данными и `--demo`, поэтому её можно запустить сразу после сборки.
Что именно просили, решают слова задачи; какой шаблон брать первым — опыт
(какой шаблон чаще доживал до рабочего запуска).

Проверка честная: сначала `compile()`, потом настоящий запуск `--demo`
(в браузере запуска нет — там Pyodide без подпроцессов, и мы так и говорим).
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from .site import slugify

MAX_TRIES = 3
RUN_TIMEOUT = 20
_BROWSER = sys.platform == "emscripten"

# --------------------------------------------------------------- заготовки

_CSV = '''#!/usr/bin/env python3
"""__TITLE__

Отчёт по CSV: группировка по одной колонке и сумма по другой.
Собрано агентом «Кроха». Запуск:

    python __FILE__ --demo
    python __FILE__ sales.csv --by город --sum сумма --out report.txt
"""

from __future__ import annotations

import argparse
import csv
import io
from collections import defaultdict

DEMO = """город,товар,сумма
Москва,кофе,320
Казань,чай,180
Москва,чай,210
Казань,кофе,150
Самара,кофе,90
"""


def load(path):
    if not path:
        return list(csv.DictReader(io.StringIO(DEMO)))
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def report(rows, by, total):
    groups = defaultdict(float)
    skipped = 0
    for row in rows:
        try:
            groups[row.get(by, "—")] += float(row.get(total, "") or 0)
        except (TypeError, ValueError):
            skipped += 1
    if not groups:
        return "Не нашёл колонки «%s» и «%s». Есть: %s" % (
            by, total, ", ".join(rows[0].keys()) if rows else "ничего",
        )
    width = max(len(name) for name in groups)
    lines = ["%-*s  %10s" % (width, "", "сумма")]
    for name, value in sorted(groups.items(), key=lambda kv: -kv[1]):
        lines.append("%-*s  %10.2f" % (width, name, value))
    lines.append("%-*s  %10.2f" % (width, "итого", sum(groups.values())))
    if skipped:
        lines.append("\\nстрок без числа в «%s»: %d" % (total, skipped))
    return "\\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="__TITLE__")
    parser.add_argument("path", nargs="?", help="CSV-файл; без него — встроенный пример")
    parser.add_argument("--demo", action="store_true", help="считать встроенный пример")
    parser.add_argument("--by", default="город", help="колонка для группировки")
    parser.add_argument("--sum", default="сумма", help="колонка с числами")
    parser.add_argument("--out", help="куда сохранить отчёт")
    args = parser.parse_args()

    text = report(load(None if args.demo else args.path), args.by, args.sum)
    print(text)
    out = args.out or __DEFAULT_OUT__
    if out:
        with open(out, "w", encoding="utf-8") as fh:
            fh.write(text + "\\n")
        print("\\nСохранено: " + out)


if __name__ == "__main__":
    main()
'''

_TEXT = '''#!/usr/bin/env python3
"""__TITLE__

Статистика текста: слова, повторы, длина предложений.
Собрано агентом «Кроха». Запуск:

    python __FILE__ --demo
    python __FILE__ article.txt --top 15 --out stats.txt
"""

from __future__ import annotations

import argparse
import re
from collections import Counter

DEMO = """Кроха — маленький агент. Он читает тексты и хранит смысл в шестнадцати
байтах на документ. Кроха не зовёт чужих моделей: только свои коды и своя память."""

WORD = re.compile(r"[0-9a-zа-яё]+", re.I)
SENTENCE = re.compile(r"[^.!?]+[.!?]?")
STOP = set("и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по "
           "только ее мне было вот от меня еще нет о из ему теперь когда даже".split())


def read(path):
    if not path:
        return DEMO
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def analyse(text, top=10):
    words = [w.lower() for w in WORD.findall(text)]
    sentences = [s.strip() for s in SENTENCE.findall(text) if s.strip()]
    content = [w for w in words if w not in STOP and len(w) > 3]
    counts = Counter(content)
    longest = max(sentences, key=len) if sentences else ""
    lines = [
        "символов: %d" % len(text),
        "слов: %d" % len(words),
        "предложений: %d" % len(sentences),
        "уникальных значимых слов: %d" % len(counts),
        "средняя длина предложения: %.1f слов" % (
            len(words) / len(sentences) if sentences else 0),
        "",
        "чаще всего:",
    ]
    for word, hits in counts.most_common(top):
        lines.append("  %-20s %d" % (word, hits))
    if longest:
        lines.append("")
        lines.append("самое длинное предложение (%d симв.):" % len(longest))
        lines.append("  " + (longest[:200] + "…" if len(longest) > 200 else longest))
    return "\\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="__TITLE__")
    parser.add_argument("path", nargs="?", help="текстовый файл; без него — пример")
    parser.add_argument("--demo", action="store_true", help="считать встроенный текст")
    parser.add_argument("--top", type=int, default=10, help="сколько слов показать")
    parser.add_argument("--out", help="куда сохранить отчёт")
    args = parser.parse_args()

    text = analyse(read(None if args.demo else args.path), args.top)
    print(text)
    out = args.out or __DEFAULT_OUT__
    if out:
        with open(out, "w", encoding="utf-8") as fh:
            fh.write(text + "\\n")
        print("\\nСохранено: " + out)


if __name__ == "__main__":
    main()
'''

_JSON = '''#!/usr/bin/env python3
"""__TITLE__

Фильтр JSON: оставить записи, где поле совпадает или содержит подстроку.
Собрано агентом «Кроха». Запуск:

    python __FILE__ --demo
    python __FILE__ data.json --field статус --value активен --out active.json
"""

from __future__ import annotations

import argparse
import json

DEMO = [
    {"имя": "Аня", "город": "Москва", "статус": "активен", "заказы": 4},
    {"имя": "Борис", "город": "Казань", "статус": "спит", "заказы": 0},
    {"имя": "Вера", "город": "Москва", "статус": "активен", "заказы": 7},
]


def load(path):
    if not path:
        return DEMO
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, dict):
        data = data.get("items") or data.get("data") or [data]
    return list(data)


def matches(record, field_name, value, contains):
    if not field_name:
        return True
    raw = record.get(field_name)
    if raw is None:
        return False
    if contains:
        return contains.lower() in str(raw).lower()
    return str(raw).lower() == str(value).lower()


def main():
    parser = argparse.ArgumentParser(description="__TITLE__")
    parser.add_argument("path", nargs="?", help="JSON-файл; без него — пример")
    parser.add_argument("--demo", action="store_true", help="взять встроенные записи")
    parser.add_argument("--field", default="статус", help="по какому полю фильтровать")
    parser.add_argument("--value", default="активен", help="точное значение поля")
    parser.add_argument("--contains", help="подстрока вместо точного значения")
    parser.add_argument("--out", help="куда сохранить результат")
    args = parser.parse_args()

    records = load(None if args.demo else args.path)
    kept = [r for r in records if matches(r, args.field, args.value, args.contains)]
    print("записей: %d, подошло: %d" % (len(records), len(kept)))
    for record in kept:
        print("  " + json.dumps(record, ensure_ascii=False))
    out = args.out or __DEFAULT_OUT__
    if out:
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(kept, fh, ensure_ascii=False, indent=2)
        print("\\nСохранено: " + out)


if __name__ == "__main__":
    main()
'''

_WEB = '''#!/usr/bin/env python3
"""__TITLE__

Забрать страницу из интернета и вытащить из неё текст — без сторонних библиотек.
Собрано агентом «Кроха». Запуск:

    python __FILE__ --demo
    python __FILE__ https://example.com --limit 800 --out page.txt
"""

from __future__ import annotations

import argparse
import re
from html.parser import HTMLParser
from urllib.request import Request, urlopen

DEMO_HTML = """<html><head><title>Демо-страница</title></head><body>
<h1>Заголовок</h1><p>Первый абзац текста.</p><script>var x = 1;</script>
<p>Второй абзац — он тоже должен попасть в результат.</p></body></html>"""

SKIP = {"script", "style", "nav", "footer", "header", "noscript", "svg"}


class Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.title = ""
        self.parts = []
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in SKIP:
            self._skip += 1
        if tag == "title":
            self._in_title = True

    def handle_endtag(self, tag):
        if tag in SKIP and self._skip:
            self._skip -= 1
        if tag == "title":
            self._in_title = False

    def handle_data(self, data):
        text = data.strip()
        if not text:
            return
        if self._in_title:
            self.title = (self.title + " " + text).strip()
        elif not self._skip:
            self.parts.append(text)

    def result(self):
        body = re.sub(r"[ \\t]+", " ", "\\n".join(self.parts))
        return self.title or "(без заголовка)", body.strip()


def fetch(url, timeout=15):
    if url == "demo":
        return DEMO_HTML
    request = Request(url, headers={
        "User-Agent": "Mozilla/5.0 (compatible; Kroha/1.0)",
        "Accept-Language": "ru,en;q=0.8",
    })
    with urlopen(request, timeout=timeout) as response:
        raw = response.read(2_000_000)
        charset = response.headers.get_content_charset() or "utf-8"
    return raw.decode(charset, errors="replace")


def main():
    parser = argparse.ArgumentParser(description="__TITLE__")
    parser.add_argument("url", nargs="?", default="demo", help="адрес страницы")
    parser.add_argument("--demo", action="store_true", help="разобрать встроенную страницу")
    parser.add_argument("--limit", type=int, default=1200, help="сколько символов текста")
    parser.add_argument("--out", help="куда сохранить текст")
    args = parser.parse_args()

    parser_text = Text()
    parser_text.feed(fetch("demo" if args.demo else args.url))
    title, body = parser_text.result()
    text = title + "\\n\\n" + body[: args.limit]
    print(text)
    out = args.out or __DEFAULT_OUT__
    if out:
        with open(out, "w", encoding="utf-8") as fh:
            fh.write(text + "\\n")
        print("\\nСохранено: " + out)


if __name__ == "__main__":
    main()
'''

_FILES = '''#!/usr/bin/env python3
"""__TITLE__

Порядок в папке: переименовать файлы по маске в аккуратные имена.
По умолчанию только показывает, что сделает; --apply — делает.
Собрано агентом «Кроха». Запуск:

    python __FILE__ --demo
    python __FILE__ ~/Загрузки --mask "*.jpg" --prefix фото --apply
"""

from __future__ import annotations

import argparse
import re
import tempfile
from pathlib import Path

SAFE = re.compile(r"[^\\w.\\-]+", re.U)


def plan(folder, mask, prefix):
    files = sorted(p for p in Path(folder).glob(mask) if p.is_file())
    moves = []
    for number, path in enumerate(files, 1):
        stem = SAFE.sub("-", path.stem.lower()).strip("-") or "file"
        name = "%s-%02d-%s%s" % (prefix or "file", number, stem, path.suffix.lower())
        target = path.with_name(name)
        if target != path:
            moves.append((path, target))
    return moves


def apply(moves):
    done = []
    for source, target in moves:
        if target.exists():
            print("пропуск: %s уже есть" % target.name)
            continue
        source.rename(target)
        done.append((source, target))
    return done


def main():
    parser = argparse.ArgumentParser(description="__TITLE__")
    parser.add_argument("folder", nargs="?", help="папка; без неё — демо-папка")
    parser.add_argument("--demo", action="store_true", help="сделать демо-папку")
    parser.add_argument("--mask", default="*", help="какие файлы брать, например *.jpg")
    parser.add_argument("--prefix", default="файл", help="начало нового имени")
    parser.add_argument("--apply", action="store_true", help="переименовать по-настоящему")
    args = parser.parse_args()

    if args.demo or not args.folder:
        folder = Path(tempfile.mkdtemp(prefix="kroha-"))
        for name in ("Отчёт за Май.PDF", "фото 1.JPG", "фото 2.JPG"):
            (folder / name).write_text("demo", encoding="utf-8")
        print("демо-папка: %s" % folder)

    moves = plan(folder, args.mask, args.prefix)
    if not moves:
        print("нечего переименовывать: под маску «%s» ничего не подошло" % args.mask)
        return
    for source, target in moves:
        print("%s → %s" % (source.name, target.name))
    if args.apply or __APPLY_BY_DEFAULT__:
        print("\\nпереименовано: %d" % len(apply(moves)))
    else:
        print("\\nэто была примерка. Повтори с --apply, чтобы переименовать.")


if __name__ == "__main__":
    main()
'''

_SERVER = '''#!/usr/bin/env python3
"""__TITLE__

Маленький HTTP-сервер на stdlib: отдаёт JSON по маршрутам.
Собрано агентом «Кроха». Запуск:

    python __FILE__ --demo        # показать маршруты и выйти
    python __FILE__ --port 8000   # поднять сервер
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROUTES = {
    "/": {"service": "__TITLE__", "routes": ["/health", "/echo?text=привет"]},
    "/health": {"ok": True},
}


class Handler(BaseHTTPRequestHandler):
    def _send(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path, _, query = self.path.partition("?")
        if path == "/echo":
            text = query.split("text=")[-1] if "text=" in query else ""
            return self._send({"echo": text})
        payload = ROUTES.get(path)
        if payload is None:
            return self._send({"error": "нет такого маршрута", "path": path}, 404)
        return self._send(payload)

    def log_message(self, fmt, *args):
        print("%s %s" % (self.address_string(), fmt % args))


def main():
    parser = argparse.ArgumentParser(description="__TITLE__")
    parser.add_argument("--demo", action="store_true", help="показать маршруты и выйти")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.demo:
        print("маршруты:")
        for path, payload in ROUTES.items():
            print("  %-10s %s" % (path, json.dumps(payload, ensure_ascii=False)))
        print("\\nзапуск: python __FILE__ --port %d" % args.port)
        return

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print("слушаю http://127.0.0.1:%d — Ctrl+C чтобы остановить" % args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\\nостановлен")


if __name__ == "__main__":
    main()
'''

_CLASS = '''#!/usr/bin/env python3
"""__TITLE__

Заготовка класса: данные, проверка и понятный демо-вывод.
Собрано агентом «Кроха». Запуск:

    python __FILE__ --demo
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field


@dataclass
class Item:
    """Одна запись: имя, количество и цена. Считает сумму сама."""

    name: str
    count: int = 1
    price: float = 0.0
    tags: list[str] = field(default_factory=list)

    def __post_init__(self):
        if self.count < 0:
            raise ValueError("количество не может быть отрицательным: %r" % self.count)
        self.name = self.name.strip()
        if not self.name:
            raise ValueError("имя не может быть пустым")

    @property
    def total(self):
        return round(self.count * self.price, 2)

    def with_count(self, count):
        return Item(self.name, count, self.price, list(self.tags))

    def as_dict(self):
        return {"name": self.name, "count": self.count, "price": self.price,
                "total": self.total, "tags": self.tags}


class Basket:
    """Набор записей с итогом и поиском по имени."""

    def __init__(self, items=None):
        self.items = list(items or [])

    def add(self, item):
        self.items.append(item)
        return self

    def find(self, needle):
        needle = needle.lower()
        return [item for item in self.items if needle in item.name.lower()]

    @property
    def total(self):
        return round(sum(item.total for item in self.items), 2)

    def report(self):
        lines = ["%-14s %5s %9s %9s" % ("название", "шт", "цена", "сумма")]
        for item in self.items:
            lines.append("%-14s %5d %9.2f %9.2f" % (item.name, item.count, item.price, item.total))
        lines.append("%-14s %5s %9s %9.2f" % ("итого", "", "", self.total))
        return "\\n".join(lines)


def demo():
    basket = Basket([Item("кофе", 2, 320.0, ["напиток"]), Item("чай", 1, 180.5)])
    basket.add(Item("печенье", 3, 90.0))
    print(basket.report())
    print("\\nпоиск «кофе»: %s" % [item.as_dict() for item in basket.find("кофе")])


def main():
    parser = argparse.ArgumentParser(description="__TITLE__")
    parser.add_argument("--demo", action="store_true", help="показать пример работы")
    args = parser.parse_args()
    if args.demo or True:
        demo()


if __name__ == "__main__":
    main()
'''

_CLI = '''#!/usr/bin/env python3
"""__TITLE__

Каркас консольной программы: аргументы, чтение, обработка, вывод, сохранение.
Собрано агентом «Кроха». Запуск:

    python __FILE__ --demo
    python __FILE__ data.txt --out result.txt
"""

from __future__ import annotations

import argparse

DEMO = """первая строка
вторая строка
третья строка"""


def read(path):
    if not path:
        return DEMO
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def process(text):
    """Что делаем с текстом — замените тело на свою задачу."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "строк: %d\\nсредняя длина: %.1f симв.\\n\\n%s" % (
        len(lines),
        sum(len(line) for line in lines) / len(lines) if lines else 0,
        "\\n".join("%2d. %s" % (i, line) for i, line in enumerate(lines, 1)),
    )


def main():
    parser = argparse.ArgumentParser(description="__TITLE__")
    parser.add_argument("path", nargs="?", help="входной файл; без него — пример")
    parser.add_argument("--demo", action="store_true", help="взять встроенные данные")
    parser.add_argument("--out", help="куда сохранить результат")
    args = parser.parse_args()

    result = process(read(None if args.demo else args.path))
    print(result)
    out = args.out or __DEFAULT_OUT__
    if out:
        with open(out, "w", encoding="utf-8") as fh:
            fh.write(result + "\\n")
        print("\\nСохранено: " + out)


if __name__ == "__main__":
    main()
'''

_JS = '''#!/usr/bin/env node
/** __TITLE__
 *
 * Подсчёт слов на чистом Node.js, без зависимостей.
 * Собрано агентом «Кроха». Запуск:
 *
 *   node __FILE__ --demo
 *   node __FILE__ article.txt --top 15
 */

const fs = require('fs');

const DEMO = 'Кроха читает тексты и хранит смысл в шестнадцати байтах. ' +
  'Кроха не зовёт чужих моделей.';

function read(path) {
  if (!path) return DEMO;
  return fs.readFileSync(path, 'utf8');
}

function analyse(text, top) {
  const words = (text.toLowerCase().match(/[0-9a-zа-яё]+/gi) || []);
  const counts = new Map();
  for (const word of words) {
    if (word.length < 4) continue;
    counts.set(word, (counts.get(word) || 0) + 1);
  }
  const ranked = [...counts.entries()].sort((a, b) => b[1] - a[1]).slice(0, top);
  const lines = [
    'символов: ' + text.length,
    'слов: ' + words.length,
    'уникальных: ' + counts.size,
    '',
    'чаще всего:',
  ];
  for (const [word, hits] of ranked) lines.push('  ' + word.padEnd(20) + hits);
  return lines.join('\\n');
}

function main() {
  const args = process.argv.slice(2);
  const demo = args.includes('--demo');
  const topIndex = args.indexOf('--top');
  const top = topIndex >= 0 ? Number(args[topIndex + 1]) || 10 : 10;
  const path = args.find((a) => !a.startsWith('--') && !/^\\d+$/.test(a));
  console.log(analyse(read(demo ? null : path), top));
}

main();
'''


# --------------------------------------------------------------- описание

_NEVER = re.compile(r"(?!x)x")


@dataclass
class Kind:
    name: str
    title: str
    lang: str
    pattern: re.Pattern
    source: str
    filename: str
    strong: re.Pattern = _NEVER  # явный признак темы весит больше случайного слова


KINDS: dict[str, Kind] = {
    "csv_report": Kind(
        "csv_report", "Отчёт по таблице", "py",
        re.compile(r"(csv|таблиц|отчёт|отчет|эксель|xlsx|столбц|группир|сводк)", re.I),
        _CSV, "report.py", re.compile(r"(csv|таблиц|сводк)", re.I),
    ),
    "text_stats": Kind(
        "text_stats", "Статистика текста", "py",
        re.compile(r"(текст|слов|частот|статистик|анализ|абзац|символ)", re.I),
        _TEXT, "text_stats.py", re.compile(r"(частот|статистик|слов)", re.I),
    ),
    "json_filter": Kind(
        "json_filter", "Фильтр JSON", "py",
        re.compile(r"(json|запис|фильтр|\bпол[ея]\b|api ответ|список объект)", re.I),
        _JSON, "json_filter.py", re.compile(r"(json)", re.I),
    ),
    "web_text": Kind(
        "web_text", "Текст со страницы", "py",
        re.compile(r"(ссылк|сайт|страниц|парс|скачат|интернет|url|html|забрать)", re.I),
        _WEB, "page_text.py", re.compile(r"(ссылк|url|https?://|страниц|парс)", re.I),
    ),
    "file_cleanup": Kind(
        "file_cleanup", "Порядок в файлах", "py",
        re.compile(r"(файл|папк|переимен|сортир|удал|архив|директор|загрузк)", re.I),
        _FILES, "files.py", re.compile(r"(папк|переимен|файл)", re.I),
    ),
    "api_server": Kind(
        "api_server", "HTTP-сервер", "py",
        re.compile(r"(сервер|api|http|маршрут|бэкенд|backend|rest|эндпоинт|endpoint)", re.I),
        _SERVER, "server.py", re.compile(r"(сервер|api|http)", re.I),
    ),
    "class_scaffold": Kind(
        "class_scaffold", "Класс с данными", "py",
        re.compile(r"(класс|class|объект|dataclass|структур|модель данн|сущност)", re.I),
        _CLASS, "models.py", re.compile(r"(класс|dataclass)", re.I),
    ),
    "js_tool": Kind(
        "js_tool", "Скрипт на JavaScript", "js",
        re.compile(r"(\bjs\b|javascript|нод[аеу]?\b|\bnode\b|браузер)", re.I),
        _JS, "tool.js", re.compile(r"(\bjs\b|javascript|\bnode\b)", re.I),
    ),
    "cli_tool": Kind(
        "cli_tool", "Консольная программа", "py",
        re.compile(r"(консол|команд|cli|скрипт|программ|утилит|обработ)", re.I),
        _CLI, "main.py", re.compile(r"(скрипт|программ|консол)", re.I),
    ),
}

_TITLES = {
    "csv_report": "Отчёт по таблице",
    "text_stats": "Статистика текста",
    "json_filter": "Фильтр JSON",
    "web_text": "Текст со страницы",
    "file_cleanup": "Порядок в файлах",
    "api_server": "HTTP-сервер",
    "class_scaffold": "Класс с данными",
    "js_tool": "Скрипт на JavaScript",
    "cli_tool": "Консольная программа",
}

_MOD_SAVE = re.compile(r"(сохран|запис\w* в файл|в файл|отчёт в файл|report)", re.I)
_MOD_TEST = re.compile(r"(тест|проверк|assert|самопроверк)", re.I)
_MOD_JS = re.compile(r"(на js|javascript|на ноде|node)", re.I)


@dataclass
class CodeResult:
    kind: str
    path: Path
    source: str
    ran: bool = False
    output: str = ""
    error: str = ""
    tried: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.path.name


@dataclass
class CodeProject:
    root: Path
    slug: str
    spec: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.dir = self.root / self.slug
        self.dir.mkdir(parents=True, exist_ok=True)
        self.spec_path = self.dir / "spec.json"
        if not self.spec and self.spec_path.exists():
            try:
                self.spec = json.loads(self.spec_path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                self.spec = {}

    @property
    def is_new(self) -> bool:
        return not self.spec_path.exists()

    def save(self) -> None:
        self.spec_path.write_text(json.dumps(self.spec, ensure_ascii=False, indent=2), encoding="utf-8")

    def log(self, feedback: str, applied: list[str]) -> None:
        with (self.dir / "history.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"feedback": feedback, "applied": applied}, ensure_ascii=False) + "\n")


def pick(task: str, lang: str | None = None, experience=None) -> list[str]:
    """Шаблоны по убыванию уместности; при равенстве — по прошлым удачам."""
    scored: list[tuple[int, str]] = []
    for name, kind in KINDS.items():
        if lang and kind.lang != lang:
            continue
        hits = len(kind.pattern.findall(task)) + 2 * len(kind.strong.findall(task))
        if name == "js_tool" and not re.search(r"(\bjs\b|javascript|\bnode\b|нод)", task, re.I):
            hits = 0
        if hits:
            scored.append((hits, name))
    scored.sort(key=lambda pair: -pair[0])
    ordered = [name for _, name in scored]
    if not ordered and lang == "js":
        ordered = ["js_tool"]
    for name in ("cli_tool", "text_stats"):
        if name not in ordered and KINDS[name].lang == (lang or "py"):
            ordered.append(name)
    if experience is not None:
        best = scored[0][0] if scored else 0
        head = [name for hits, name in scored if hits == best]
        tail = [name for name in ordered if name not in head]
        ordered = experience.order(head) + tail
    return ordered


def _fill(template: str, spec: dict) -> str:
    mods = spec.get("mods") or []
    task = (spec.get("task") or "").strip()
    if task:
        template = template.replace('"""__TITLE__\n', '"""__TITLE__\n\nЗадача: ' + task + '\n', 1)
    source = (
        template.replace("__TITLE__", spec.get("title") or "Программа")
        .replace("__FILE__", spec.get("filename") or "main.py")
        .replace("__DEFAULT_OUT__", '"report.txt"' if "save" in mods else "None")
        .replace("__APPLY_BY_DEFAULT__", "True" if "apply" in mods else "False")
    )
    if "test" in mods:
        marker = 'if __name__ == "__main__":'
        source = source.replace(marker, _TESTS + "\n\n" + marker, 1) if marker in source else source + _TESTS
    return source


_TESTS = """

# --- самопроверка: python <файл> --test -------------------------------------
def _self_test():
    import contextlib
    import io
    import sys as _sys

    saved = _sys.argv
    _sys.argv = [saved[0], "--demo"]
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            main()
    finally:
        _sys.argv = saved
    assert buffer.getvalue().strip(), "программа ничего не вывела"
    print("самопроверка пройдена: %d строк вывода" % len(buffer.getvalue().splitlines()))


if "--test" in __import__("sys").argv:
    _self_test()
    raise SystemExit(0)
"""


def verify(path: Path, lang: str = "py") -> tuple[bool, str, str]:
    """Синтаксис — всегда; настоящий запуск — везде, кроме браузера."""
    source = path.read_text(encoding="utf-8")
    if lang == "py":
        try:
            compile(source, str(path), "exec")
        except SyntaxError as exc:
            return False, "", f"синтаксис: {exc.msg} (строка {exc.lineno})"
    if _BROWSER:
        return True, "", "в браузере запуска нет — проверил синтаксис"

    import subprocess

    runs = ["--demo"] + (["--test"] if "_self_test" in source else [])
    output = ""
    for flag in runs:
        command = ["node", str(path), flag] if lang == "js" else [sys.executable, str(path), flag]
        try:
            done = subprocess.run(
                command, cwd=path.parent, capture_output=True, text=True, timeout=RUN_TIMEOUT
            )
        except FileNotFoundError:
            return True, output, "node не найден — проверил только текст"
        except subprocess.TimeoutExpired:
            return False, output, f"программа не ответила за {RUN_TIMEOUT} с"
        output = (done.stdout or "").strip()
        if done.returncode != 0:
            error = (done.stderr or "").strip().splitlines()
            return False, output, f"{flag}: " + (error[-1] if error else f"код {done.returncode}")
        if not output:
            return False, "", f"{flag}: программа ничего не вывела"
    return True, output, ""


def build(agent, task: str, lang: str | None = None, mods: list[str] | None = None) -> CodeResult:
    task = (task or "").strip(" .")
    mods = list(mods or [])
    if _MOD_SAVE.search(task):
        mods.append("save")
    if _MOD_TEST.search(task):
        mods.append("test")
    if _MOD_JS.search(task) or lang == "js":
        lang = "js"
        mods.append("js")

    slug = "kod-" + slugify(task or "programma")
    project = CodeProject(agent.projects, slug)
    candidates = pick(task, lang=lang, experience=getattr(agent, "experience", None))
    tried: list[str] = []
    result: CodeResult | None = None

    for kind_name in candidates[:MAX_TRIES]:
        kind = KINDS[kind_name]
        spec = {
            "task": task,
            "kind": kind_name,
            "lang": kind.lang,
            "title": _TITLES[kind_name],
            "filename": kind.filename,
            "mods": sorted(set(mods)),
        }
        source = _fill(kind.source, spec)
        path = project.dir / kind.filename
        path.write_text(source, encoding="utf-8")
        ok, output, error = verify(path, kind.lang)
        tried.append(f"{kind_name}{'' if ok else ' — ' + error}")
        if getattr(agent, "experience", None) is not None:
            agent.experience.note_attempt(kind_name, ok)
        if ok:
            result = CodeResult(kind_name, path, source, bool(output.strip()), output, error, tried)
            break
    if result is None:
        result = CodeResult(
            KINDS[candidates[0]].name if candidates else "cli_tool",
            project.dir / KINDS[candidates[0]].filename if candidates else project.dir / "main.py",
            "", False, "", tried[-1].split(" — ")[-1] if tried else "шаблоны не подошли", tried,
        )
    project.spec = {
        "task": task,
        "kind": result.kind,
        "lang": KINDS[result.kind].lang,
        "title": _TITLES[result.kind],
        "filename": result.path.name,
        "mods": sorted(set(mods)),
    }
    project.save()
    agent.set_current_code(project.slug)
    return result


def revise(agent, feedback: str) -> tuple[CodeResult | None, list[str]]:
    slug = agent.current_code()
    if not slug:
        return None, []
    project = CodeProject(agent.projects, slug)
    if not project.spec:
        return None, []
    mods = list(project.spec.get("mods") or [])
    applied: list[str] = []
    if _MOD_SAVE.search(feedback) and "save" not in mods:
        mods.append("save")
        applied.append("результат сохраняется в файл")
    if _MOD_TEST.search(feedback) and "test" not in mods:
        mods.append("test")
        applied.append("добавлена самопроверка (--test)")
    if _MOD_JS.search(feedback) and project.spec.get("lang") != "js":
        project.spec["lang"] = "js"
        applied.append("переписал на JavaScript")
    if not applied:
        return None, []
    project.spec["mods"] = sorted(set(mods))
    result = build(agent, project.spec.get("task", ""), lang=project.spec.get("lang"), mods=mods)
    project.log(feedback, applied)
    return result, applied


def preview(source: str, limit: int = 28) -> str:
    lines = source.splitlines()
    head = lines[:limit]
    tail = "" if len(lines) <= limit else f"\n… ещё {len(lines) - limit} строк"
    return "\n".join(head) + tail
