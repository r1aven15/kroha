"""Сборка и правка сайта: агент, который делает, а не только рассказывает.

Проект живёт в `home/projects/<slug>/`: `index.html`, `prefs.json` (что уже
попросили изменить) и `history.jsonl` (каждое замечание и что из него вышло).
Правки не теряются: следующий рендер начинается с сохранённых предпочтений.
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

COLORS = {
    "красн": "#e5484d",
    "син": "#3b82f6",
    "зелён": "#22c55e",
    "зелен": "#22c55e",
    "оранж": "#f97316",
    "фиолет": "#a855f7",
    "жёлт": "#eab308",
    "желт": "#eab308",
    "розов": "#ec4899",
    "бирюз": "#06b6d4",
    "сер": "#94a3b8",
    "чёрн": "#111827",
    "черн": "#111827",
    "бел": "#f8fafc",
}

_TRANSLIT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e", "ж": "zh",
    "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o",
    "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f", "х": "h", "ц": "c",
    "ч": "ch", "ш": "sh", "щ": "sch", "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu",
    "я": "ya", " ": "-",
}


def _rgb(hexv: str) -> tuple[int, int, int]:
    h = hexv.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _short_source(source: str) -> str:
    """В подвале страницы — «data/06_landing.txt», а не «/home/pyodide/data/06_landing.txt»."""
    parts = [part for part in source.replace("\\", "/").split("/") if part]
    if "data" in parts:
        return "/".join(parts[parts.index("data"):])[:80]
    return "/".join(parts[-2:])[:80]


def _lum(hexv: str) -> float:
    r, g, b = _rgb(hexv)
    return (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255


def _mix(base: str, other: str, t: float) -> str:
    br, bg_, bb = _rgb(base)
    orr, og, ob = _rgb(other)
    return "#%02x%02x%02x" % (
        round(br + (orr - br) * t),
        round(bg_ + (og - bg_) * t),
        round(bb + (ob - bb) * t),
    )


def slugify(text: str) -> str:
    text = text.lower().strip()
    out = "".join(_TRANSLIT.get(ch, ch) for ch in text)
    out = re.sub(r"[^a-z0-9-]+", "-", out).strip("-")
    return out[:40] or "site"


@dataclass
class SiteProject:
    root: Path
    slug: str
    prefs: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.dir = self.root / self.slug
        self.dir.mkdir(parents=True, exist_ok=True)
        self.index = self.dir / "index.html"
        self.is_new = not (self.dir / "prefs.json").exists()
        if not self.prefs and not self.is_new:
            self.prefs = json.loads((self.dir / "prefs.json").read_text(encoding="utf-8"))
        self.prefs.setdefault("theme", "dark")
        self.prefs.setdefault("accent", "#22c55e")
        self.prefs.setdefault("scale", 1.0)
        self.prefs.setdefault("title", "Моя страница")
        self.prefs.setdefault("lead", "")
        self.prefs.setdefault("steps", [])
        self.prefs.setdefault("sections", [])
        self.prefs.setdefault("source", "")

    # ------------------------------------------------------------------ правки
    def apply(self, changes: dict) -> list[str]:
        applied: list[str] = []
        if "accent" in changes:
            self.prefs["accent"] = changes["accent"]
            applied.append(f"акцентный цвет {changes['accent']}")
        if "button" in changes:
            self.prefs["button"] = changes["button"]
            applied.append(f"кнопка {changes['button']}")
        if "bg" in changes:
            self.prefs["bg"] = changes["bg"]
            applied.append(f"фон {changes['bg']}")
        if "text" in changes:
            self.prefs["text"] = changes["text"]
            applied.append(f"цвет текста {changes['text']}")
        if "theme" in changes:
            self.prefs["theme"] = changes["theme"]
            self.prefs.pop("bg", None)  # тема важнее разового «сделай фон …»
            self.prefs.pop("text", None)
            applied.append("тёмная тема" if changes["theme"] == "dark" else "светлая тема")
        if "scale" in changes:
            step = 1.15 if changes["scale"] > 0 else 1 / 1.15
            self.prefs["scale"] = round(min(2.0, max(0.7, self.prefs["scale"] * step)), 3)
            applied.append(f"масштаб текста ×{self.prefs['scale']}")
        if "title" in changes:
            self.prefs["title"] = changes["title"]
            applied.append(f"заголовок «{changes['title']}»")
        if "lead" in changes:
            self.prefs["lead"] = changes["lead"]
            applied.append("подзаголовок обновлён")
        if "add_section" in changes:
            self.prefs["sections"].append({"title": changes["add_section"], "body": ""})
            applied.append(f"добавлен раздел «{changes['add_section']}»")
        if "remove_section" in changes:
            needle = changes["remove_section"].lower()
            before = len(self.prefs["sections"])
            self.prefs["sections"] = [
                s for s in self.prefs["sections"] if needle not in s["title"].lower()
            ]
            if len(self.prefs["sections"]) < before:
                applied.append(f"убран раздел «{changes['remove_section']}»")
        return applied

    def log(self, feedback: str, applied: list[str]) -> None:
        with (self.dir / "history.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps({"feedback": feedback, "applied": applied}, ensure_ascii=False) + "\n"
            )

    # ------------------------------------------------------------------ рендер
    def render(self) -> str:
        p = self.prefs
        dark = p["theme"] == "dark"
        bg = p.get("bg") or ("#0b0f14" if dark else "#f7f8fa")
        light_bg = _lum(bg) > 0.55
        card = "#ffffff" if light_bg else _mix(bg, "#ffffff", 0.06)
        border = "#e2e8f0" if light_bg else _mix(bg, "#ffffff", 0.16)
        fg = p.get("text") or ("#0f172a" if light_bg else "#e8eef7")
        muted = "#52606d" if light_bg else "#93a3b8"
        accent = p["accent"]
        button = p.get("button", accent)
        button_fg = "#0b0f14" if _lum(button) > 0.55 else "#ffffff"
        scale = float(p["scale"])
        title = html.escape(p["title"])
        lead = html.escape(
            p["lead"] or f"Страница «{p['title']}», собранная агентом по материалу из своей памяти."
        )
        source = p.get("source") or ""
        source_note = f" по материалу <code>{html.escape(_short_source(source))}</code>" if source else ""

        steps = p.get("steps") or []
        cards = "\n".join(
            f'<article class="card"><span class="num">{i}</span><p>{html.escape(step)}</p></article>'
            for i, step in enumerate(steps, 1)
        )
        steps_block = (
            f'<section id="steps"><h2>Как это делается</h2><div class="grid">{cards}</div></section>'
            if cards
            else ""
        )
        extra = "\n".join(
            f'<section class="block"><h2>{html.escape(s["title"])}</h2>'
            f'<p>{html.escape(s.get("body") or "Раздел добавлен по вашей просьбе — текст можно дописать.")}</p></section>'
            for s in p["sections"]
        )

        return f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>
:root{{--bg:{bg};--fg:{fg};--card:{card};--line:{border};--muted:{muted};
--acc:{accent};--btn:{button};--btn-fg:{button_fg}}}
*{{box-sizing:border-box}}
html{{scroll-behavior:smooth}}
body{{margin:0;background:var(--bg);color:var(--fg);
font:calc(17px * {scale})/1.65 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}}
.hero{{padding:clamp(56px,8vw,104px) 24px clamp(28px,4vw,48px);text-align:center;background:
radial-gradient(760px 300px at 50% -20%,color-mix(in srgb,var(--acc) 26%,transparent),transparent 72%)}}
h1{{font-size:clamp(30px,5vw,56px);line-height:1.06;margin:0 0 14px;letter-spacing:-.025em}}
.lead{{color:var(--muted);max-width:600px;margin:0 auto 26px;font-size:.98em}}
.btn{{display:inline-block;background:var(--btn);color:var(--btn-fg);font-weight:650;text-decoration:none;
padding:13px 26px;border-radius:12px;min-height:44px}}
main{{max-width:980px;margin:0 auto;padding:0 24px 64px}}
h2{{font-size:clamp(20px,2.4vw,28px);margin:36px 0 16px;letter-spacing:-.01em}}
.grid{{display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));align-items:start}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:18px}}
.card .num{{display:inline-flex;width:26px;height:26px;align-items:center;justify-content:center;
border-radius:8px;background:color-mix(in srgb,var(--acc) 20%,transparent);color:var(--acc);
font-weight:700;font-size:13px;margin-bottom:8px}}
.card p{{margin:0;opacity:.95}}
.block{{margin-top:34px}}
.block p{{color:var(--muted);margin:0}}
footer{{border-top:1px solid var(--line);color:var(--muted);font-size:13px;text-align:center;padding:22px}}
code{{font-family:ui-monospace,Menlo,monospace;font-size:12px}}
</style></head>
<body>
<header class="hero"><h1>{title}</h1><p class="lead">{lead}</p>
<a class="btn" href="#steps">Смотреть</a></header>
<main>{steps_block}{extra}</main>
<footer>Собрано агентом «Кроха»{source_note}</footer>
</body></html>"""

    def save(self) -> Path:
        self.index.write_text(self.render(), encoding="utf-8")
        (self.dir / "prefs.json").write_text(
            json.dumps(self.prefs, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return self.index


def parse_feedback(text: str) -> dict:
    """Разобрать замечание: «сделай кнопку красной», «добавь раздел Отзывы»."""
    low = text.lower().replace("ё", "е")
    changes: dict = {}
    color = next((hexv for key, hexv in COLORS.items() if key in low), None)
    if color:
        if "фон" in low:
            changes["bg"] = color
        elif "кнопк" in low:
            changes["button"] = color
        elif "текст" in low:
            changes["text"] = color
        else:
            changes["accent"] = color
    if re.search(r"темн", low):
        changes["theme"] = "dark"
    elif re.search(r"светл", low):
        changes["theme"] = "light"
    if re.search(r"(крупнее|побольше|больше|увелич)", low):
        changes["scale"] = 1
    if re.search(r"(мельче|поменьше|меньше|уменьш)", low):
        changes["scale"] = -1

    match = re.search(r"заголов\w*\s*[«\"'](.+?)[»\"']", text) or re.search(
        r"(?:назови|название)\s+(?:сайт\s+)?[«\"']?(.+)$", text, re.I
    )
    if match:
        changes["title"] = match.group(1).strip(" .")

    match = re.search(r"добав\w*\s+раздел\s*[«\"']?(.+?)[»\"']?$", text, re.I)
    if match:
        changes["add_section"] = match.group(1).strip(" .")
    match = re.search(r"(?:убер\w*|удал\w*)\s+раздел\s*[«\"']?(.+?)[»\"']?$", text, re.I)
    if match:
        changes["remove_section"] = match.group(1).strip(" .")

    return changes
