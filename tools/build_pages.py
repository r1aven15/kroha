"""Собрать статическую версию агента для GitHub Pages.

Кладёт в docs/ исходники пакета, корпус и страницу-приложение. Страница грузит
Pyodide, импортирует kroha прямо в браузере и работает без сервера.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"


def main() -> None:
    if DOCS.exists():
        shutil.rmtree(DOCS)
    (DOCS / "kroha").mkdir(parents=True)
    (DOCS / "data").mkdir(parents=True)

    files: list[str] = []
    for path in sorted((ROOT / "kroha").glob("*.py")):
        shutil.copy2(path, DOCS / "kroha" / path.name)
        files.append(f"kroha/{path.name}")
    for path in sorted((ROOT / "data").glob("*.txt")):
        shutil.copy2(path, DOCS / "data" / path.name)
        files.append(f"data/{path.name}")

    shutil.copy2(ROOT / "web" / "app.html", DOCS / "index.html")
    (DOCS / "manifest.json").write_text(json.dumps(files, ensure_ascii=False, indent=2), encoding="utf-8")
    (DOCS / ".nojekyll").write_text("", encoding="utf-8")
    print(f"docs/: {len(files)} файлов + index.html")


if __name__ == "__main__":
    main()
