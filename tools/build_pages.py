"""Собрать устанавливаемое приложение (PWA) для GitHub Pages.

Кладёт в docs/ исходники пакета, корпус, страницу-приложение, манифест,
service worker, иконки и version.json. Страница грузит Pyodide, импортирует
kroha прямо в браузере и работает без сервера; на Android ставится на главный
экран как обычное приложение.
"""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"

SW_JS = """const CACHE = 'kroha-v1';
const SHELL = ['./', 'index.html', 'manifest.webmanifest', 'icon-192.png', 'icon-512.png'];

self.addEventListener('install', e => {
  self.skipWaiting();
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(SHELL).catch(() => {})));
});

self.addEventListener('activate', e => {
  e.waitUntil(
    caches.keys().then(keys => Promise.all(keys.filter(k => k !== CACHE).map(k => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', e => {
  const url = new URL(e.request.url);
  if (e.request.method !== 'GET' || url.origin !== location.origin) return;
  // страница всегда с сети: иначе «Обновить» покажет старую версию из кеша
  if (e.request.mode === 'navigate') {
    e.respondWith(fetch(e.request).then(res => {
      const copy = res.clone();
      caches.open(CACHE).then(c => c.put('index.html', copy)).catch(() => {});
      return res;
    }).catch(() => caches.match('index.html')));
    return;
  }
  // код, корпус и версию всегда тянем из сети: «Обновить» должно обновлять
  if (/\\.(py|txt)$/.test(url.pathname) || /(version|manifest)\\.json$/.test(url.pathname)) return;
  e.respondWith(
    caches.match(e.request).then(hit => hit || fetch(e.request).then(res => {
      const copy = res.clone();
      caches.open(CACHE).then(c => c.put(e.request, copy)).catch(() => {});
      return res;
    }).catch(() => caches.match('index.html')))
  );
});
"""

MANIFEST = {
    "name": "Кроха — свой ИИ-агент",
    "short_name": "Кроха",
    "description": "Крошечный агент с памятью 16 байт на документ: читает материалы и собирает сайты.",
    "start_url": "./",
    "scope": "./",
    "display": "standalone",
    "orientation": "portrait",
    "background_color": "#0b0f14",
    "theme_color": "#0b0f14",
    "lang": "ru",
    "icons": [
        {"src": "icon-192.png", "sizes": "192x192", "type": "image/png", "purpose": "any maskable"},
        {"src": "icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"},
    ],
}


def _png(size: int, path: Path) -> None:
    """Тёмный скруглённый квадрат с зелёным кольцом — иконка приложения."""
    bg = (11, 15, 20, 255)
    ring = (52, 211, 153, 255)
    clear = (0, 0, 0, 0)
    radius = size * 0.22
    cx = cy = size / 2
    outer = size * 0.33
    inner = size * 0.13
    rows = []
    for y in range(size):
        row = bytearray([0])
        for x in range(size):
            px, py = x + 0.5, y + 0.5
            # скругление: расстояние до ближайшего угла квадрата
            dx = max(radius - px, px - (size - radius), 0)
            dy = max(radius - py, py - (size - radius), 0)
            outside = (dx * dx + dy * dy) ** 0.5 > radius
            if outside:
                row += bytes(clear)
                continue
            dist = ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5
            row += bytes(ring if inner < dist <= outer else bg)
        rows.append(bytes(row))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(b"".join(rows), 9))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def _commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return ""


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
    (DOCS / "manifest.webmanifest").write_text(json.dumps(MANIFEST, ensure_ascii=False, indent=2), encoding="utf-8")
    (DOCS / "sw.js").write_text(SW_JS, encoding="utf-8")
    (DOCS / ".nojekyll").write_text("", encoding="utf-8")
    _png(192, DOCS / "icon-192.png")
    _png(512, DOCS / "icon-512.png")

    apk = ROOT / "build" / "kroha.apk"
    if apk.exists():
        shutil.copy2(apk, DOCS / "kroha.apk")

    version = {"ts": str(int(time.time())), "commit": _commit(), "built": time.strftime("%Y-%m-%d %H:%M")}
    (DOCS / "version.json").write_text(json.dumps(version, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"docs/: {len(files)} исходников, сборка {version['built']} ({version['commit']})")


if __name__ == "__main__":
    main()
