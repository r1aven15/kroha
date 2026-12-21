"""Веб-чат с агентом: python -m kroha.server (порт 12000 по умолчанию)."""

from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .agent import Agent

LOCK = threading.Lock()
AGENT: Agent | None = None

PAGE = """<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Кроха — свой агент на устройстве</title>
<style>
:root{--bg:#0d1117;--fg:#e6edf3;--dim:#8b949e;--acc:#7ee787;--card:#161b22;--line:#30363d;--me:#1f6feb}
*{box-sizing:border-box}
html,body{height:100%}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.6 ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif;display:flex;flex-direction:column}
header{padding:18px 20px 10px;max-width:780px;width:100%;margin:0 auto}
h1{font-size:24px;margin:0 0 2px}
p.sub{color:var(--dim);margin:0;font-size:13px}
#log{flex:1;overflow-y:auto;padding:10px 20px 20px;max-width:780px;width:100%;margin:0 auto}
.msg{display:flex;margin:10px 0}
.msg .bubble{max-width:86%;padding:11px 15px;border-radius:14px;white-space:pre-wrap;word-break:break-word}
.me{justify-content:flex-end}
.me .bubble{background:var(--me);color:#fff;border-bottom-right-radius:4px}
.bot .bubble{background:var(--card);border:1px solid var(--line);border-bottom-left-radius:4px}
.meta{color:var(--dim);font-size:12px;margin-top:8px}
.steps{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11px;color:var(--dim);margin-top:6px}
.tag{display:inline-block;border:1px solid var(--line);border-radius:999px;padding:1px 9px;margin:4px 5px 0 0;font-size:11px;color:var(--dim)}
.sketch{font-family:ui-monospace,Menlo,monospace;font-size:11px;color:var(--acc);margin-top:6px;word-break:break-word}
form{position:sticky;bottom:0;background:var(--bg);border-top:1px solid var(--line);padding:12px 20px;width:100%}
.bar{display:flex;gap:10px;max-width:780px;margin:0 auto}
input{flex:1;background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:10px;padding:12px 14px;font:inherit;outline:none}
input:focus{border-color:var(--acc)}
button{background:var(--acc);color:#06210c;font-weight:600;border:none;border-radius:10px;padding:12px 18px;font:inherit;cursor:pointer}
button:disabled{opacity:.5;cursor:default}
.hint{color:var(--dim);font-size:12px;margin:8px auto 0;max-width:780px}
</style></head><body>
<header>
  <h1>Кроха</h1>
  <p class="sub">Свой агент: диалог, навыки и память по 16 байт на документ. Никаких чужих моделей.</p>
</header>
<div id="log"></div>
<form id="f"><div class="bar">
  <input id="q" placeholder="привет · что ты умеешь · сколько будет 17% от 300" autocomplete="off" autofocus>
  <button id="go">Отправить</button>
</div><div class="hint" id="stats"></div></form>
<script>
const log=document.getElementById('log'), q=document.getElementById('q'), go=document.getElementById('go');
function add(cls, html){
  const row=document.createElement('div'); row.className='msg '+cls;
  const b=document.createElement('div'); b.className='bubble'; b.innerHTML=html;
  row.appendChild(b); log.appendChild(row); log.scrollTop=log.scrollHeight; return b;
}
const esc=s=>s.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
// «/site/slug/» в ответе — это ссылка на собранный сайт, а не просто текст
const link=s=>esc(s).replace(/(\/site\/[\w-]+\/?)/g,'<a href="$1" target="_blank" rel="noopener">$1</a>');
async function send(text){
  add('me', esc(text));
  go.disabled=true;
  try{
    const r=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({message:text})});
    const d=await r.json();
    const tags=(d.sources||[]).map(s=>`<span class="tag">${esc(s.replace(/^https?:\\/\\//,'').slice(0,42))}</span>`).join('');
    const sketch=(d.docs&&d.docs[0])?`<div class="sketch">код расшифрован как: ${esc(d.docs[0].sketch)}</div>`:'';
    add('bot', `${link(d.answer)}<div class="meta">${d.intent} · ${d.latency_ms} мс${d.used_internet?' · текст из сети':''}</div>`
      + (tags?`<div>${tags}</div>`:'') + sketch
      + `<div class="steps">шаги: ${esc((d.trace||[]).join(' → '))}</div>`);
  }catch(e){ add('bot','Ошибка: '+esc(String(e))); }
  go.disabled=false; q.focus();
}
document.getElementById('f').onsubmit=e=>{
  e.preventDefault(); const t=q.value.trim(); if(!t) return; q.value=''; send(t);
};
fetch('/api/stats').then(r=>r.json()).then(s=>{
  document.getElementById('stats').textContent =
    `документов ${s.docs} · индекс ${(s.index_bytes/1024).toFixed(1)} КБ (${s.bytes_per_doc_index} Б/док) · всего ${s.total_kb} КБ`;
});
add('bot','Привет! Я Кроха. Скажи «что ты умеешь» или просто задай вопрос по тому, что я прочитал.');
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_site(self, path: str) -> None:
        parts = [p for p in path.split("/") if p]
        if len(parts) < 2:
            self._send(404, b"not found", "text/plain")
            return
        slug = parts[1]
        name = parts[2] if len(parts) > 2 else "index.html"
        file = AGENT.projects / slug / name
        if not file.is_file() or file.suffix not in {".html", ".css", ".js", ".png", ".svg"}:
            self._send(404, b"not found", "text/plain")
            return
        ctype = {".html": "text/html; charset=utf-8", ".css": "text/css", ".js": "text/javascript",
                 ".svg": "image/svg+xml", ".png": "image/png"}[file.suffix]
        self._send(200, file.read_bytes(), ctype)

    def do_GET(self) -> None:
        if self.path.startswith("/site/"):
            self._serve_site(self.path)
            return
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/api/stats":
            with LOCK:
                body = json.dumps(AGENT.stats(), ensure_ascii=False).encode("utf-8")
            self._send(200, body, "application/json; charset=utf-8")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:
        if self.path not in ("/api/chat", "/api/ask"):
            self._send(404, b"not found", "text/plain")
            return
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length) or b"{}")
        message = payload.get("message") or payload.get("q") or ""
        with LOCK:
            result = AGENT.respond(message)
        body = json.dumps(
            {
                "answer": result["answer"],
                "intent": result["intent"],
                "confidence": result["confidence"],
                "latency_ms": result["latency_ms"],
                "sources": result["sources"],
                "trace": result["trace"],
                "used_internet": result["used_internet"],
                "docs": result.get("docs", []),
            },
            ensure_ascii=False,
        ).encode("utf-8")
        self._send(200, body, "application/json; charset=utf-8")

    def log_message(self, fmt, *args):
        pass


def serve(home: str = ".kroha", port: int | None = None) -> None:
    global AGENT
    AGENT = Agent(home)
    port = port or int(os.environ.get("PORT", "12000"))
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"Кроха слушает http://0.0.0.0:{port}  (память: {home}, документов: {len(AGENT.bank)})")
    server.serve_forever()


if __name__ == "__main__":
    serve(os.environ.get("KROHA_HOME", ".kroha"))
