"""Tiny web UI for the agent: python -m kroha.server (default port 12000)."""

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
<title>Кроха — свой ИИ на 16 байтах</title>
<style>
:root{--bg:#0d1117;--fg:#e6edf3;--dim:#8b949e;--acc:#7ee787;--card:#161b22;--line:#30363d}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.6 ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:760px;margin:0 auto;padding:32px 20px 80px}
h1{font-size:26px;margin:0 0 4px}
p.sub{color:var(--dim);margin:0 0 28px;font-size:14px}
.bar{display:flex;gap:10px}
input,button{font:inherit;border-radius:10px;border:1px solid var(--line)}
input{flex:1;background:var(--card);color:var(--fg);padding:12px 14px;outline:none}
input:focus{border-color:var(--acc)}
button{background:var(--acc);color:#06210c;font-weight:600;padding:12px 18px;border:none;cursor:pointer}
button:disabled{opacity:.5;cursor:default}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px;margin-top:18px}
.answer{font-size:17px;white-space:pre-wrap}
.meta{color:var(--dim);font-size:13px;margin-top:12px}
.sketch{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;color:var(--acc);word-break:break-word}
.tag{display:inline-block;border:1px solid var(--line);border-radius:999px;padding:2px 10px;margin:4px 6px 0 0;font-size:12px;color:var(--dim)}
h2{font-size:13px;letter-spacing:.08em;text-transform:uppercase;color:var(--dim);margin:0 0 10px}
</style></head><body><main>
<h1>Кроха</h1>
<p class="sub">Свой ИИ-агент. Никаких чужих моделей. Память — 16 байт на документ.</p>
<div class="bar"><input id="q" placeholder="Спроси о Байкале, кофеине, квантовой связи…" autofocus><button id="go">Спросить</button></div>
<div id="out"></div>
<div class="card"><h2>Память агента</h2><div id="stats" class="meta">…</div></div>
<script>
const out=document.getElementById('out'), stats=document.getElementById('stats');
const go=document.getElementById('go'), q=document.getElementById('q');
async function ask(){
  const text=q.value.trim(); if(!text) return;
  go.disabled=true; out.innerHTML='<div class="card"><span class="meta">ищу в 16-байтных кодах…</span></div>';
  try{
    const r=await fetch('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({q:text})});
    const d=await r.json();
    const sources=(d.sources||[]).map(s=>`<span class="tag">${s.replace(/^https?:\\/\\//,'').slice(0,48)}</span>`).join('');
    const sketch=d.docs&&d.docs[0]?d.docs[0].sketch:'';
    out.innerHTML=`<div class="card"><div class="answer">${d.answer}</div>
      <div class="meta">уверенность ${d.confidence} · ${d.latency_ms} мс · ${d.used_internet?'текст подтянут из сети':'из локальной памяти'}</div>
      <div>${sources}</div>
      <div class="meta">код документа расшифрован как:</div>
      <div class="sketch">${sketch}</div></div>`;
  }catch(e){ out.innerHTML='<div class="card">Ошибка: '+e+'</div>'; }
  go.disabled=false;
}
go.onclick=ask; q.onkeydown=e=>{if(e.key==='Enter')ask();};
fetch('/api/stats').then(r=>r.json()).then(s=>{
  stats.textContent=`документов ${s.docs} · индекс ${(s.index_bytes/1024).toFixed(1)} КБ (${s.bytes_per_doc_index} Б/док) · всего ${s.total_kb} КБ`;
});
</script></main></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/api/stats":
            with LOCK:
                body = json.dumps(AGENT.stats(), ensure_ascii=False).encode("utf-8")
            self._send(200, body, "application/json; charset=utf-8")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length) or b"{}")
        if self.path == "/api/ask":
            with LOCK:
                result = AGENT.ask(payload.get("q", ""))
            body = json.dumps(
                {
                    "answer": result["answer"],
                    "confidence": result["confidence"],
                    "latency_ms": result["latency_ms"],
                    "sources": result["sources"],
                    "used_internet": result["used_internet"],
                    "docs": [{"sketch": d["sketch"], "source": d["source"]} for d in result["docs"][:1]],
                },
                ensure_ascii=False,
            ).encode("utf-8")
            self._send(200, body, "application/json; charset=utf-8")
        else:
            self._send(404, b"not found", "text/plain")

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
