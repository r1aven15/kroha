"""Fetch a page and turn it into clean text. Standard library only."""

from __future__ import annotations

import re
import urllib.parse
import urllib.request
from html.parser import HTMLParser

UA = "Kroha/0.1 (+local agent; tiny on-device memory)"


class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "noscript", "nav", "footer", "header", "form", "svg"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        if tag == "title":
            self._in_title = True
        if tag in {"p", "br", "div", "li", "h1", "h2", "h3", "tr"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        if tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data.strip()
        elif not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> tuple[str, str]:
    parser = _TextExtractor()
    parser.feed(html)
    text = "".join(parser.parts)
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return parser.title.strip(), text.strip()


def encode_url(url: str) -> str:
    """Русские буквы в ссылке — норма: percent-кодируем путь и запрос, схему не трогаем."""
    parts = urllib.parse.urlsplit(url)
    if not parts.scheme:
        url = "https://" + url
        parts = urllib.parse.urlsplit(url)
    path = urllib.parse.quote(parts.path, safe="/%~!$&'()*+,;=:@")
    query = urllib.parse.quote(parts.query, safe="=&%~!$'()*+,;:@/?")
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, path, query, parts.fragment))


def fetch_text(url: str, timeout: float = 15.0) -> tuple[str, str]:
    url = encode_url(url)
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Language": "ru,en"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    charset = "utf-8"
    if "charset=" in resp.headers.get("Content-Type", ""):
        charset = resp.headers["Content-Type"].split("charset=")[-1].split(";")[0].strip()
    return html_to_text(raw.decode(charset, errors="replace"))


def split_passages(text: str, max_chars: int = 700, min_chars: int = 120) -> list[str]:
    """Нарезать текст на куски по границам предложений.

    Ничего не выбрасываем: переносы строк в исходнике рвут предложения на куски
    по 30–40 символов, и отбрасывание коротких строк теряло половину текста.
    """
    flat = re.sub(r"\s+", " ", text).strip()
    if not flat:
        return []
    chunks: list[str] = []
    buf = ""
    for sentence in re.split(r"(?<=[.!?…])\s+", flat):
        while len(sentence) > max_chars:
            if buf:
                chunks.append(buf)
                buf = ""
            chunks.append(sentence[:max_chars].strip())
            sentence = sentence[max_chars:].lstrip()
        if not sentence:
            continue
        if len(buf) + len(sentence) + 1 <= max_chars:
            buf = f"{buf} {sentence}".strip()
            continue
        if buf:
            chunks.append(buf)
        buf = sentence
    if buf:
        chunks.append(buf)
    return chunks
