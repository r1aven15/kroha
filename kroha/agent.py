"""The agent itself: learn -> train -> ask.

Pipeline when a page arrives:
    text -> 256-float vector -> 16-byte code -> appended to codes.bin
    text -> trigram counts -> lm.pkl
The float vector is thrown away after training: it was only needed to fit the
codebooks. What stays on disk is the index (16 bytes per document) and the
optional compressed payload.
"""

from __future__ import annotations

import json
import re
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import dialog, fetch
from .brain import NGramLM
from .experience import Experience
from .intent import IntentModel
from .llm import REASON_PROMPT, from_env
from .hashing import DIM, bucket_of, content_tokens, embed, fit_idf
from .memory import MemoryBank
from .pq import PQ
from .skills import Skills

_SENT = re.compile(r"(?<=[.!?…])\s+")
_TOPIC_WORD = re.compile(r"[0-9a-zа-яё]{4,}")
TOP_TOKENS_PER_CELL = 8
RERANK_DOCS = 8

INTENT_SKILL = {
    "time": "time",
    "date": "date",
    "stats": "stats",
    "capabilities": "capabilities",
    "note_list": "note_list",
    "forget": "forget",
}

INTENT_HINTS = {
    "calc": "Посчитать могу, но нужен пример числами: «сколько будет 17 процентов от 300».",
    "note_add": "Записать могу. Скажи так: «запомни, что молоко закончилось».",
    "remind": "Напомнить могу. Скажи так: «напомни через 10 минут позвонить маме».",
    "learn_url": "Дай ссылку целиком: «прочитай https://…».",
    "teach_rule": "Скажи так: «когда я скажу X, отвечай Y» — и я запомню.",
}

CHITCHAT = (
    "Болтать я пока не умею — я не большая языковая модель. Зато ищу по своим текстам, "
    "считаю, ставлю напоминания и запоминаю заметки. Скажи «что ты умеешь»."
)
FALLBACK = (
    "Не понял запрос. Могу поискать в памяти, посчитать, запомнить заметку или поставить "
    "напоминание. Скажи «что ты умеешь» — покажу список."
)
EMPTY_MEMORY = (
    "Я пока ничего не читал — память пуста. Скинь файл или ссылку: «прочитай https://…», "
    "и я запомню материал."
)
_RULE_RE = re.compile(
    r"(?:когда|если|каждый раз когда)\s+я\s+(?:скажу|напишу|говорю)\s*[«\"']?(.+?)[»\"']?\s*[,;\-—]?\s*"
    r"(?:отвечай|говори|пиши|ответь)\s*[«\"']?(.+)$",
    re.I,
)


class Agent:
    def __init__(
        self,
        home: str | Path = ".kroha",
        dim: int = DIM,
        m: int = 16,
        k: int = 256,
        keep_payload: bool = True,
        llm=None,
    ):
        self.home = Path(home)
        self.home.mkdir(parents=True, exist_ok=True)
        self.dim, self.m, self.k = dim, m, k
        self.keep_payload = keep_payload
        self.pq = PQ(dim=dim, m=m, k=k)
        self.lm = NGramLM()
        self.codebook: dict[str, dict[str, list[str]]] = {}
        self.idf: np.ndarray | None = None
        self.vectors: np.ndarray | None = None
        self.fitted_docs = 0
        self.bank = MemoryBank(self.home / "bank", m=m, keep_payload=keep_payload).load()

        self._pending_meta: list[dict] = []
        self._pending_texts: list[str] = []
        self._page_cache: dict[str, str] = {}
        self._net_fetches = 0
        self.intents = IntentModel(dim=dim).load(self.home)
        self.rules: list[dict] = []
        self.reminders: list[dict] = []
        self.experience = Experience(self.home)
        self._teach_queue: list[tuple[str, str]] = []
        self.skills = Skills(self)
        self.last_source: str | None = None
        self.projects = self.home / "projects"
        self.projects.mkdir(parents=True, exist_ok=True)
        self.llm = llm or from_env()
        self._load_state()

    # ------------------------------------------------------------------ state
    def _load_state(self) -> None:
        if (self.home / "pq.npz").exists():
            self.pq.load(self.home / "pq.npz")
        if (self.home / "lm.pkl").exists():
            self.lm = NGramLM.load(self.home / "lm.pkl")
        if (self.home / "codebook.json").exists():
            self.codebook = json.loads((self.home / "codebook.json").read_text(encoding="utf-8"))
        if (self.home / "idf.npy").exists():
            self.idf = np.load(self.home / "idf.npy")
        if (self.home / "vectors.npy").exists():
            self.vectors = np.load(self.home / "vectors.npy")
        if (self.home / "state.json").exists():
            self.fitted_docs = int(json.loads((self.home / "state.json").read_text())["fitted_docs"])
        for name, attr in (("rules.json", "rules"), ("reminders.json", "reminders")):
            path = self.home / name
            if path.exists():
                setattr(self, attr, json.loads(path.read_text(encoding="utf-8")))
        if not self.intents.examples:
            self.intents.load_builtin().fit()
        elif self.intents.W is None:
            self.intents.fit()
        if self.intents.W is not None and not (self.home / "intents.npz").exists():
            self.intents.save(self.home)

    @property
    def is_trained(self) -> bool:
        return self.pq.centroids is not None

    def embed(self, text: str, title: str = "") -> np.ndarray:
        """Title goes into the vector too: a page title is the best free summary."""
        return embed(f"{title}. {text}" if title else text, self.dim, self.idf)

    # --------------------------------------------------------------- learning
    def learn(self, text: str, source: str = "", title: str = "", kind: str = "doc") -> None:
        text = text.strip()
        if len(text) < (3 if kind == "note" else 20):
            return
        if source and kind == "doc":
            self.last_source = source
        self._pending_texts.append(text)
        self._pending_meta.append(
            {
                "source": source,
                "title": title,
                "kind": kind,
                "chars": len(text),
                "ts": round(time.time(), 3),
            }
        )

    def learn_url(self, url: str, max_chunks: int = 60) -> int:
        title, text = fetch.fetch_text(url)
        chunks = fetch.split_passages(text)[:max_chunks]
        for chunk in chunks:
            self.learn(chunk, source=url, title=title)
        self._page_cache[url] = text
        return len(chunks)

    def learn_file(self, path: str | Path) -> int:
        text = Path(path).read_text(encoding="utf-8")
        chunks = fetch.split_passages(text) or [text]
        for chunk in chunks:
            self.learn(chunk, source=str(path), title=Path(path).stem)
        return len(chunks)

    # --------------------------------------------------------------- training
    def train(self, refit: bool = True) -> dict:
        """Fit the codebooks and the language model on everything learned so far.

        The raw float vectors are kept in `vectors.npy` only while the text payload
        exists, so the index can be refitted as the corpus grows. `drop_payload()`
        throws them away together with the texts.
        """
        if not self._pending_texts and not len(self.bank):
            raise RuntimeError("nothing learned yet")

        if self._pending_texts:
            pairs = [(m.get("title", ""), t) for m, t in zip(self._pending_meta, self._pending_texts)]
            if self.idf is None:
                raw = np.vstack([embed(f"{ti}. {tx}" if ti else tx, self.dim) for ti, tx in pairs])
                self.idf = fit_idf(raw)
                np.save(self.home / "idf.npy", self.idf)
            new_vecs = np.vstack([self.embed(tx, ti) for ti, tx in pairs])

            covers_bank = self.vectors is not None and len(self.vectors) == len(self.bank)
            all_vecs = np.vstack([self.vectors, new_vecs]) if covers_bank else new_vecs
            need_refit = (
                refit and covers_bank and (not self.is_trained or len(all_vecs) >= 1.5 * self.fitted_docs)
            )

            if need_refit:
                self.bank.append(self.pq.encode(new_vecs), self._pending_meta, self._pending_texts)
                self.pq.fit(all_vecs)
                self.bank.rewrite_codes(self.pq.encode(all_vecs))
                self.codebook = {}
                self._rebuild_codebook()
                self.fitted_docs = len(all_vecs)
            else:
                if not self.is_trained:
                    self.pq.fit(all_vecs)
                    self.fitted_docs = len(all_vecs)
                codes = self.pq.encode(new_vecs)
                self.bank.append(codes, self._pending_meta, self._pending_texts)
                self._grow_codebook(codes, self._pending_texts)

            self.vectors = all_vecs
            np.save(self.home / "vectors.npy", self.vectors)
            sentences = [s for t in self._pending_texts for s in _SENT.split(t) if s]
            if self.lm.total:
                self.lm.update(sentences)
            else:
                self.lm.fit(sentences)
            self._pending_meta, self._pending_texts = [], []

        self.pq.save(self.home / "pq.npz")
        self.lm.save(self.home / "lm.pkl")
        (self.home / "codebook.json").write_text(
            json.dumps(self.codebook, ensure_ascii=False), encoding="utf-8"
        )
        (self.home / "state.json").write_text(json.dumps({"fitted_docs": self.fitted_docs}), encoding="utf-8")
        self.bank.flush()
        return self.stats()

    def _rebuild_codebook(self) -> None:
        codes, texts = [], []
        for idx in range(len(self.bank)):
            text = self.bank.get_text(idx)
            if text is not None:
                codes.append(self.bank.codes[idx])
                texts.append(text)
        if codes:
            self._grow_codebook(np.vstack(codes), texts)

    def _grow_codebook(self, codes: np.ndarray, texts: list[str]) -> None:
        buckets: dict[int, dict[int, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
        for j in range(self.m):
            for code, text in zip(codes, texts):
                buckets[j][int(code[j])].update(set(_TOPIC_WORD.findall(text.lower())))
        for j, cells in buckets.items():
            table = self.codebook.setdefault(str(j), {})
            for cell, counter in cells.items():
                counter.update(table.get(str(cell), []))
                table[str(cell)] = [w for w, _ in counter.most_common(TOP_TOKENS_PER_CELL)]

    # ----------------------------------------------------------------- asking
    def sketch(self, code: np.ndarray) -> str:
        """Decode the numbers back into the concepts they carry."""
        words: list[str] = []
        for j, cell in enumerate(code):
            for w in self.codebook.get(str(j), {}).get(str(int(cell)), []):
                if w not in words:
                    words.append(w)
        return ", ".join(words[:24])

    def _resolve_text(self, idx: int, allow_network: bool = True) -> str | None:
        text = self.bank.get_text(idx)
        if text is not None:
            return text
        meta = self.bank.meta[idx]
        url = meta.get("source", "")
        if not allow_network or not url.startswith("http"):
            return None
        try:
            if url not in self._page_cache:
                _, page = fetch.fetch_text(url)
                self._page_cache[url] = page
                self._net_fetches += 1
            chunks = fetch.split_passages(self._page_cache[url])
        except Exception:
            return None
        if not chunks:
            return None
        target = self.pq.decode(self.bank.codes[idx])
        title = meta.get("title", "")
        scores = [float(np.dot(self.embed(c, title), target)) for c in chunks]
        return chunks[int(np.argmax(scores))]

    def ask(self, question: str, topn: int = 3, allow_network: bool = True) -> dict:
        if not self.is_trained or not len(self.bank):
            return {"answer": "Я ещё ничего не читал. Сначала обучи меня.", "sources": [], "docs": []}

        started = time.perf_counter()
        net_before = self._net_fetches
        qv = self.embed(question)
        q_tokens = content_tokens(question)
        pool = min(len(self.bank.codes), 256, max(32, int(0.1 * len(self.bank.codes))))
        cand, _ = self.pq.search(qv, self.bank.codes, topn=pool)

        # Cascade: cheap quantised vectors narrow the pool, then only a handful of
        # documents pay for text lookup and sentence scoring.
        rerank = self.pq.decode(self.bank.codes[cand]) @ qv
        keep = cand[np.argsort(-rerank)[: min(RERANK_DOCS, len(cand))]]

        docs: list[dict] = []
        for rank, idx in enumerate(keep):
            text = self._resolve_text(int(idx), allow_network)
            meta = self.bank.meta[int(idx)]
            if text is None:
                docs.append(
                    {
                        "idx": int(idx),
                        "source": meta.get("source", ""),
                        "title": meta.get("title", ""),
                        "score": 0.0,
                        "sketch": self.sketch(self.bank.codes[idx]),
                        "text": None,
                    }
                )
                continue
            sentences = self._rank_sentences(qv, q_tokens, text)
            docs.append(
                {
                    "idx": int(idx),
                    "source": meta.get("source", ""),
                    "title": meta.get("title", ""),
                    "score": sentences[0][0],
                    "sentence": sentences[0][1],
                    "second": sentences[1][1] if len(sentences) > 1 else "",
                    "second_score": sentences[1][0] if len(sentences) > 1 else 0.0,
                    "sketch": self.sketch(self.bank.codes[idx]),
                    "text": text,
                }
            )

        ranked = sorted(docs, key=lambda d: d["score"], reverse=True)
        with_text = [d for d in ranked if d.get("sentence")]
        if with_text:
            top = with_text[0]
            answer = top["sentence"]
            if top["second"] and top["second_score"] > 0.85 * top["score"]:
                answer = f"{answer} {top['second']}"
        elif ranked:
            answer = f"Помню по теме ({ranked[0]['title'] or ranked[0]['source']}): {ranked[0]['sketch']}"
        else:
            answer = "Ничего подходящего в памяти нет."

        answer = self._shorten(answer)
        best_score = ranked[0]["score"] if ranked else 0.0
        return {
            "answer": answer,
            "confidence": round(best_score, 4),
            "sources": sorted(
                {d["source"] for d in ranked[:topn] if d["source"] and d["score"] >= 0.6 * best_score}
            ),
            "docs": ranked[:topn],
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            "used_internet": self._net_fetches > net_before,
        }

    def _coverage(self, q_tokens: list[str], sentence: str) -> float:
        """Share of the question's rare words the sentence contains.

        Matching is on a 4-letter prefix, so сжать/сжатие/сжимается all count as the
        same word — a poor man's stemmer that costs nothing.
        """
        if not q_tokens:
            return 0.0
        stems = {t[:4] for t in content_tokens(sentence)}
        weight_sum = hit_sum = 0.0
        for token in set(q_tokens):
            weight = float(self.idf[bucket_of(token, self.dim)]) if self.idf is not None else 1.0
            weight_sum += weight
            if token[:4] in stems:
                hit_sum += weight
        return hit_sum / weight_sum if weight_sum else 0.0

    @staticmethod
    def _shorten(text: str, limit: int = 400) -> str:
        if len(text) <= limit:
            return text
        cut = text.rfind(", ", 0, limit)
        if cut < limit // 2:
            cut = text.rfind(" ", 0, limit)
        return text[: max(cut, limit // 2)].rstrip(" ,;:") + "…"

    @staticmethod
    def _usable(sentence: str) -> bool:
        return (
            len(sentence) >= 45
            and not sentence.endswith((":", "см.", "…"))
            and sentence.count("[") <= 2
        )

    def _rank_sentences(self, qv: np.ndarray, q_tokens: list[str], text: str) -> list[tuple[float, str]]:
        sentences = [s.strip() for s in _SENT.split(text) if len(s.strip()) > 25]
        sentences = [s for s in sentences if self._usable(s)] or sentences or [text.strip()]
        # Coverage is nearly free, the hashed embedding is not: only the best few
        # sentences per document get the expensive cosine.
        covers = [(self._coverage(q_tokens, s), s) for s in sentences]
        shortlist = [s for c, s in sorted(covers, reverse=True)[:4]] if any(c for c, _ in covers) else sentences[:2]
        scored = []
        for sentence in shortlist:
            sim = float(np.dot(self.embed(sentence), qv))
            cover = self._coverage(q_tokens, sentence)
            fluency = max(0.0, min(1.0, (self.lm.logprob(sentence) + 9.0) / 9.0))
            scored.append((0.45 * sim + 0.45 * cover + 0.10 * fluency, sentence))
        scored.sort(reverse=True)
        return scored

    # ------------------------------------------------------------- диалог/агент
    def respond(self, message: str, allow_network: bool = True) -> dict:
        """Единая точка входа: правило → болтовня → навыки → намерение → память.

        Возвращает ответ вместе с трассировкой шагов — так видно, как агент
        пришёл к ответу, а не только что он сказал.
        """
        started = time.perf_counter()
        net_before = self._net_fetches
        trace: list[str] = []
        prefix = ""

        reaction = self.experience.react(message)
        if reaction:
            trace.append(f"реакция на прошлую задачу: {reaction}")

        due = self.pop_due_reminders()
        if due:
            prefix = "Напоминание: " + "; ".join(due) + "\n"
            trace.append(f"сработали напоминания: {len(due)}")

        taught = self._parse_rule(message)
        if taught:
            self.add_rule(*taught)
            trace.append("записано новое правило")
            return self._reply(
                prefix + f"Запомнил: на «{taught[0]}» отвечаю «{taught[1]}».", "teach_rule", 1.0, trace, started, net_before
            )

        rule = self._match_rule(message)
        if rule:
            trace.append(f"правило «{rule[0]}»")
            return self._reply(prefix + rule[1], "rule", 1.0, trace, started, net_before)

        small_talk = dialog.match(message)
        if small_talk:
            state, answer = small_talk
            trace.append(f"диалог: {state}")
            return self._reply(prefix + answer, state, 1.0, trace, started, net_before)

        steps = self.skills.plan(message)
        if steps:
            results = []
            for name, slots in steps:
                trace.append(f"навык: {name}")
                results.append(self.skills.run(name, slots, allow_network))
            answer = "\n".join(r.answer for r in results if r.answer)
            sources = [src for r in results for src in r.sources]
            ok = all(r.ok for r in results)
            self.experience.record(
                message, steps[-1][0], ok=ok, seconds=time.perf_counter() - started
            )
            if ok:
                self._learn_phrase(message, steps[-1][0])
            reply = self._reply(prefix + answer, steps[-1][0], 1.0, trace, started, net_before, sources)
            code = next((r.data.get("code") for r in results if r.data.get("code")), None)
            if code:
                reply["code"] = code
            return reply

        if reaction == "bad":
            hint = self._fix_hint()
            if hint:
                trace.append("подсказка: что именно поправить")
                return self._reply(prefix + hint, "clarify", 1.0, trace, started, net_before)

        note = self.find_note(message)
        if note:
            trace.append("заметка: точное совпадение")
            return self._reply(prefix + f"В заметках: «{note}»", "note_found", 1.0, trace, started, net_before)

        decision = self.intents.decide(message)
        guess, guess_prob = self.intents.predict(message)
        if decision:
            intent, prob = decision
            trace.append(f"намерение: {intent} ({prob:.2f})")
            skill = INTENT_SKILL.get(intent)
            if skill:
                result = self.skills.run(skill, {}, allow_network)
                return self._reply(prefix + result.answer, intent, prob, trace, started, net_before, result.sources)
            if intent in INTENT_HINTS:
                return self._reply(prefix + INTENT_HINTS[intent], "clarify", prob, trace, started, net_before)
            if intent == "chitchat":
                return self._reply(prefix + CHITCHAT, "chitchat", prob, trace, started, net_before)
        else:
            trace.append(f"намерение не уверено: {guess} ({guess_prob:.2f})")

        if not self.is_trained or not len(self.bank):
            trace.append("память: пусто")
            self.experience.record(message, "fallback", ok=False, note="память пуста")
            return self._reply(prefix + EMPTY_MEMORY, "fallback", 0.0, trace, started, net_before)

        memory = self.ask(message, allow_network=allow_network)
        trace.append(f"память: уверенность {memory['confidence']}")
        if memory["docs"] and memory["confidence"] >= 0.15:
            reply = self._reply(
                prefix + memory["answer"], "memory", memory["confidence"], trace, started, net_before, memory["sources"]
            )
            reply["docs"] = [{"sketch": d["sketch"], "source": d["source"]} for d in memory["docs"][:2]]
            return reply
        reasoned = self._reason(message, memory)
        if reasoned:
            trace.append(f"рассуждение: {self.llm.name}")
            return self._reply(prefix + reasoned, "reasoning", memory["confidence"], trace, started, net_before, memory["sources"])
        self.experience.record(message, "fallback", ok=False, note="не понял")
        return self._reply(prefix + FALLBACK, "fallback", 0.0, trace, started, net_before)

    def _fix_hint(self) -> str | None:
        """«Это не так» без подробностей: спросить по делу, а не «не понял запрос»."""
        if self.current_code():
            return (
                "Понял, что не так. Скажи точнее, что поправить в программе: "
                "«добавь сохранение в файл», «добавь тесты», «перепиши на js» — "
                "или назови задачу заново."
            )
        if self.current_project():
            return (
                "Понял, что не так. Скажи точнее: «сделай кнопку красной», "
                "«добавь раздел Отзывы», «крупнее текст», «заголовок «Новое название»»."
            )
        return None

    def _reason(self, question: str, memory: dict) -> str | None:
        """Последний шанс: пересказать найденное локальной моделью, если она подключена."""
        if not self.llm.available():
            return None
        context = "\n".join(
            f"[{doc.get('source', '')}] {doc.get('sentence', '')}"
            for doc in memory.get("docs", [])
            if doc.get("sentence")
        )
        if not context:
            return None
        answer = self.llm.generate(REASON_PROMPT.format(question=question, context=context))
        return answer or None

    def _reply(
        self,
        answer: str,
        intent: str,
        confidence: float,
        trace: list[str],
        started: float,
        net_before: int,
        sources: list[str] | None = None,
    ) -> dict:
        return {
            "answer": answer.strip(),
            "intent": intent,
            "confidence": round(float(confidence), 3),
            "sources": list(dict.fromkeys(s for s in (sources or []) if s)),
            "trace": trace,
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            "used_internet": self._net_fetches > net_before,
        }

    # ---------------------------------------------------------------- обучение
    def _learn_phrase(self, text: str, intent: str) -> None:
        """Удачный разбор фразы — ещё один пример для классификатора.

        Переобучаем не сразу: копим пятёрку, иначе каждый ответ платит за градиенты.
        """
        guess, prob = self.intents.predict(text)
        if guess == intent and prob >= 0.6:
            return
        self._teach_queue.append((text, intent))
        if len(self._teach_queue) < 5:
            return
        for phrase, label in self._teach_queue:
            self.intents.add(phrase, label)
        self._teach_queue = []
        if len(self.intents.examples) > 400:
            self.intents.examples = self.intents.examples[-400:]
        self.intents.fit()
        self.intents.save(self.home)

    def teach(self, text: str, intent: str) -> dict:
        """Дообучить классификатор намерений одной фразой — прямо в приложении."""
        self.intents.add(text, intent)
        self.intents.fit()
        self.intents.save(self.home)
        label, prob = self.intents.predict(text)
        return {"intent": label, "confidence": round(prob, 3), "examples": len(self.intents.examples)}

    def add_rule(self, trigger: str, response: str) -> None:
        self.rules = [r for r in self.rules if r["trigger"] != dialog.normalise(trigger)]
        self.rules.append({"trigger": dialog.normalise(trigger), "response": response.strip()})
        (self.home / "rules.json").write_text(json.dumps(self.rules, ensure_ascii=False), encoding="utf-8")

    def _parse_rule(self, message: str) -> tuple[str, str] | None:
        match = _RULE_RE.search(message.strip())
        if not match:
            return None
        trigger, response = match.group(1).strip(" ,"), match.group(2).strip(" .,")
        return (trigger, response) if trigger and response else None

    def _match_rule(self, message: str) -> tuple[str, str] | None:
        key = dialog.normalise(message)
        for rule in self.rules:
            trigger = rule["trigger"]
            if trigger and (key == trigger or key.startswith(trigger + " ")):
                return trigger, rule["response"]
        return None

    # -------------------------------------------------------------- напоминания
    def add_reminder(self, seconds: int, text: str) -> None:
        self.reminders.append({"due": time.time() + max(0, seconds), "text": text, "created": time.time()})
        self._save_reminders()

    def pop_due_reminders(self) -> list[str]:
        now = time.time()
        due = [r["text"] for r in self.reminders if r["due"] <= now]
        if due:
            self.reminders = [r for r in self.reminders if r["due"] > now]
            self._save_reminders()
        return due

    def _save_reminders(self) -> None:
        (self.home / "reminders.json").write_text(
            json.dumps(self.reminders, ensure_ascii=False), encoding="utf-8"
        )

    # ------------------------------------------------------------- проекты/опыт
    def current_project(self) -> str | None:
        path = self.home / "current_project.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8")).get("slug")
        except (ValueError, OSError):
            return None

    def set_current_project(self, slug: str) -> None:
        (self.home / "current_project.json").write_text(
            json.dumps({"slug": slug}, ensure_ascii=False), encoding="utf-8"
        )

    def current_code(self) -> str | None:
        path = self.home / "current_code.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8")).get("slug")
        except (ValueError, OSError):
            return None

    def set_current_code(self, slug: str) -> None:
        (self.home / "current_code.json").write_text(
            json.dumps({"slug": slug}, ensure_ascii=False), encoding="utf-8"
        )

    def search_lexical(self, tokens: list[str], limit: int = 5, max_docs: int = 5000) -> list[int]:
        """Точный поиск по словам: вектора хороши для смысла, но рецепт ищется по терминам."""
        if not tokens:
            return []
        scored: list[tuple[int, int]] = []
        for idx in range(min(len(self.bank), max_docs)):
            text = self.bank.get_text(idx)
            if not text:
                continue
            low = text.lower()
            hits = sum(low.count(token) for token in tokens)
            if hits:
                scored.append((hits, idx))
        scored.sort(reverse=True)
        return [idx for _, idx in scored[:limit]]

    def find_note(self, message: str) -> str | None:
        """Личные заметки ищем по словам, а не по смыслу: это свои данные, тут промах дороже."""
        stems = [token[:5] for token in content_tokens(message) if len(token) > 3]
        if not stems:
            return None
        for note in self.notes():
            low = note.lower()
            if any(stem in low for stem in stems):
                return note
        return None

    def last_read(self) -> str | None:
        """Что читали последним: «скинул ссылку — сделай по ней» должно работать буквально."""
        return self.last_source

    def doc_text(self, source: str, limit: int = 6000) -> str:
        """Весь текст документа, а не один фрагмент: рецепт часто размазан по кускам."""
        parts: list[str] = []
        for idx, meta in enumerate(self.bank.meta):
            if meta.get("source") == source:
                text = self.bank.get_text(idx)
                if text:
                    parts.append(text)
        # склеиваем пробелом: перевод строки разрывал пункт «4.» и его текст
        return " ".join(parts)[:limit]

    def load_prefs(self) -> dict:
        path = self.home / "prefs.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def save_prefs(self, prefs: dict) -> None:
        merged = {**self.load_prefs(), **prefs}
        (self.home / "prefs.json").write_text(
            json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # ------------------------------------------------------------------ заметки
    def notes(self) -> list[str]:
        out = []
        for idx, meta in enumerate(self.bank.meta):
            if meta.get("kind") == "note":
                text = self.bank.get_text(idx)
                if text:
                    out.append(text)
        return out

    def forget_all(self) -> None:
        self.bank.flush()
        shutil.rmtree(self.home, ignore_errors=True)
        self.__init__(self.home, dim=self.dim, m=self.m, k=self.k, keep_payload=self.keep_payload)

    # ------------------------------------------------------------------ stats
    def stats(self) -> dict:
        sizes = self.bank.sizes()
        extra = {
            name: (self.home / name).stat().st_size
            for name in ("pq.npz", "lm.pkl", "codebook.json", "idf.npy", "vectors.npy")
            if (self.home / name).exists()
        }
        total = sum(sizes.values()) + sum(extra.values())
        build_bytes = extra.pop("vectors.npy", 0)
        docs = len(self.bank)
        return {
            "docs": docs,
            "bytes_per_doc_index": self.m,
            "index_bytes": sizes.get("codes.bin", 0),
            "meta_bytes": sizes.get("meta.jsonl", 0),
            "payload_bytes": sizes.get("payload.bin", 0),
            "model_bytes": extra,
            "build_artifact_bytes": build_bytes,
            "total_bytes": total,
            "total_kb": round(total / 1024, 1),
            "float32_baseline_kb": round(docs * self.dim * 4 / 1024, 1),
            "compression_vs_float32": round(docs * self.dim * 4 / max(1, sizes.get("codes.bin", 1)), 1),
        }

    def drop_payload(self) -> int:
        """Go into 'codes only' mode: keep the 16-byte index, refetch texts from the net."""
        freed = self.bank.drop_payload()
        vectors = self.home / "vectors.npy"
        if vectors.exists():
            freed += vectors.stat().st_size
            vectors.unlink()
        self.vectors = None
        return freed
