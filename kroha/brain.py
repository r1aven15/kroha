"""The agent's own language model: a pruned trigram with stupid backoff.

Trained in the app from whatever the agent reads, a few hundred KB at most.
It is not a chatbot brain — it scores how fluent a sentence is and can continue
a phrase, which is exactly what an extractive answer needs.
"""

from __future__ import annotations

import math
import pickle
import random
from collections import Counter, defaultdict

from .hashing import tokenize


class NGramLM:
    def __init__(self, order: int = 3, min_count: int = 2):
        self.order = order
        self.min_count = min_count
        self.counts: dict[tuple[str, ...], int] = {}
        self.ctx_total: dict[tuple[str, ...], int] = {}
        self.uni: Counter[str] = Counter()
        self.total = 0
        self.vocab = 0

    def fit(self, sentences: list[str]) -> "NGramLM":
        return self._build(Counter(), Counter(), sentences)

    def update(self, sentences: list[str]) -> "NGramLM":
        """Merge new text into an already trained model (keeps earlier knowledge)."""
        return self._build(Counter(self.counts), Counter(self.uni), sentences)

    def _build(self, raw, uni, sentences: list[str]) -> "NGramLM":
        for sentence in sentences:
            words = tokenize(sentence)
            if len(words) < 2:
                continue
            uni.update(words)
            for n in range(1, self.order + 1):
                for i in range(len(words) - n + 1):
                    raw[tuple(words[i : i + n])] += 1
        self.uni = uni
        self.total = sum(uni.values())
        self.vocab = len(uni)
        self.counts = {g: c for g, c in raw.items() if c >= self.min_count}
        self.ctx_total = defaultdict(int)
        for gram, c in self.counts.items():
            self.ctx_total[gram[:-1]] += c
        return self

    def logprob(self, sentence: str) -> float:
        words = tokenize(sentence)
        if len(words) < 2:
            return -20.0
        total = 0.0
        for i, w in enumerate(words):
            ctx = tuple(words[max(0, i - self.order + 1) : i])
            total += math.log(self._prob(ctx, w))
        return total / len(words)

    def _prob(self, ctx: tuple[str, ...], w: str) -> float:
        for k in range(len(ctx), 0, -1):
            gram = ctx[-k:] + (w,)
            c = self.counts.get(gram)
            if c:
                return c / max(1, self.ctx_total.get(ctx[-k:], c))
        unseen = 0.4 ** len(ctx) * (self.uni.get(w, 0) + 0.5) / (self.total + 0.5 * self.vocab + 1)
        return max(unseen, 1e-9)

    def generate(self, seed: str = "", n_words: int = 14, rng: random.Random | None = None) -> str:
        rng = rng or random.Random()
        words = tokenize(seed)
        if not words:
            if not self.uni:
                return ""
            words = [rng.choice(list(self.uni))]
        for _ in range(n_words):
            ctx = tuple(words[-(self.order - 1) :])
            candidates = {
                gram[-1]: c for gram, c in self.counts.items() if len(gram) > 1 and gram[:-1] == ctx
            }
            if not candidates:
                candidates = {w: c for w, c in self.uni.items()}
            if not candidates:
                break
            words.append(rng.choices(list(candidates), weights=list(candidates.values()))[0])
        return " ".join(words)

    def save(self, path) -> None:
        with open(path, "wb") as fh:
            pickle.dump(self, fh, protocol=4)

    @staticmethod
    def load(path) -> "NGramLM":
        with open(path, "rb") as fh:
            return pickle.load(fh)
