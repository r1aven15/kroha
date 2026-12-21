"""Deterministic feature hashing: text -> fixed-size vector, no model, no vocab file.

Two properties matter here:
  * stable across processes and devices (blake2b, not Python's salted hash()),
  * zero parameters to store: the "embedding model" is 20 lines of code.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from hashlib import blake2b

import numpy as np

DIM = 256
_WORD = re.compile(r"[0-9a-zа-яё]+", re.UNICODE)

STOPWORDS = frozenset(
    """и в во не что он на я с со как а то все всё она так его но да ты к у же вы за бы по
    только ее её мне было вот от меня еще ещё нет о из ему теперь когда даже ну вдруг ли если
    уже или ни быть был него до вас вам ведь там потом себя ничего ей может они тут где есть
    надо ней для мы тебя их чем была сам чтоб без будто чего раз тоже себе под будет кто этот
    того потому этого какой совсем ним здесь этом один почти мой тем чтобы нее сейчас были
    куда зачем всех никогда можно при наконец два об другой хоть после над больше тот через эти
    нас про всего них какая какое какие сколько такой такая такие также который которые которая
    которое свои свой своя эта эти тех весь вся всю между это чем кто чей чья зачем почему
    является являются этом этом таком такую таких таких""".split()
)


def tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def bucket_of(token: str, dim: int = DIM) -> int:
    return _h64(token, "idx") % dim


def _h64(s: str, salt: str) -> int:
    return int.from_bytes(blake2b((salt + s).encode("utf-8"), digest_size=8).digest(), "little")


def _features(text: str) -> list[tuple[str, float]]:
    words = tokenize(text)
    if not words:
        return []
    grams: Counter[str] = Counter()
    for w in words:
        padded = f"<{w}>"
        for i in range(len(padded) - 2):
            grams[padded[i : i + 3]] += 1
    feats: list[tuple[str, float]] = [
        (f"w:{t}", 1.0 + math.log(c)) for t, c in Counter(words).items()
    ]
    feats.extend((f"g:{t}", 0.45 * (1.0 + math.log(c))) for t, c in grams.items())
    return feats


def content_tokens(text: str) -> list[str]:
    return [w for w in tokenize(text) if w not in STOPWORDS and len(w) > 1]


def embed(text: str, dim: int = DIM, idf: np.ndarray | None = None) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    for token, weight in _features(text):
        h = _h64(token, "idx")
        bucket = h % dim
        sign = 1.0 if (h >> 63) & 1 else -1.0  # signed hashing keeps collisions unbiased
        vec[bucket] += sign * weight * (float(idf[bucket]) if idf is not None else 1.0)
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec


def fit_idf(vectors: np.ndarray, floor: float = 0.25, cap: float = 6.0) -> np.ndarray:
    """Bucket-level inverse document frequency: cheap way to ignore common words.

    The whole table is `dim` floats (1 KB) no matter how many documents exist.
    """
    n = max(1, len(vectors))
    df = (vectors != 0).sum(axis=0).astype(np.float32)
    idf = np.log((n + 1.0) / (df + 0.5)).astype(np.float32)
    return np.clip(idf, floor, cap)


def embed_many(texts: list[str], dim: int = DIM, idf: np.ndarray | None = None) -> np.ndarray:
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, text in enumerate(texts):
        out[i] = embed(text, dim, idf)
    return out
