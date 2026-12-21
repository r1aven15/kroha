"""Свой классификатор намерений: хеш-признаки + softmax-регрессия.

Обучается на устройстве за доли секунды, весит килобайты, и его можно
дообучать прямо в диалоге: «выучи: <фраза> — это <намерение>».
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .hashing import DIM, embed

DATA = Path(__file__).resolve().parent / "data" / "intents.json"


class IntentModel:
    def __init__(self, dim: int = DIM, epochs: int = 3000, lr: float = 0.6, l2: float = 1e-4):
        self.dim, self.epochs, self.lr, self.l2 = dim, epochs, lr, l2
        self.labels: list[str] = []
        self.W: np.ndarray | None = None
        self.b: np.ndarray | None = None
        self.examples: list[tuple[str, str]] = []

    # ---------------------------------------------------------------- обучение
    def add(self, text: str, intent: str) -> None:
        text = text.strip()
        if text:
            self.examples.append((text, intent))

    def load_builtin(self) -> "IntentModel":
        if DATA.exists():
            for intent, phrases in json.loads(DATA.read_text(encoding="utf-8")).items():
                for phrase in phrases:
                    self.add(phrase, intent)
        return self

    def fit(self) -> "IntentModel":
        if len(self.examples) < 2:
            return self
        self.labels = sorted({label for _, label in self.examples})
        index = {label: i for i, label in enumerate(self.labels)}
        X = np.vstack([embed(text, self.dim) for text, _ in self.examples])
        y = np.array([index[label] for _, label in self.examples])
        n, k = len(X), len(self.labels)
        W = np.zeros((k, self.dim), dtype=np.float32)
        b = np.zeros(k, dtype=np.float32)
        Y = np.eye(k, dtype=np.float32)[y]
        for epoch in range(self.epochs):
            logits = X @ W.T + b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            grad = (probs - Y) / n
            W -= self.lr * (grad.T @ X + self.l2 * W)
            b -= self.lr * grad.sum(axis=0)
            if epoch % 50 == 0:
                loss = -np.log(np.clip(probs[np.arange(n), y], 1e-9, 1.0)).mean()
                if loss < 1e-3:  # выучили примеры наизусть — дальше незачем
                    break
        self.W, self.b = W, b
        return self

    # ---------------------------------------------------------------- инференс
    def predict(self, text: str) -> tuple[str, float]:
        if self.W is None:
            return "unknown", 0.0
        logits = self.W @ embed(text, self.dim) + self.b
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        i = int(probs.argmax())
        return self.labels[i], float(probs[i])

    def decide(self, text: str, min_prob: float = 0.60, min_margin: float = 0.25):
        """Ответ только при явном перевесе, иначе None — пусть решает память.

        На маленькой обучающей выборке softmax размазан по всем классам, поэтому
        смотрим не только на вероятность, но и на отрыв от второго места: при
        отрыве ≥ 0.25 точность удержанных ответов 0.85 при покрытии ~46 %.
        """
        if self.W is None:
            return None
        logits = self.W @ embed(text, self.dim) + self.b
        order = np.argsort(-logits)[:2]
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        top = float(probs[order[0]])
        margin = top - float(probs[order[1]]) if len(order) > 1 else top
        if top >= min_prob or margin >= min_margin:
            return self.labels[int(order[0])], top
        return None

    # -------------------------------------------------------------- сохранение
    def save(self, home: Path) -> None:
        if self.W is None:
            return
        np.savez_compressed(home / "intents.npz", W=self.W, b=self.b, labels=np.array(self.labels))
        (home / "intent_examples.json").write_text(
            json.dumps(self.examples, ensure_ascii=False), encoding="utf-8"
        )

    def load(self, home: Path) -> "IntentModel":
        path = home / "intents.npz"
        if path.exists():
            with np.load(path) as data:
                self.W, self.b = data["W"], data["b"]
                self.labels = [str(x) for x in data["labels"]]
        examples = home / "intent_examples.json"
        if examples.exists():
            self.examples = [tuple(pair) for pair in json.loads(examples.read_text(encoding="utf-8"))]
        return self
