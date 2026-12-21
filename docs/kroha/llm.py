"""Необязательный «мозг для рассуждений».

По умолчанию агент работает сам: правила, навыки, классификатор, память.
Если нужны настоящие рассуждения («объясни», «сравни», «почему»), можно
подключить маленькую локальную модель — она тоже живёт на устройстве и никуда
не отправляет данные. Это осознанный выбор владельца, а не требование:

    pip install llama-cpp-python
    export KROHA_MODEL=/путь/qwen2.5-0.5b-instruct-q4_k_m.gguf

Без этого файла агент работает ровно так же, просто отвечает «не умею рассуждать».
"""

from __future__ import annotations

import os


class NullBackend:
    """Заглушка: рассуждений нет, всё решают навыки и память."""

    name = "none"

    def available(self) -> bool:
        return False

    def generate(self, prompt: str, max_tokens: int = 220) -> str | None:
        return None


class LocalGGUF:
    """Локальная модель через llama.cpp: офлайн, на телефоне или ноутбуке."""

    name = "local-gguf"

    def __init__(self, path: str, threads: int = 4, context: int = 2048):
        self.path, self.threads, self.context = path, threads, context
        self._model = None

    def available(self) -> bool:
        return bool(self.path) and os.path.exists(self.path)

    def _load(self):
        if self._model is None:
            from llama_cpp import Llama  # тяжёлая зависимость, грузим по требованию

            self._model = Llama(
                model_path=self.path,
                n_ctx=self.context,
                n_threads=self.threads,
                verbose=False,
            )
        return self._model

    def generate(self, prompt: str, max_tokens: int = 220) -> str | None:
        if not self.available():
            return None
        try:
            out = self._load()(
                prompt,
                max_tokens=max_tokens,
                temperature=0.2,
                stop=["\n\n", "</ответ>"],
            )
            return out["choices"][0]["text"].strip()
        except Exception:
            return None


def from_env() -> NullBackend | LocalGGUF:
    path = os.environ.get("KROHA_MODEL", "").strip()
    return LocalGGUF(path) if path else NullBackend()


REASON_PROMPT = """Ты — маленький локальный агент. Отвечай только по фрагментам ниже.
Если в них нет ответа, скажи: «в памяти этого нет».
Ответ — одно-два предложения, по-русски, без выдумок.

Вопрос: {question}

Фрагменты:
{context}

Ответ:"""
